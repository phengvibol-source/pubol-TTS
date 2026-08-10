# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from vllm_omni.diffusion.data import DiffusionParallelConfig
from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.outputs import OmniRequestOutput
from vllm_omni.platforms import current_omni_platform

LINGBOT_CACHE_DIT_BALANCED_CONFIG = {
    "Fn_compute_blocks": 4,
    "Bn_compute_blocks": 0,
    "max_warmup_steps": 8,
    "max_cached_steps": 16,
    "residual_diff_threshold": 0.12,
    "max_continuous_cached_steps": 1,
    "enable_taylorseer": False,
    "taylorseer_order": 1,
    "scm_steps_mask_policy": "medium",
    "scm_steps_policy": "dynamic",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate text-to-video with a LingBot-Video checkpoint.")
    parser.add_argument("--model", default="robbyant/lingbot-video-dense-1.3b")
    parser.add_argument("--prompt", default="a robotic arm picks up a red block")
    parser.add_argument(
        "--prompt-json",
        type=Path,
        default=None,
        help="Structured T2V prompt JSON; overrides --prompt.",
    )
    parser.add_argument("--negative-prompt", default=None)
    parser.add_argument("--output", default="lingbot_video_output.mp4")
    parser.add_argument("--height", type=int, default=192)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--num-frames", type=int, default=9)
    parser.add_argument("--num-inference-steps", type=int, default=2)
    parser.add_argument("--guidance-scale", type=float, default=3.0)
    parser.add_argument("--flow-shift", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--output-type", choices=["pt", "np"], default="pt")
    parser.add_argument("--batch-cfg", action="store_true")
    parser.add_argument(
        "--cache-backend",
        choices=["none", "cache_dit"],
        default="none",
        help="Enable Cache-DiT for the Base and loaded Refiner transformers.",
    )
    parser.add_argument(
        "--enable-cpu-offload",
        action="store_true",
        help="Enable sequential CPU offload for model components.",
    )
    parser.add_argument(
        "--offload-vae-during-denoise",
        action="store_true",
        help="Temporarily move the shared VAE to CPU during Base denoising.",
    )
    parser.add_argument(
        "--enable-diffusion-pipeline-profiler",
        action="store_true",
        help="Report LingBot condition, diffuse, and decode stage durations.",
    )
    parser.add_argument(
        "--enforce-eager",
        action="store_true",
        help="Disable torch.compile for diagnostics.",
    )
    parser.add_argument(
        "--use-hsdp",
        action="store_true",
        help="Shard LingBot transformer weights across multiple GPUs with HSDP.",
    )
    parser.add_argument(
        "--hsdp-shard-size",
        type=int,
        default=-1,
        help="Number of HSDP shard GPUs. Required with --use-hsdp in standalone mode.",
    )
    parser.add_argument(
        "--hsdp-replicate-size",
        type=int,
        default=1,
        help="Number of HSDP replica groups.",
    )
    parser.add_argument(
        "--run-refiner",
        action="store_true",
        help="Load and run the optional official LingBot Refiner after Base generation.",
    )
    parser.add_argument(
        "--refiner-model-dir",
        default=None,
        help="Optional Refiner model root. Defaults to --model.",
    )
    parser.add_argument("--refiner-height", type=int, default=1088)
    parser.add_argument("--refiner-width", type=int, default=1920)
    parser.add_argument("--refiner-steps", type=int, default=8)
    parser.add_argument("--refiner-guidance-scale", type=float, default=3.0)
    parser.add_argument("--refiner-shift", type=float, default=3.0)
    parser.add_argument("--refiner-t-thresh", type=float, default=0.85)
    parser.add_argument("--refiner-sigma-tail-steps", type=int, default=2)
    parser.add_argument("--refiner-sample-fps", type=int, default=24)
    parser.add_argument("--refiner-output-fps", type=int, default=24)
    parser.add_argument("--refiner-max-video-frames", type=int, default=None)
    parser.add_argument("--refiner-batch-cfg", action="store_true")
    return parser.parse_args()


def _peak_memory_mb(output: Any) -> float:
    result = output[0] if isinstance(output, list) and output else output
    return float(getattr(result, "peak_memory_mb", 0.0) or 0.0)


def _stage_durations(output: Any) -> dict[str, float]:
    result = output[0] if isinstance(output, list) and output else output
    durations = getattr(result, "stage_durations", None)
    if not isinstance(durations, dict):
        return {}
    return {str(name): float(duration) for name, duration in durations.items()}


def _extract_video(output: Any) -> Any:
    if isinstance(output, list):
        output = output[0] if output else None
    if isinstance(output, OmniRequestOutput):
        if output.final_output_type != "image":
            raise ValueError(f"Unexpected output type {output.final_output_type!r}.")
        if not output.images:
            raise ValueError("No video frames found in OmniRequestOutput.")
        return output.images[0] if len(output.images) == 1 else output.images
    return output


def _to_frame_array(video: Any) -> np.ndarray:
    if isinstance(video, torch.Tensor):
        tensor = video.detach().cpu()
        if tensor.dim() == 5:
            tensor = tensor[0]
        if tensor.dim() == 4 and tensor.shape[-1] not in (3, 4):
            if tensor.shape[0] in (3, 4):
                tensor = tensor.permute(1, 2, 3, 0)
            elif tensor.shape[1] in (3, 4):
                tensor = tensor.permute(0, 2, 3, 1)
        if tensor.is_floating_point():
            if float(tensor.min()) < 0.0:
                tensor = tensor.clamp(-1, 1) * 0.5 + 0.5
            else:
                tensor = tensor.clamp(0, 1)
        return tensor.float().numpy()
    if isinstance(video, np.ndarray):
        array = video[0] if video.ndim == 5 else video
        if np.issubdtype(array.dtype, np.integer):
            return array.astype(np.float32) / 255.0
        return array.astype(np.float32, copy=False)
    if isinstance(video, list):
        return np.stack([_to_frame_array(frame) for frame in video], axis=0)
    return np.asarray(video, dtype=np.float32)


def main() -> None:
    args = parse_args()
    generator = torch.Generator(device=current_omni_platform.device_type).manual_seed(args.seed)
    model_config: dict[str, Any] = {}
    if args.run_refiner:
        model_config["lingbot_refiner"] = {
            "enabled": True,
            "model_dir": args.refiner_model_dir,
            # Keep the mandatory engine warmup on the Base path. The real
            # request below opts into Refiner explicitly.
            "default_run": False,
            "offload_vae_during_denoise": args.offload_vae_during_denoise,
        }
    omni = Omni(
        model=args.model,
        model_class_name="LingBotVideoPipeline",
        model_config=model_config,
        flow_shift=args.flow_shift,
        parallel_config=DiffusionParallelConfig(
            use_hsdp=args.use_hsdp,
            hsdp_shard_size=args.hsdp_shard_size,
            hsdp_replicate_size=args.hsdp_replicate_size,
        ),
        cache_backend=args.cache_backend,
        cache_config=(LINGBOT_CACHE_DIT_BALANCED_CONFIG if args.cache_backend == "cache_dit" else None),
        enable_cpu_offload=args.enable_cpu_offload,
        enable_diffusion_pipeline_profiler=args.enable_diffusion_pipeline_profiler,
        enforce_eager=args.enforce_eager,
    )

    prompt_value: Any = args.prompt
    if args.prompt_json is not None:
        prompt_value = json.loads(args.prompt_json.read_text())
        if not isinstance(prompt_value, dict):
            raise ValueError("--prompt-json must contain one structured prompt object")

    prompt: dict[str, Any] = {
        "prompt": prompt_value,
        "modalities": ["video"],
        "num_frames": args.num_frames,
        "fps": args.fps,
    }
    if args.negative_prompt is not None:
        prompt["negative_prompt"] = args.negative_prompt

    sampling_params = OmniDiffusionSamplingParams(
        height=args.height,
        width=args.width,
        num_frames=args.num_frames,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        generator=generator,
        output_type=args.output_type,
        extra_args={
            "batch_cfg": args.batch_cfg,
            "offload_vae_during_denoise": args.offload_vae_during_denoise,
            "shift": args.flow_shift,
            "run_refiner": args.run_refiner,
            "refiner_height": args.refiner_height,
            "refiner_width": args.refiner_width,
            "refiner_steps": args.refiner_steps,
            "refiner_guidance_scale": args.refiner_guidance_scale,
            "refiner_shift": args.refiner_shift,
            "refiner_t_thresh": args.refiner_t_thresh,
            "refiner_sigma_tail_steps": args.refiner_sigma_tail_steps,
            "refiner_sample_fps": args.refiner_sample_fps,
            "refiner_output_fps": args.refiner_output_fps,
            "refiner_max_video_frames": args.refiner_max_video_frames,
            "refiner_batch_cfg": args.refiner_batch_cfg,
        },
    )

    start = time.perf_counter()
    output = omni.generate(prompt, sampling_params)
    elapsed = time.perf_counter() - start
    print(f"Total generation time: {elapsed:.4f} seconds ({elapsed * 1000:.2f} ms)")
    peak_mb = _peak_memory_mb(output)
    if peak_mb:
        print(f"Worker peak GPU memory (reserved): {peak_mb:.2f} MiB ({peak_mb / 1024:.2f} GiB)")
    stage_durations = _stage_durations(output)
    if stage_durations:
        print("Pipeline stage durations:")
        for name, duration in sorted(stage_durations.items()):
            if name.endswith("_ms"):
                print(f"  {name}: {duration:.2f} ms")
            else:
                print(f"  {name}: {duration:.6f} seconds ({duration * 1000:.2f} ms)")

    video = _to_frame_array(_extract_video(output))
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    from diffusers.utils import export_to_video

    output_fps = args.refiner_output_fps if args.run_refiner else args.fps
    export_to_video(list(video), str(output_path), fps=output_fps)
    print(f"Saved generated video to {output_path}")
    omni.close()


if __name__ == "__main__":
    main()
