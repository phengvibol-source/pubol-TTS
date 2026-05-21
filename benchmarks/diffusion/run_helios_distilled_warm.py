import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from diffusers.utils import export_to_video

from vllm_omni.diffusion.data import DiffusionParallelConfig
from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.outputs import OmniRequestOutput
from vllm_omni.platforms import current_omni_platform


def unwrap_frames(frames):
    if isinstance(frames, list) and len(frames) > 0:
        first_item = frames[0]
        if hasattr(first_item, "final_output_type"):
            if first_item.final_output_type != "image":
                raise ValueError(f"Unexpected output type {first_item.final_output_type!r}")
            if hasattr(first_item, "is_pipeline_output") and first_item.is_pipeline_output:
                inner_output = first_item.request_output
                if isinstance(inner_output, OmniRequestOutput) and hasattr(inner_output, "images"):
                    frames = inner_output.images[0] if inner_output.images else None
                    if frames is None:
                        raise ValueError("No video frames found in output.")
            elif hasattr(first_item, "images") and first_item.images:
                frames = first_item.images
            else:
                raise ValueError("No video frames found in OmniRequestOutput.")

    if isinstance(frames, list) and len(frames) > 0 and isinstance(frames[0], np.ndarray):
        frames = frames[0]

    if isinstance(frames, torch.Tensor):
        video_tensor = frames.detach().cpu()
        if video_tensor.dim() == 5:
            if video_tensor.shape[1] in (3, 4):
                video_tensor = video_tensor[0].permute(1, 2, 3, 0)
            else:
                video_tensor = video_tensor[0]
        elif video_tensor.dim() == 4 and video_tensor.shape[0] in (3, 4):
            video_tensor = video_tensor.permute(1, 2, 3, 0)
        if video_tensor.is_floating_point():
            video_tensor = video_tensor.clamp(-1, 1) * 0.5 + 0.5
        frames = video_tensor.float().numpy()

    if isinstance(frames, np.ndarray) and frames.ndim == 5:
        frames = frames[0]

    return frames


def run_once(omni, args, prompt, extra_args, label):
    generator = torch.Generator(device=current_omni_platform.device_type).manual_seed(args.seed)
    params = OmniDiffusionSamplingParams(
        height=args.height,
        width=args.width,
        generator=generator,
        guidance_scale=args.guidance_scale,
        num_inference_steps=args.num_inference_steps,
        num_frames=args.num_frames,
        extra_args=dict(extra_args),
    )
    start = time.perf_counter()
    frames = omni.generate({"prompt": prompt}, params, use_tqdm=not args.disable_tqdm)
    elapsed = time.perf_counter() - start
    perf_fps = args.num_frames / elapsed
    print(f"{label}_time_s={elapsed:.6f}", flush=True)
    print(f"{label}_time_ms={elapsed * 1000:.2f}", flush=True)
    print(f"{label}_generated_fps={perf_fps:.4f}", flush=True)
    return elapsed, frames


def save_video(args, frames):
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    export_to_video(unwrap_frames(frames), str(output), fps=args.fps)
    print(f"output={output}", flush=True)


def build_profiler_config(args) -> dict[str, Any] | None:
    if args.profiler_dir is None:
        return None
    return {
        "profiler": "torch",
        "torch_profiler_dir": args.profiler_dir,
        "torch_profiler_record_shapes": args.profile_record_shapes,
        "torch_profiler_with_stack": args.profile_with_stack,
        "torch_profiler_with_flops": args.profile_with_flops,
        "torch_profiler_dump_cuda_time_total": True,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt-file", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--model", default="BestWishYsh/Helios-Distilled")
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--num-frames", type=int, default=99)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--guidance-scale", type=float, default=1.0)
    parser.add_argument("--num-inference-steps", type=int, default=50)
    parser.add_argument("--pyramid-num-stages", type=int, default=3)
    parser.add_argument("--pyramid-num-inference-steps-list", type=int, nargs="+", default=[2, 2, 2])
    parser.add_argument("--is-amplify-first-chunk", action="store_true")
    parser.add_argument("--enable-diffusion-pipeline-profiler", action="store_true")
    parser.add_argument("--disable-tqdm", action="store_true")
    parser.add_argument("--profiler-dir", default=None)
    parser.add_argument("--profile-record-shapes", action="store_true")
    parser.add_argument("--profile-with-stack", action="store_true")
    parser.add_argument("--profile-with-flops", action="store_true")
    parser.add_argument("--profiler-wait-seconds", type=float, default=2.0)
    args = parser.parse_args()

    prompt = Path(args.prompt_file).read_text().splitlines()[0]
    extra_args = {
        "is_enable_stage2": True,
        "pyramid_num_stages": args.pyramid_num_stages,
        "pyramid_num_inference_steps_list": args.pyramid_num_inference_steps_list,
        "is_amplify_first_chunk": args.is_amplify_first_chunk,
    }

    print("Initializing Omni...", flush=True)
    init_start = time.perf_counter()
    omni = Omni(
        model=args.model,
        parallel_config=DiffusionParallelConfig(),
        enable_diffusion_pipeline_profiler=args.enable_diffusion_pipeline_profiler,
        profiler_config=build_profiler_config(args),
    )
    init_elapsed = time.perf_counter() - init_start
    print(f"init_time_s={init_elapsed:.6f}", flush=True)

    print("Running warmup request...", flush=True)
    warmup_elapsed, _ = run_once(omni, args, prompt, extra_args, "warmup")
    print("Running measured request...", flush=True)
    if args.profiler_dir is not None:
        Path(args.profiler_dir).mkdir(parents=True, exist_ok=True)
        print(f"Starting torch profiler: {args.profiler_dir}", flush=True)
        omni.start_profile(profile_prefix="helios_distilled_measured")
    measured_elapsed, measured_frames = run_once(omni, args, prompt, extra_args, "measured")
    if args.profiler_dir is not None:
        print("Stopping torch profiler...", flush=True)
        print(f"profile_results={omni.stop_profile()}", flush=True)
        if args.profiler_wait_seconds > 0:
            time.sleep(args.profiler_wait_seconds)
    save_video(args, measured_frames)

    Path(args.summary).write_text(
        "\n".join(
            [
                f"init_time_s={init_elapsed:.6f}",
                f"warmup_time_s={warmup_elapsed:.6f}",
                f"warmup_generated_fps={args.num_frames / warmup_elapsed:.4f}",
                f"measured_time_s={measured_elapsed:.6f}",
                f"measured_time_ms={measured_elapsed * 1000:.2f}",
                f"measured_generated_fps={args.num_frames / measured_elapsed:.4f}",
                f"num_frames={args.num_frames}",
                f"output_fps={args.fps}",
            ]
        )
        + "\n"
    )
    print(f"summary={args.summary}", flush=True)


if __name__ == "__main__":
    main()
