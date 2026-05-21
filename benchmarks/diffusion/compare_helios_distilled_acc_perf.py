import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from PIL import Image


def _run(command: list[str], *, cwd: Path, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    print("+ " + " ".join(command), flush=True)
    return subprocess.run(
        command,
        cwd=str(cwd),
        env=env,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )


def _read_summary(path: Path) -> dict[str, float | str]:
    summary: dict[str, float | str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        try:
            summary[key] = float(value)
        except ValueError:
            summary[key] = value
    return summary


def _extract_frames(video_path: Path, output_dir: Path) -> list[Image.Image]:
    output_dir.mkdir(parents=True, exist_ok=True)
    frame_pattern = output_dir / "frame_%05d.png"
    _run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video_path),
            "-vsync",
            "0",
            str(frame_pattern),
        ],
        cwd=output_dir,
    )
    frame_paths = sorted(output_dir.glob("frame_*.png"))
    if not frame_paths:
        raise RuntimeError(f"No frames extracted from {video_path}")
    return [Image.open(path).convert("RGB").copy() for path in frame_paths]


def _image_metrics(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    diff = reference.astype(np.float64) - candidate.astype(np.float64)
    mse = float(np.mean(diff * diff))
    mae = float(np.mean(np.abs(diff)))
    max_abs = float(np.max(np.abs(diff)))
    psnr_db = float("inf") if mse == 0.0 else 20.0 * math.log10(255.0) - 10.0 * math.log10(mse)
    ref_flat = reference.astype(np.float64).reshape(-1)
    cand_flat = candidate.astype(np.float64).reshape(-1)
    ref_norm = float(np.linalg.norm(ref_flat))
    cand_norm = float(np.linalg.norm(cand_flat))
    if ref_norm == 0.0 and cand_norm == 0.0:
        cosine = 1.0
    else:
        cosine = float(np.dot(ref_flat, cand_flat) / (ref_norm * cand_norm))
    return {
        "mae": mae,
        "mse": mse,
        "max_abs": max_abs,
        "psnr_db": psnr_db,
        "cosine_similarity": cosine,
    }


def _video_metrics(reference_frames: list[Image.Image], candidate_frames: list[Image.Image]) -> dict[str, Any]:
    if len(reference_frames) != len(candidate_frames):
        raise ValueError(f"Frame count mismatch: reference={len(reference_frames)} candidate={len(candidate_frames)}")

    ref_stack = np.stack([np.asarray(frame, dtype=np.uint8) for frame in reference_frames], axis=0)
    cand_stack = np.stack([np.asarray(frame, dtype=np.uint8) for frame in candidate_frames], axis=0)
    mid = len(reference_frames) // 2
    return {
        "num_frames": len(reference_frames),
        "frame0_metrics": _image_metrics(ref_stack[0], cand_stack[0]),
        "mid_frame_index": mid,
        "mid_frame_metrics": _image_metrics(ref_stack[mid], cand_stack[mid]),
        "all_frames_metrics": _image_metrics(ref_stack, cand_stack),
    }


def _run_variant(args: argparse.Namespace, *, label: str, repo: Path, output_root: Path) -> dict[str, Any]:
    variant_dir = output_root / label
    variant_dir.mkdir(parents=True, exist_ok=True)
    prompt_path = variant_dir / "prompt.txt"
    prompt_path.write_text(args.prompt + "\n", encoding="utf-8")

    runner_path = Path(__file__).with_name("run_helios_distilled_warm.py").resolve()
    summary_path = variant_dir / "summary.txt"
    video_path = variant_dir / "helios_distilled.mp4"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.setdefault("HF_HOME", args.hf_home)
    if args.cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices
    if args.vllm_use_v1 is not None:
        env["VLLM_USE_V1"] = args.vllm_use_v1

    command = [
        sys.executable,
        str(runner_path),
        "--prompt-file",
        str(prompt_path),
        "--output",
        str(video_path),
        "--summary",
        str(summary_path),
        "--model",
        args.model,
        "--height",
        str(args.height),
        "--width",
        str(args.width),
        "--num-frames",
        str(args.num_frames),
        "--fps",
        str(args.fps),
        "--seed",
        str(args.seed),
        "--guidance-scale",
        str(args.guidance_scale),
        "--num-inference-steps",
        str(args.num_inference_steps),
        "--pyramid-num-stages",
        str(args.pyramid_num_stages),
        "--pyramid-num-inference-steps-list",
        *[str(step) for step in args.pyramid_num_inference_steps_list],
        "--disable-tqdm",
    ]
    if args.is_amplify_first_chunk:
        command.append("--is-amplify-first-chunk")

    completed = _run(command, cwd=repo, env=env)
    (variant_dir / "run.log").write_text(completed.stdout, encoding="utf-8")
    return {
        "repo": str(repo),
        "summary": _read_summary(summary_path),
        "video": str(video_path),
        "log": str(variant_dir / "run.log"),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare Helios-Distilled accuracy and performance between two repos.")
    parser.add_argument("--reference-repo", required=True, type=Path)
    parser.add_argument("--candidate-repo", required=True, type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--model", default="BestWishYsh/Helios-Distilled")
    parser.add_argument("--prompt", default="A lighthouse on a cliff at sunset, waves crashing below.")
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--num-frames", type=int, default=99)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--guidance-scale", type=float, default=1.0)
    parser.add_argument("--num-inference-steps", type=int, default=50)
    parser.add_argument("--pyramid-num-stages", type=int, default=3)
    parser.add_argument("--pyramid-num-inference-steps-list", type=int, nargs="+", default=[1, 1, 1])
    parser.add_argument("--is-amplify-first-chunk", action="store_true")
    parser.add_argument("--hf-home", default="/models")
    parser.add_argument("--cuda-visible-devices")
    parser.add_argument("--vllm-use-v1", default="1")
    parser.add_argument("--min-psnr-db", type=float, default=35.0)
    parser.add_argument("--max-mae", type=float, default=3.0)
    parser.add_argument("--max-time-ratio", type=float, default=1.03)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    reference_repo = args.reference_repo.expanduser().resolve()
    candidate_repo = args.candidate_repo.expanduser().resolve()
    output_json = args.output_json.expanduser().resolve()
    output_json.parent.mkdir(parents=True, exist_ok=True)

    if not reference_repo.exists():
        raise FileNotFoundError(f"Reference repo does not exist: {reference_repo}")
    if not candidate_repo.exists():
        raise FileNotFoundError(f"Candidate repo does not exist: {candidate_repo}")

    if args.output_dir is None:
        output_dir = output_json.parent / output_json.stem
    else:
        output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    reference = _run_variant(args, label="reference", repo=reference_repo, output_root=output_dir)
    candidate = _run_variant(args, label="candidate", repo=candidate_repo, output_root=output_dir)

    with TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        reference_frames = _extract_frames(Path(reference["video"]), tmp_dir / "reference_frames")
        candidate_frames = _extract_frames(Path(candidate["video"]), tmp_dir / "candidate_frames")
        output_metrics = _video_metrics(reference_frames, candidate_frames)

    reference_time = float(reference["summary"]["measured_time_s"])
    candidate_time = float(candidate["summary"]["measured_time_s"])
    time_ratio = candidate_time / reference_time
    result = {
        "reference": reference,
        "candidate": candidate,
        "sampling": {
            "model": args.model,
            "prompt": args.prompt,
            "height": args.height,
            "width": args.width,
            "num_frames": args.num_frames,
            "fps": args.fps,
            "seed": args.seed,
            "guidance_scale": args.guidance_scale,
            "pyramid_num_inference_steps_list": args.pyramid_num_inference_steps_list,
            "is_amplify_first_chunk": args.is_amplify_first_chunk,
        },
        "performance": {
            "reference_measured_time_s": reference_time,
            "candidate_measured_time_s": candidate_time,
            "candidate_over_reference_time_ratio": time_ratio,
        },
        "output_metrics": output_metrics,
        "thresholds": {
            "min_psnr_db": args.min_psnr_db,
            "max_mae": args.max_mae,
            "max_time_ratio": args.max_time_ratio,
        },
    }
    output_json.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=True), encoding="utf-8")

    all_metrics = output_metrics["all_frames_metrics"]
    print(
        json.dumps(
            {
                "output_json": str(output_json),
                "candidate_over_reference_time_ratio": time_ratio,
                "all_frames_psnr_db": all_metrics["psnr_db"],
                "all_frames_mae": all_metrics["mae"],
                "all_frames_cosine_similarity": all_metrics["cosine_similarity"],
            },
            indent=2,
            allow_nan=True,
        )
    )

    if all_metrics["psnr_db"] < args.min_psnr_db:
        raise AssertionError(f"PSNR below threshold: {all_metrics['psnr_db']} < {args.min_psnr_db}")
    if all_metrics["mae"] > args.max_mae:
        raise AssertionError(f"MAE above threshold: {all_metrics['mae']} > {args.max_mae}")
    if time_ratio > args.max_time_ratio:
        raise AssertionError(f"Latency ratio above threshold: {time_ratio} > {args.max_time_ratio}")


if __name__ == "__main__":
    main()
