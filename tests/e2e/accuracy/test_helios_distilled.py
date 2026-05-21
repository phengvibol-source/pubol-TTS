from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tests.e2e.accuracy.helpers import reset_artifact_dir
from tests.helpers.mark import hardware_test

pytestmark = [pytest.mark.diffusion, pytest.mark.full_model]

REPO_ROOT = Path(__file__).resolve().parents[3]
MODEL_NAME = "BestWishYsh/Helios-Distilled"
PROMPT = "A cat wearing sunglasses dances on a beach at sunset, cinematic lighting."
HEIGHT = 384
WIDTH = 640
NUM_FRAMES = 99
FPS = 16
SEED = 42
GUIDANCE_SCALE = 1.0
PYRAMID_NUM_INFERENCE_STEPS = (1, 1, 1)
MIN_PSNR_DB = 35.0
MAX_MAE = 3.0
MAX_TIME_RATIO = 1.03


def _run(command: list[str], *, cwd: Path) -> None:
    print("+ " + " ".join(command), flush=True)
    subprocess.run(command, cwd=str(cwd), check=True, text=True)


def _reference_repo(output_root: Path) -> Path:
    configured = os.environ.get("VLLM_HELIOS_REFERENCE_REPO")
    if configured:
        reference = Path(configured).expanduser().resolve()
        if not reference.exists():
            raise FileNotFoundError(f"VLLM_HELIOS_REFERENCE_REPO does not exist: {reference}")
        return reference

    reference = output_root / "origin_main"
    if reference.exists():
        subprocess.run(["git", "worktree", "remove", "--force", str(reference)], cwd=str(REPO_ROOT), check=False)
        if reference.exists():
            shutil.rmtree(reference)
    _run(["git", "fetch", "origin", "main"], cwd=REPO_ROOT)
    _run(["git", "worktree", "add", "--detach", str(reference), "origin/main"], cwd=REPO_ROOT)
    return reference


@pytest.mark.benchmark
@hardware_test(res={"cuda": "H100"}, num_cards=1)
def test_helios_distilled_pr_matches_main_acc_perf(accuracy_artifact_root: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("Helios-Distilled accuracy/perf comparison requires CUDA.")

    output_root = reset_artifact_dir(accuracy_artifact_root / "helios_distilled_acc_perf")
    reference = _reference_repo(output_root)
    output_json = output_root / "result.json"
    compare_script = REPO_ROOT / "benchmarks/diffusion/compare_helios_distilled_acc_perf.py"

    _run(
        [
            sys.executable,
            str(compare_script),
            "--reference-repo",
            str(reference),
            "--candidate-repo",
            str(REPO_ROOT),
            "--output-json",
            str(output_json),
            "--output-dir",
            str(output_root / "artifacts"),
            "--model",
            MODEL_NAME,
            "--prompt",
            PROMPT,
            "--height",
            str(HEIGHT),
            "--width",
            str(WIDTH),
            "--num-frames",
            str(NUM_FRAMES),
            "--fps",
            str(FPS),
            "--seed",
            str(SEED),
            "--guidance-scale",
            str(GUIDANCE_SCALE),
            "--pyramid-num-inference-steps-list",
            *[str(step) for step in PYRAMID_NUM_INFERENCE_STEPS],
            "--min-psnr-db",
            str(MIN_PSNR_DB),
            "--max-mae",
            str(MAX_MAE),
            "--max-time-ratio",
            str(MAX_TIME_RATIO),
        ],
        cwd=REPO_ROOT,
    )

    assert output_json.exists(), f"Expected Helios comparison result at {output_json}"
