#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HF_HOME="${HF_HOME:-/root/.cache/huggingface}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
PYTHON="${PYTHON:-python}"

"${PYTHON}" - <<'PY'
import torch
import vllm

assert torch.cuda.is_available(), "CUDA is unavailable inside validation container"
assert torch.cuda.device_count() >= 2, "TP=2 validation requires at least two GPUs"
print(
    {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "vllm": vllm.__version__,
        "gpu_count": torch.cuda.device_count(),
        "gpu_0": torch.cuda.get_device_name(0),
        "gpu_1": torch.cuda.get_device_name(1),
    }
)
PY

"${PYTHON}" -m pytest \
    tests/model_executor/models/llama_omni2 \
    tests/engine/test_arg_utils.py \
    tests/engine/test_prompt_sampling_params_override.py \
    tests/test_config_factory.py \
    -q

if [[ "${RUN_E2E:-0}" == "1" ]]; then
    PYTHON="${PYTHON}" \
    MODEL="${MODEL:-ICTNLP/LLaMA-Omni2-0.5B}" \
    DECODER_MODEL="${DECODER_MODEL:-ICTNLP/cosy2_decoder}" \
    OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/llama_omni2_e2e_output}" \
        "${ROOT_DIR}/tests/e2e/offline_inference/llama_omni2/run_llama_omni2_e2e.sh" \
        "${E2E_CASE:-all}"
fi
