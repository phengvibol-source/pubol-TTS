# Qwen3-TTS Prefill–Decode (PD) Disaggregation + Multi-token-prediction (MD) Disaggregation

> See [benchmark/BENCHMARK.md](https://github.com/vllm-project/vllm-omni/blob/main/examples/online_serving/qwen3_tts_pd/benchmark/BENCHMARK.md) / [README.md](https://github.com/vllm-project/vllm-omni/blob/main/examples/online_serving/qwen3_tts_pd/README.md) for details.

## 1. Description

- **PD disaggregation**: the talker runs as a standalone *prefill* stage that produces the prefix KV via Mooncake and streams it to one or more *decode* stages; code2wav consumes the decode-stage output over a shared-memory connector. Same-host only, no cross-node RDMA required.
- **MD disaggregation**: inside the decode worker, the code predictor (MTP) is decoupled from the AR talker and replicated (e.g. 2× MTP : 1× AR). Each replica owns an independent CUDA stream and a private CUDA-graph pool; requests are pinned to the same MTP replica across decode steps via `crc32(req_id) % num_replicas`.
- Adds the Mooncake PD transfer patch `vllm_omni/distributed/kv_transfer/mooncake_pd_patch.py`; deploy configs 1P1D / 1P3D / 1P6D / 3P1D; example scripts and probe tools; orchestrator / scheduler / engine entrypoint changes; E2E test `tests/test_pd_disaggregation.py`.

**vLLM** v0.25.0　**commit** `8ccd02f85`

## 2. Dataset

`seed-tts-eval/en` (English short-sentence TTS), **100 prompts per concurrency level** (seed=0, reproducible).

```bash
which git-lfs || (apt-get update && apt-get install -y git-lfs && git lfs install)
cd /root/datasets && git clone https://github.com/BytedanceSpeech/seed-tts-eval.git
cd seed-tts-eval && git lfs pull
# model
modelscope download --model Qwen/Qwen3-TTS-12Hz-0.6B-Base --local_dir /root/models/Qwen3-TTS-12Hz-0.6B-Base
```

## 3. Data sampling (deterministic 100 prompts)

The benchmark loader uses `random.Random(0).shuffle`, so `NUM_PROMPTS=100` always selects the same 100 rows. You can pre-extract and persist them:

```python
python3 - <<'PY'
import pathlib, random
src = pathlib.Path("/root/datasets/seed-tts-eval/en/meta.lst")
dst = pathlib.Path("/root/datasets/seed-tts-100/en"); dst.mkdir(parents=True, exist_ok=True)
pw = dst/"prompt-wavs"
if not pw.exists():
    pw.symlink_to("/root/datasets/seed-tts-eval/en/prompt-wavs", target_is_directory=True)
rows = [l for l in src.read_text().splitlines() if l.strip() and not l.startswith("#")]
random.Random(0).shuffle(rows)          # same seed as the loader
(dst/"meta.lst").write_text("\n".join(rows[:100])+"\n")
print("locked", len(rows[:100]), "rows")
PY
```

Then use `DATASET=/root/datasets/seed-tts-100` (only a symlink + a 100-row `meta.lst`; no re-download needed).

## 4. Parameters (Single vs 1P1D, both 2 GPUs)

![parameter comparison](https://github.com/yurain26/vllm-omni/raw/feature/qwen3-tts-pd-disaggregation/examples/online_serving/qwen3_tts_pd/benchmark/assets/param_comparison.png)

> `min_tokens: 2` (single) avoids empty audio (#4962); `stop_token_ids: [2150]` (1P1D) enforces the codec EOS stop. The prefill-side `min_tokens` must be 1 (not 0): Mooncake only initiates the KV transfer when prefill ends with `finish_reason='length'`; setting 0 lets a first-token EOS end the step as `stop` and drop the transfer, so the decode side never receives the prefix KV.

## 5. Performance (`seed-tts-eval` en, 100 prompts/concurrency)

![benchmark results](https://github.com/yurain26/vllm-omni/raw/feature/qwen3-tts-pd-disaggregation/examples/online_serving/qwen3_tts_pd/benchmark/assets/benchmark_results.png)

- @ c=32: throughput **+13.5%**, RTF **−14%**; @ c=64: throughput **+19%**, RTF **−12%** (RTF still < 1.0).
- @ c=8: single wins (PD cross-stage overhead is more noticeable at low concurrency).

## 6. Run flow

1. **Prepare dataset**: clone `seed-tts-eval` per §2 (git-lfs).
2. **(Recommended) extract the deterministic 100-prompt subset**: per §3 to build `seed-tts-100`; or skip — with `DATASET=/root/datasets/seed-tts-eval` + `NUM_PROMPTS=100` the loader uses the same `random.Random(0)` seed and selects the same 100 rows, so results are identical.
3. **Run the benchmark** (below).

`run_all_bench.sh` iterates over each topology (single / 1p1d / 3p1d / 1p3d / 1p6d): ① `start_pd.sh` brings up the service and waits for `/health` → ② runs `vllm bench serve --omni` (openai-audio-speech backend, seed-tts dataset) per `CONCURRENCIES` level, saving the raw log / `summary.txt` / JSON / one self-describing check wav per level → ③ `stop_pd.sh` tears down the service and frees GPUs; finally it aggregates all topologies into a comparison table `SUMMARY_ALL.txt` (read this first).

```bash
cd /root/vllm-omni/examples/online_serving/qwen3_tts_pd/benchmark
MODEL=/root/models/Qwen3-TTS-12Hz-0.6B-Base \
DATASET=/root/datasets/seed-tts-eval LOCALE=en \
TOPOS="single 1p1d" CONCURRENCIES="8 32 64" NUM_PROMPTS=100 CHECK_AUDIO=0 \
bash run_all_bench.sh 2>&1 | tee results/cmp_run.log
# single topology only: bash start_pd.sh 1p1d | one-shot: bash bench_pd.sh 1p1d 8 50 zh | stop: bash stop_pd.sh 8091
```

Env vars `MODEL / HOST / PORT / DATASET / VLLM_OMNI_DIR / RESULT_ROOT` are all overridable; `start_pd.sh` auto-detects the vllm-omni repo root.

## 7. Test Plan

`pytest tests/test_pd_disaggregation.py`; manually deploy 1P1D via `qwen3_tts_pd_1p1d.yaml` and probe with `probe_1p1d.py`. E2E tests pass; `probe_1p1d.py` shows the `audio_codes` stream is bit-identical to the single-process baseline, with PD median TTFB within 3× of the baseline.

**Base:** `main`
