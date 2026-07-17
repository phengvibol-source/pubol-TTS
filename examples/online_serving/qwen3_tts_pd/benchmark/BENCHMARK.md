# Qwen3-TTS Prefill-Decode (PD) Disaggregation — Benchmark Report

This document records the benchmark setup and results comparing the
**single-instance baseline** (`qwen3_tts.yaml`) against the
**1P1D PD pipeline** (`qwen3_tts_pd_1p1d.yaml`) for Qwen3-TTS.

## 1. Dataset

| Item | Value |
|------|-------|
| Source | `seed-tts-eval/en` (standard Seed-TTS eval set) |
| Locale | English (`en`) |
| Request type | Short-sentence TTS synthesis |
| Sample size | **100 prompts** per concurrency level (deterministic, seed=0, reproducible across topologies) |

### How the 100-sample subset is locked

The benchmark loader uses deterministic shuffling (`random.Random(0).shuffle()`),
so every run with `NUM_PROMPTS=100` picks the same 100 rows. For extra safety we
pre-extract and persist them as an independent dataset:

```bash
python3 - <<'PY'
import pathlib, random
src = pathlib.Path("/root/datasets/seed-tts-eval/en/meta.lst")
dst = pathlib.Path("/root/datasets/seed-tts-100/en")
dst.mkdir(parents=True, exist_ok=True)
pw = dst / "prompt-wavs"
if not pw.exists():
    pw.symlink_to("/root/datasets/seed-tts-eval/en/prompt-wavs",
                  target_is_directory=True)
rows = [l for l in src.read_text().splitlines()
        if l.strip() and not l.startswith("#")]
random.Random(0).shuffle(rows)
(dst / "meta.lst").write_text("\n".join(rows[:100]) + "\n")
print(f"locked {min(100, len(rows))} rows -> {dst / 'meta.lst'}")
PY
```

Then use `DATASET=/root/datasets/seed-tts-100` in all benchmarks.
No new downloads — only a symlink plus a 100-row `meta.lst`.

## 2. Parameter Alignment (Single vs 1P1D)

Both topologies use **2 GPUs**. Key parameters are aligned for a fair comparison.

| Param | Single talker<br>(GPU0) | 1P1D prefill<br>(GPU0) | 1P1D decode<br>(GPU1) | Single code2wav<br>(GPU1) | 1P1D code2wav<br>(GPU0) |
|-------|------------------------|------------------------|----------------------|--------------------------|------------------------|
| `max_num_seqs` | 256 | 256 | 256 | **128** | 128 |
| `gpu_memory_utilization` | **0.6** | 0.5 | 0.6 | 0.5 | 0.5 |
| `max_num_batched_tokens` | **4096** | 4096 | 4096 | 65536 | 65536 |
| `max_model_len` | 4096 | 4096 | 4096 | 65536 | 65536 |
| `temperature` | 0.9 | 0.9 | 0.9 | 0.0 | 0.0 |
| `max_tokens` | 4096 | 4096 | 4096 | 65536 | 65536 |
| `repetition_penalty` | 1.05 | 1.05 | 1.05 | 1.0 | 1.0 |
| `min_tokens` | 2 | — | — | — | — |
| `stop_token_ids` | — | `[2150]` | `[2150]` | — | — |

> **Note:** `min_tokens: 2` on single prevents empty-audio (#4962).
> `stop_token_ids: [2150]` on 1P1D enforces the codec EOS stop.
> These are model-specific guardrails, not performance-affecting differences.

![parameter comparison](https://github.com/yurain26/vllm-omni/raw/feature/qwen3-tts-pd-disaggregation/examples/online_serving/qwen3_tts_pd/benchmark/assets/param_comparison.png)

## 3. Startup Commands

```bash
cd /root/vllm-omni/examples/online_serving/qwen3_tts_pd/benchmark

# Full automated benchmark (auto start/stop service, sweep concurrencies):
MODEL=/root/models/Qwen3-TTS-12Hz-0.6B-Base \
DATASET=/root/datasets/seed-tts-eval LOCALE=en \
TOPOS="single 1p1d" CONCURRENCIES="8 32 64" NUM_PROMPTS=100 CHECK_AUDIO=0 \
bash run_all_bench.sh 2>&1 | tee results/cmp_run.log

# Manual: start a single service only
#   Single baseline  -> bash start_pd.sh single
#   1P1D pipeline    -> bash start_pd.sh 1p1d
```

`run_all_bench.sh` resolves `single` to `qwen3_tts.yaml` automatically (no
`--stage-configs-path`), and `1p1d` to `qwen3_tts_pd_1p1d.yaml` explicitly.

## 4. Results

**Model:** `Qwen3-TTS-12Hz-0.6B-Base`
**Dataset:** `seed-tts-eval`, locale=en, 100 prompts/concurrency
**Concurrencies:** 8 / 32 / 64

| TOPO | Conc | ReqThru (r/s) | MeanTTFP (ms) | MeanE2EL (ms) | MeanRTF |
|------|-----:|--------------:|--------------:|--------------:|--------:|
| single | 8  | **7.30**  | **305.15** | **1083.86** | **0.26** |
| single | 32 | 11.32    | 1050.57   | 2636.12    | 0.65    |
| single | 64 | 11.08    | 2214.58   | 4845.75    | 1.16    |
| 1p1d  | 8  | 6.51     | 497.29    | 1211.68    | 0.30    |
| 1p1d  | 32 | **14.53** | **771.46** | **2038.38** | **0.49** |
| 1p1d  | 64 | **15.38** | **1622.00** | **3607.66** | **0.87** |

![benchmark results](https://github.com/yurain26/vllm-omni/raw/feature/qwen3-tts-pd-disaggregation/examples/online_serving/qwen3_tts_pd/benchmark/assets/benchmark_results.png)

## 5. Analysis & Takeaways

✅ **1P1D outperforms Single at medium-to-high concurrency:**
- @ **c=32**: throughput **+28%** (14.53 vs 11.32), RTF **−25%** (0.49 vs 0.65)
- @ **c=64**: throughput **+39%** (15.38 vs 11.08), RTF **−25%** (0.87 vs 1.16)

📉 **Single wins at low concurrency (c=8):**
- Throughput **+12%** (7.30 vs 6.51), lower TTFP & E2EL
- Reason: the PD pipeline adds inter-stage communication overhead; when the
  request rate is low, the single-instance path has less scheduling latency.

🔑 **Key insight:** Prefill-Decode disaggregation delivers substantial
throughput gains under sustained load (c ≥ 32) while keeping the real-time
factor (RTF) well below 1.0 even at c=64. This confirms the PD split architecture
is effective for production TTS serving with concurrent user traffic.
