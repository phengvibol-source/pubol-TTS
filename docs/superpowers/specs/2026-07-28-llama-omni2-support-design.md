# LLaMA-Omni 2 Support Design

## Status

- Target repository: `vllm-project/vllm-omni`
- Baseline commit: `f775e8073219f30de1f359a9312b63ab91d90ef9`
- Target checkpoint: `ICTNLP/LLaMA-Omni2-0.5B`
- Code source inspected: `ictnlp/LLaMA-Omni2` at
  `c8afa9061a9c2d2c1919f7293f5492d946869752`
- Decoder checkpoint: `ICTNLP/cosy2_decoder`
- Scope: NVIDIA CUDA first; text and audio outputs; synchronous and
  `async_chunk` audio delivery

The model checkpoint is intended for academic, non-commercial use. The
vLLM-Omni implementation remains Apache-2.0, but documentation must preserve
the checkpoint's usage restriction.

## Goal

Add native vLLM-Omni support for LLaMA-Omni 2 so a request containing text
and/or speech can produce:

1. a normal streamed text response from the language model; and
2. speech audio generated concurrently from the same response.

The implementation must use vLLM-native autoregressive execution for both
Qwen2 decoders. It must not wrap the upstream Transformers `generate()` loop
or retain a Transformers `DynamicCache`.

## Non-Goals

- Supporting image or video input. LLaMA-Omni 2 is a speech-language model.
- Supporting the original LLaMA-Omni model.
- Supporting every LLaMA-Omni 2 size in the first validation matrix. The
  architecture should remain size-generic, but `0.5B` is the required
  checkpoint.
- Commercial redistribution or changing the model license.
- NPU, ROCm, or XPU enablement in the initial change.
- Voice cloning APIs. The initial implementation uses the reference prompt
  behavior shipped with LLaMA-Omni 2.
- Beam search in the speech generator. The upstream model only implements
  greedy or sampling generation for its concurrent text/speech path.

## Evidence Used for the Design

The `ICTNLP/LLaMA-Omni2-0.5B` checkpoint contains 1,079 tensors:

| Prefix | Role | Tensor count |
| --- | --- | ---: |
| `model.layers.*` | Thinker Qwen2 decoder | 288 |
| `model.speech_encoder.*` | Whisper large-v3 audio encoder | 487 |
| `model.speech_projector.*` | Concatenating speech projector | 4 |
| `speech_generator.model.*` | Talker Qwen2 decoder | 291 |
| `speech_generator.input_proj.*` | Thinker hidden-state projection | 4 |
| `speech_generator.gate.*` | Text/hidden-state fusion gate | 2 |
| `model.embed_tokens.weight`, `model.norm.weight`, `lm_head.weight` | Thinker embedding, norm, head | 3 |

Both decoders are 24-layer Qwen2 models with hidden size 896, 14 attention
heads, 2 KV heads, and intermediate size 4864. This permits reuse of vLLM's
Qwen2 model, fused QKV and gate/up projections, paged KV cache, tensor
parallel layers, logits processor, and sampler.

The upstream generation loop uses `stream_params="(3,10)"`: after every three
new text tokens, the speech generator may emit up to ten speech-unit tokens.
At text completion it appends `<sep>` and drains the remaining speech units.

## Architecture

The pipeline has three stages:

```text
text/audio request
       |
       v
+-------------------+      hidden states + token ids
| Stage 0: Thinker  | -------------------------------+
| Whisper + Qwen2   |                                |
| text output       |                                v
+-------------------+                    +-------------------+
                                             Stage 1: Talker
                                             Qwen2 unit LM
                                             unit-token output
                                           +-------------------+
                                                      |
                                                      | unit chunks
                                                      v
                                           +-------------------+
                                           | Stage 2: Code2Wav |
                                           | CosyVoice2 flow   |
                                           | + HiFT vocoder    |
                                           | audio output      |
                                           +-------------------+
```

Stage 0 and Stage 1 are `LLM_AR` stages and therefore receive independent
vLLM schedulers and paged KV caches. Stage 2 is an `LLM_GENERATION` stage
because it consumes accumulated or incremental codec tokens and returns
waveform tensors rather than sampled logits.

The default deploy configuration uses separate devices for Stage 0 and
Stage 1 because vLLM-Omni currently permits only one autoregressive model
stage per chip. Stage 2 may share the Stage 1 device.

## Components

### Configuration

Add an in-tree Transformers config for model type
`omni2_speech2s_qwen2`. It extends `Qwen2Config` with:

- speech encoder type and dimensions;
- speech projector settings;
- nested Talker Qwen2 config;
- `unit_vocab_size`;
- parsed integer stream parameters instead of runtime `eval`;
- optional decoder model identifier/path.

The config parser validates:

- `speech_encoder_type == "whisper"`;
- `speech_projector_type == "linear"`;
- positive stream chunk sizes;
- matching Thinker and Talker hidden dimensions where required by the
  projection/gate checkpoint;
- the presence of `speech_generator`.

### Unified Model Wrapper

`LlamaOmni2ForConditionalGeneration` chooses a stage from
`vllm_config.model_config.model_stage`:

- `thinker` -> `LlamaOmni2ThinkerForConditionalGeneration`
- `talker` -> `LlamaOmni2TalkerForConditionalGeneration`
- `code2wav` -> `LlamaOmni2Code2Wav`

It delegates `forward`, `compute_logits`, embedding helpers, and
`load_weights` to the active stage. The public architecture name matches the
checkpoint architecture:

`Omni2Speech2SQwen2ForCausalLM`

Separate internal architecture names are registered for stage construction.

### Stage 0: Thinker

The Thinker consists of:

1. Whisper large-v3 encoder loaded from `model.speech_encoder.*`;
2. a concatenate-and-project adapter loaded from
   `model.speech_projector.*`;
3. a vLLM Qwen2 causal LM loaded from `model.*` and `lm_head.*`.

The Thinker implements `SupportsMultiModal` and registers an audio processor.
The processor accepts the normal vLLM audio input forms and produces 128-bin
Whisper log-mel features plus valid frame lengths. It replaces each
`<speech>` placeholder with the projected speech feature sequence.

Feature processing preserves the upstream semantics:

1. run the Whisper encoder;
2. update length by `(length + 1) // 2`;
3. drop trailing frames that do not fill the projector's group of five;
4. concatenate groups of five 1280-dimensional frames;
5. apply `linear1 -> ReLU -> linear2`;
6. insert projected rows at the speech placeholder position.

The Qwen2 decoder is initialized through vLLM's registered Qwen2
implementation. This is the mechanism that supplies:

- vLLM `Attention`;
- PagedAttention and paged KV-cache ownership;
- fused QKV and fused gate/up projections;
- `ColumnParallelLinear` and `RowParallelLinear`;
- pipeline-parallel compatibility inherited from Qwen2;
- standard logits processing and sampling.

The Thinker returns `OmniOutput` with:

- `text_hidden_states` for normal text logits;
- the input embedding row and final hidden-state row required by the
  Talker in `multimodal_outputs`;
- enough token-alignment metadata to distinguish prompt rows from generated
  rows.

`compute_logits()` returns the normal vLLM contract:
`[num_selected_tokens, 151936]`. Tensor-parallel vocabulary sharding and
gathering remain internal to the reused vLLM embedding/head implementation.

### Stage 1: Talker

The Talker consists of:

- a second vLLM Qwen2 causal LM built from `config.speech_generator`;
- tied input/output embeddings for the 158,227-token Talker vocabulary;
- `speech_generator.input_proj`, a two-layer MLP;
- `speech_generator.gate`, which fuses projected Thinker hidden states with
  embeddings of generated text tokens.

For a newly available text-token block:

```text
projected = input_proj(thinker_hidden)
text_embed = talker_embedding(text_token)
gate = sigmoid(gate_linear(concat(projected, text_embed)))
fused = projected * gate + text_embed * (1 - gate)
```

Fused rows are appended to the Talker prompt. The Talker then samples unit
tokens from its own Qwen2 vocabulary.

The upstream tokenizer encodes units as textual tokens. Stage 1 converts
sampled Talker vocabulary IDs to integer CosyVoice2 unit IDs before exposing
`codes.audio`. Invalid or special tokens are rejected rather than silently
forwarded.

#### Stream scheduling

State is maintained per request:

- count of consumed Thinker text tokens;
- pending fused Talker input rows;
- emitted Talker tokens;
- whether the final `<sep>` row was appended;
- whether the Talker reached EOS.

Rules:

1. every three newly generated Thinker tokens makes one Talker chunk
   eligible;
2. a non-final chunk may generate at most ten Talker tokens;
3. the final chunk appends the Talker `<sep>` embedding and drains until EOS
   or the configured safety limit;
4. batch requests keep independent state;
5. cancellation and terminal output remove all per-request state.

The implementation must not use Python `eval(config.stream_params)`.

The Talker logits path uses vLLM's normal Qwen2 logits processor and sampler.
The externally transferred codec tensor is one-dimensional unit IDs, not
Talker-vocabulary logits.

### Stage 2: Code2Wav

Stage 2 loads `ICTNLP/cosy2_decoder` through a per-stage `model` entry in the
deploy YAML. Required files include:

- `cosyvoice.yaml`;
- `flow.pt`;
- `hift.pt`;
- `campplus.onnx`;
- `speech_tokenizer_v2.onnx`;
- speaker metadata and the nested `CosyVoice-BlankEN` resources.

The implementation adapts the existing vLLM-Omni CosyVoice code rather than
copying the upstream repository wholesale. It preserves the LLaMA-Omni 2
reference decoder behavior:

- 24 kHz output;
- flow pre-lookahead;
- mel cache of eight frames;
- HiFT source cache;
- overlap fade-in/fade-out;
- prompt speaker embedding;
- final cache flush.

Code2Wav accepts:

- a complete unit sequence in synchronous mode; or
- monotonically increasing unit chunks in `async_chunk` mode.

Each request owns an isolated decoder session. Sessions are cleaned up after
completion, cancellation, or decoding failure.

## Pipeline and Data Contracts

### Pipeline topology

| Stage | Name | Execution | Input | Final output |
| --- | --- | --- | --- | --- |
| 0 | `thinker` | `LLM_AR` | text + audio | text |
| 1 | `talker` | `LLM_AR` | Thinker token IDs and aligned hidden states | no |
| 2 | `code2wav` | `LLM_GENERATION` | CosyVoice2 unit IDs | audio |

Stage 0 uses `engine_output_type="latent"` and owns the tokenizer. Stage 1
also uses `engine_output_type="latent"`. Stage 2 uses
`engine_output_type="audio"`.

### Thinker to Talker

The payload uses structured keys:

- `ids.output`: newly generated text token IDs;
- `embed.decode`: corresponding text input-embedding rows;
- `hidden_states.output`: corresponding final hidden-state rows;
- `meta.finished`: Thinker terminal flag.

The processor validates equal row counts. Mismatches fail the request with a
diagnostic containing request ID and tensor shapes.

The synchronous full-payload processor accumulates all generated rows. The
`async_chunk` processor sends only deltas and uses connector-owned
per-request state to avoid duplicate rows.

### Talker to Code2Wav

The payload uses:

- `codes.audio`: newly decoded integer unit IDs;
- `meta.finished`: Talker terminal flag.

The synchronous token-only path creates a legal Stage 2 request while the
full payload supplies the accumulated units. The `async_chunk` path forwards
only newly emitted units and may emit a terminal empty payload to flush the
decoder.

No text prompt IDs, Talker special IDs, negative placeholders, or EOS tokens
may reach Code2Wav.

## Weight Loading and Tensor Parallelism

### Thinker mapping

| Checkpoint prefix | vLLM component |
| --- | --- |
| `model.layers.*` | Qwen2 `model.layers.*` |
| `model.embed_tokens.*` | Qwen2 embedding |
| `model.norm.*` | Qwen2 final norm |
| `lm_head.*` | Qwen2 LM head |
| `model.speech_encoder.*` | Whisper encoder |
| `model.speech_projector.*` | speech projector |

Qwen2's loader handles:

- `q_proj`, `k_proj`, `v_proj` -> fused `qkv_proj`;
- `gate_proj`, `up_proj` -> fused `gate_up_proj`;
- tensor-parallel shards;
- tied embeddings and LM-head behavior.

Whisper and projector weights use explicit prefix mapping and the parameter
weight loaders. Replicated encoder/projector layers are the initial
implementation; TP applies to both Qwen2 decoders. Unsupported PP/TP layouts
must fail during model construction rather than produce partial loads.

### Talker mapping

| Checkpoint prefix | vLLM component |
| --- | --- |
| `speech_generator.model.model.*` | Talker Qwen2 body |
| `speech_generator.model.lm_head.*` | Talker LM head |
| `speech_generator.input_proj.*` | Talker input projection |
| `speech_generator.gate.*` | Talker fusion gate |

The weight-loader test must account for every checkpoint tensor exactly once
or list it in a narrowly documented ignore set. Missing core decoder,
projection, gate, encoder, or head weights are fatal.

Stage 2 loads its own `.pt` files internally and must verify all expected
flow and vocoder keys with `strict=True`, allowing only explicitly converted
prefixes such as `generator.` removal for HiFT.

## Registration and Files

Expected production files:

```text
vllm_omni/transformers_utils/configs/llama_omni2.py
vllm_omni/model_executor/models/llama_omni2/__init__.py
vllm_omni/model_executor/models/llama_omni2/config.py
vllm_omni/model_executor/models/llama_omni2/llama_omni2.py
vllm_omni/model_executor/models/llama_omni2/llama_omni2_thinker.py
vllm_omni/model_executor/models/llama_omni2/llama_omni2_talker.py
vllm_omni/model_executor/models/llama_omni2/llama_omni2_code2wav.py
vllm_omni/model_executor/models/llama_omni2/pipeline.py
vllm_omni/model_executor/stage_input_processors/llama_omni2.py
vllm_omni/deploy/llama_omni2.yaml
recipes/ICTNLP/LLaMA-Omni2.md
```

Registries to update:

- `vllm_omni/model_executor/models/registry.py`
- `vllm_omni/config/pipeline_registry.py`
- the in-tree Transformers config registry used by vLLM-Omni
- `docs/models/supported_models.md`

Registered architecture names:

- `Omni2Speech2SQwen2ForCausalLM`
- `LlamaOmni2ThinkerForConditionalGeneration`
- `LlamaOmni2TalkerForConditionalGeneration`
- `LlamaOmni2Code2Wav`

The pipeline registry key is `omni2_speech2s_qwen2`, matching the checkpoint
`model_type`.

## Deployment Defaults

The bundled deploy YAML:

- enables `async_chunk`;
- places Thinker on device 0;
- places Talker and Code2Wav on device 1;
- points Stage 0 and Stage 1 at the user-supplied root model;
- points Stage 2 at `ICTNLP/cosy2_decoder` through its stage `model`;
- disables prefix caching initially because cross-stage hidden-state
  alignment must be validated before enabling it;
- uses greedy text defaults and the upstream Talker sampling defaults;
- caps final Talker drain to prevent a malformed checkpoint from generating
  indefinitely.

Users may replace Stage 2's model with a local `cosy2_decoder` path in a
custom deploy YAML.

## Error Handling

Fail early with actionable errors for:

- unsupported model stage;
- malformed or missing nested Talker config;
- unsupported speech encoder or projector type;
- missing `<speech>` placeholder for supplied audio;
- placeholder/audio count mismatch;
- invalid mel shape or length;
- Thinker ID/embedding/hidden-state row mismatch;
- invalid Talker token-to-unit conversion;
- missing decoder assets;
- Talker or decoder safety-limit exhaustion;
- non-monotonic or duplicated async unit chunks.

Request-scoped state must be cleaned in `finally` paths. One failed request
must not poison another request's Talker or decoder cache.

## Testing Strategy

### Unit tests

1. Config parsing and validation.
2. Audio placeholder replacement and projected sequence lengths.
3. Speech projector grouping and trailing-frame handling.
4. Thinker/Talker stage selection.
5. Thinker logits vocabulary shape.
6. Talker fusion formula and shape.
7. Three-text-token/ten-unit scheduling.
8. Final `<sep>` drain and EOS handling.
9. Talker tokenizer ID to unit ID conversion.
10. Synchronous and async stage processors.
11. Duplicate/misaligned chunk rejection.
12. Code2Wav cache update, overlap, and final flush with lightweight fake
    flow/HiFT modules.
13. Registry and pipeline auto-detection.
14. Deploy YAML parsing and per-stage model override.

### Weight-loading tests

Use synthetic tensors and safetensors metadata to prove:

- fused QKV mapping;
- fused gate/up mapping;
- Thinker and Talker prefix routing;
- TP shard selection;
- tied embedding handling;
- Whisper/projector loading;
- complete key accounting.

The 3.86 GB checkpoint is not downloaded in normal unit CI.

### CPU/meta smoke tests

- construct each stage on meta or CPU with a tiny derived config;
- run a minimal Thinker text-only forward;
- run a minimal Talker forward and logits computation;
- run Code2Wav with fake decoder modules;
- assert no Transformers `DynamicCache` or upstream `.generate()` path is
  invoked.

### GPU integration tests

Required before declaring full support:

1. Load `ICTNLP/LLaMA-Omni2-0.5B` on CUDA.
2. Run text-only input and compare deterministic text tokens against the
   upstream implementation for a short prompt.
3. Run speech input and verify non-empty, finite projected features and text
   output.
4. Run speech-to-speech synchronous output and verify a valid 24 kHz waveform.
5. Run `async_chunk` and verify:
   - more than one audio chunk;
   - monotonically increasing unit consumption;
   - exactly one final flush;
   - concatenated streaming audio has the expected duration tolerance versus
     synchronous audio.
6. Run two concurrent requests and verify state isolation.
7. Run TP=2 for both AR stages and compare token outputs with TP=1 under
   greedy sampling.

GPU tests may be marked large/optional in public CI, but their commands and
observed results must be recorded in the recipe or PR evidence.

### API tests

- `/v1/chat/completions` accepts text plus audio content.
- text deltas remain valid OpenAI-compatible chunks.
- the final response exposes audio through vLLM-Omni's existing multimodal
  output mechanism.
- `/v1/completions` is rejected if it cannot represent the required chat
  template and speech placeholder semantics.

## Acceptance Criteria

Support is complete only when all of the following are true:

- the checkpoint auto-detects without `trust_remote_code`;
- Thinker, Talker, and Code2Wav are registered and constructible;
- both Qwen2 stages use vLLM attention, paged KV caches, sampling, and TP
  layers;
- speech input is inserted at the correct placeholder with validated lengths;
- text logits and Talker logits have correct vocabulary dimensions;
- every checkpoint key is loaded or explicitly justified;
- synchronous text plus audio generation works;
- streaming audio generation emits multiple chunks and flushes correctly;
- TP=2 parity is demonstrated on CUDA;
- unit, config, processor, and weight-loader tests pass;
- GPU end-to-end evidence is recorded;
- supported-model documentation and a runnable recipe are included.

Passing imports, registry resolution, synthetic tests, or a text-only request
alone does not satisfy these criteria.

## Implementation Order

1. Config, registry skeleton, and pipeline/deploy parsing tests.
2. Thinker multimodal processor and Qwen2 wrapper.
3. Thinker weight loading and text/speech-input tests.
4. Talker model, fusion, state machine, and weight loading.
5. Stage processors for synchronous and async hidden-state/unit transfer.
6. Code2Wav adaptation and fake-module tests.
7. Documentation and API tests.
8. Real checkpoint CUDA smoke.
9. Streaming, concurrency, and TP=2 validation.
10. Final checkpoint-key and prompt-to-artifact audit.
