# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from vllm_omni.model_executor.models.ming_flash_omni.talker_audio_batch import (
    batched_audio_step,
    stop_decision_mask,
    validate_compatible_audio_states,
)
from vllm_omni.model_executor.models.ming_flash_omni.talker_module import (
    MingAudioGenerator,
    build_tts_input,
    build_tts_prompt_token_ids,
)
from vllm_omni.model_executor.models.ming_flash_omni.talker_paged_lm import MingTalkerPagedLM
from vllm_omni.model_executor.models.ming_flash_omni.talker_request_state import (
    MingTalkerRequestState,
    MingTalkerStateManager,
    _stable_request_seed,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _FakeQwen2Backbone(torch.nn.Module):
    def __init__(self, *, vllm_config, prefix: str = "") -> None:
        super().__init__()
        self.vllm_config = vllm_config
        self.prefix = prefix
        hidden_size = int(vllm_config.model_config.hf_config.hidden_size)
        self.embed_tokens = torch.nn.Embedding(16, hidden_size)
        self.forward_calls = []
        self.empty_intermediate_calls = []
        self.loaded_weight_names = []

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(self, *, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        self.forward_calls.append(
            {
                "input_ids_shape": tuple(input_ids.shape),
                "positions_shape": tuple(positions.shape),
                "inputs_embeds_shape": None if inputs_embeds is None else tuple(inputs_embeds.shape),
                "intermediate_tensors": intermediate_tensors,
            }
        )
        if inputs_embeds is not None:
            return inputs_embeds + positions.reshape(-1, 1).to(inputs_embeds.dtype)
        return self.embed_input_ids(input_ids)

    def make_empty_intermediate_tensors(self, batch_size: int, dtype: torch.dtype, device: torch.device):
        self.empty_intermediate_calls.append((batch_size, dtype, device))
        return {"batch_size": batch_size, "dtype": dtype, "device": device}

    def load_weights(self, weights):
        self.loaded_weight_names = [name for name, _ in weights]
        return set(self.loaded_weight_names)


class _FakeTokenizer:
    _special = {
        "<|vision_start|>": 100,
        "<|vision_pad|>": 101,
        "<|vision_end|>\n": 102,
        "<audio>": 103,
        "<audioPatch>": 104,
        "<|im_end|>": 105,
    }

    def encode(self, text: str):
        if text in self._special:
            return [self._special[text]]
        if not text:
            return []
        return [200 + (sum(ord(ch) for ch in text) % 1000), len(text)]


def _fake_vllm_config(
    *,
    hidden_size: int = 4,
    num_attention_heads: int = 2,
    num_key_value_heads: int = 1,
    num_hidden_layers: int = 3,
    block_size: int = 16,
):
    hf_config = SimpleNamespace(
        hidden_size=hidden_size,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        num_hidden_layers=num_hidden_layers,
    )
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=hf_config,
            hf_text_config=hf_config,
            dtype=torch.float16,
        ),
        cache_config=SimpleNamespace(block_size=block_size),
    )


class _FakeVllmConfigWithHFConfig:
    def __init__(self, parent_hf_config) -> None:
        self.model_config = SimpleNamespace(
            hf_config=parent_hf_config,
            hf_text_config=parent_hf_config,
            dtype=torch.float16,
        )
        self.cache_config = SimpleNamespace(block_size=16)
        self.with_hf_config_calls = []

    def with_hf_config(self, hf_config):
        self.with_hf_config_calls.append(hf_config)
        cloned = SimpleNamespace(
            model_config=SimpleNamespace(
                hf_config=hf_config,
                hf_text_config=SimpleNamespace(hidden_size=999),
                dtype=torch.float16,
            ),
            cache_config=self.cache_config,
        )
        return cloned


class TestMingTalkerPagedLM:
    def test_constructs_backbone_and_embeds_input_ids(self) -> None:
        lm = MingTalkerPagedLM(vllm_config=_fake_vllm_config(), prefix="talker.model", model_cls=_FakeQwen2Backbone)

        input_ids = torch.tensor([1, 2, 3])
        embeds = lm.embed_input_ids(input_ids)

        assert lm.hidden_size == 4
        assert lm.model.prefix == "talker.model"
        assert embeds.shape == (3, 4)

    def test_get_input_embeddings_exposes_inner_embedding_callable(self) -> None:
        lm = MingTalkerPagedLM(vllm_config=_fake_vllm_config(), model_cls=_FakeQwen2Backbone)
        input_ids = torch.tensor([[1, 2, 3]])

        embedder = lm.get_input_embeddings()

        assert embedder is lm.model.embed_tokens
        assert torch.equal(embedder(input_ids), lm.embed_input_ids(input_ids))

    def test_explicit_hf_config_is_passed_to_inner_backbone_without_mutating_parent(self) -> None:
        vllm_config = _fake_vllm_config(hidden_size=8)
        qwen2_config = SimpleNamespace(
            hidden_size=4,
            num_attention_heads=2,
            num_key_value_heads=1,
            num_hidden_layers=3,
        )

        lm = MingTalkerPagedLM(vllm_config=vllm_config, hf_config=qwen2_config, model_cls=_FakeQwen2Backbone)

        assert lm.hidden_size == 4
        assert lm.model.vllm_config.model_config.hf_config is qwen2_config
        assert lm.model.vllm_config.model_config.hf_text_config is qwen2_config
        assert vllm_config.model_config.hf_config.hidden_size == 8
        assert vllm_config.model_config.hf_text_config.hidden_size == 8

    def test_explicit_hf_config_prefers_vllm_with_hf_config_helper(self) -> None:
        parent_config = SimpleNamespace(
            hidden_size=8,
            num_attention_heads=2,
            num_key_value_heads=1,
            num_hidden_layers=3,
        )
        vllm_config = _FakeVllmConfigWithHFConfig(parent_config)
        qwen2_config = SimpleNamespace(
            hidden_size=4,
            num_attention_heads=2,
            num_key_value_heads=1,
            num_hidden_layers=3,
        )

        lm = MingTalkerPagedLM(vllm_config=vllm_config, hf_config=qwen2_config, model_cls=_FakeQwen2Backbone)

        assert vllm_config.with_hf_config_calls == [qwen2_config]
        assert lm.model.vllm_config.model_config.hf_config is qwen2_config
        assert lm.model.vllm_config.model_config.hf_text_config is qwen2_config
        assert vllm_config.model_config.hf_config is parent_config
        assert vllm_config.model_config.hf_text_config is parent_config

    def test_forward_flattens_inputs_for_vllm_qwen2(self) -> None:
        lm = MingTalkerPagedLM(vllm_config=_fake_vllm_config(), model_cls=_FakeQwen2Backbone)
        inputs_embeds = torch.ones(1, 2, 4)
        positions = torch.tensor([[0, 1]])

        out = lm(input_ids=None, positions=positions, inputs_embeds=inputs_embeds)

        assert out.shape == (2, 4)
        assert torch.equal(out[0], torch.ones(4))
        assert torch.equal(out[1], torch.full((4,), 2.0))
        assert lm.model.forward_calls == [
            {
                "input_ids_shape": (2,),
                "positions_shape": (2,),
                "inputs_embeds_shape": (2, 4),
                "intermediate_tensors": None,
            }
        ]

    def test_forward_rejects_scheduler_row_mismatch_before_backbone_call(self) -> None:
        lm = MingTalkerPagedLM(vllm_config=_fake_vllm_config(), model_cls=_FakeQwen2Backbone)

        with pytest.raises(RuntimeError, match="input_ids=2, positions=1"):
            lm(input_ids=torch.tensor([1, 2]), positions=torch.tensor([0]), inputs_embeds=torch.ones(2, 4))

        assert lm.model.forward_calls == []

    def test_forward_rejects_input_embed_row_mismatch_before_backbone_call(self) -> None:
        lm = MingTalkerPagedLM(vllm_config=_fake_vllm_config(), model_cls=_FakeQwen2Backbone)

        with pytest.raises(RuntimeError, match="input_ids=2, inputs_embeds=1"):
            lm(input_ids=torch.tensor([1, 2]), positions=torch.tensor([0, 1]), inputs_embeds=torch.ones(1, 4))

        assert lm.model.forward_calls == []

    def test_forward_rejects_input_embed_hidden_size_mismatch_before_flatten(self) -> None:
        lm = MingTalkerPagedLM(vllm_config=_fake_vllm_config(), model_cls=_FakeQwen2Backbone)

        with pytest.raises(ValueError, match="hidden size mismatch: got 2, expected 4"):
            lm(input_ids=None, positions=torch.tensor([0, 1]), inputs_embeds=torch.ones(1, 2, 2))

        assert lm.model.forward_calls == []

    def test_forward_rejects_input_embed_rank_before_backbone_call(self) -> None:
        lm = MingTalkerPagedLM(vllm_config=_fake_vllm_config(), model_cls=_FakeQwen2Backbone)

        with pytest.raises(ValueError, match=r"inputs_embeds must be 2D or 3D, got shape=\(\)"):
            lm(
                input_ids=None,
                positions=torch.tensor([0]),
                inputs_embeds=torch.tensor(1.0),
            )

        assert lm.model.forward_calls == []

    def test_forward_rejects_integer_input_embeds_before_backbone_call(self) -> None:
        lm = MingTalkerPagedLM(vllm_config=_fake_vllm_config(), model_cls=_FakeQwen2Backbone)

        with pytest.raises(ValueError, match="inputs_embeds must be floating point"):
            lm(
                input_ids=torch.tensor([1]),
                positions=torch.tensor([0]),
                inputs_embeds=torch.ones(1, 4, dtype=torch.long),
            )

        assert lm.model.forward_calls == []

    def test_forward_requires_positions_for_paged_attention(self) -> None:
        lm = MingTalkerPagedLM(vllm_config=_fake_vllm_config(), model_cls=_FakeQwen2Backbone)

        with pytest.raises(ValueError, match="positions must be provided"):
            lm(input_ids=torch.tensor([1]), positions=None, inputs_embeds=torch.ones(1, 4))

        assert lm.model.forward_calls == []

    def test_forward_rejects_float_positions_before_backbone_call(self) -> None:
        lm = MingTalkerPagedLM(vllm_config=_fake_vllm_config(), model_cls=_FakeQwen2Backbone)

        with pytest.raises(ValueError, match="positions must be int32 or int64"):
            lm(
                input_ids=torch.tensor([1]),
                positions=torch.tensor([0.0]),
                inputs_embeds=torch.ones(1, 4),
            )

        assert lm.model.forward_calls == []

    def test_forward_rejects_float_input_ids_before_backbone_call(self) -> None:
        lm = MingTalkerPagedLM(vllm_config=_fake_vllm_config(), model_cls=_FakeQwen2Backbone)

        with pytest.raises(ValueError, match="input_ids must be int32 or int64"):
            lm(
                input_ids=torch.tensor([1.0]),
                positions=torch.tensor([0]),
                inputs_embeds=torch.ones(1, 4),
            )

        assert lm.model.forward_calls == []

    def test_forward_rejects_tensor_device_mismatch_before_backbone_call(self) -> None:
        lm = MingTalkerPagedLM(vllm_config=_fake_vllm_config(), model_cls=_FakeQwen2Backbone)

        with pytest.raises(RuntimeError, match="device mismatch: input_ids=cpu, inputs_embeds=meta"):
            lm(
                input_ids=torch.tensor([1]),
                positions=torch.tensor([0]),
                inputs_embeds=torch.empty(1, 4, device="meta"),
            )

        assert lm.model.forward_calls == []

    def test_delegates_empty_intermediate_tensors_to_inner_backbone(self) -> None:
        lm = MingTalkerPagedLM(vllm_config=_fake_vllm_config(), model_cls=_FakeQwen2Backbone)
        device = torch.device("cpu")

        out = lm.make_empty_intermediate_tensors(2, torch.float32, device)

        assert out == {"batch_size": 2, "dtype": torch.float32, "device": device}
        assert lm.model.empty_intermediate_calls == [(2, torch.float32, device)]

    def test_load_weights_strips_wrapper_prefix_and_delegates(self) -> None:
        lm = MingTalkerPagedLM(vllm_config=_fake_vllm_config(), model_cls=_FakeQwen2Backbone)
        weights = [
            ("model.embed_tokens.weight", torch.zeros(16, 4)),
            ("model.layers.0.self_attn.q_proj.weight", torch.zeros(4, 4)),
        ]

        loaded = lm.load_weights(weights)

        assert lm.model.loaded_weight_names == [
            "embed_tokens.weight",
            "layers.0.self_attn.q_proj.weight",
        ]
        assert loaded == {
            "model.embed_tokens.weight",
            "model.layers.0.self_attn.q_proj.weight",
        }

    def test_kv_cache_spec_is_derived_from_config(self) -> None:
        lm = MingTalkerPagedLM(
            vllm_config=_fake_vllm_config(
                hidden_size=12,
                num_attention_heads=3,
                num_key_value_heads=1,
                num_hidden_layers=5,
                block_size=32,
            ),
            model_cls=_FakeQwen2Backbone,
        )

        spec = lm.kv_cache_spec()

        assert spec == {
            "num_hidden_layers": 5,
            "num_attention_heads": 3,
            "num_key_value_heads": 1,
            "hidden_size": 12,
            "head_size": 4,
            "block_size": 32,
            "dtype": "torch.float16",
        }
        assert "need_send_cache" not in spec
        assert "need_recv_cache" not in spec


class TestMingTalkerStateManager:
    def test_create_get_and_evict_state(self) -> None:
        manager = MingTalkerStateManager()
        his_lat = torch.zeros(1, 8, 4)

        state = manager.create("req-1", his_lat=his_lat, max_steps=7, cfg=1.5, sigma=0.2, temperature=0.0)

        assert "req-1" in manager
        assert len(manager) == 1
        assert manager.get("req-1") is state
        assert state.req_id == "req-1"
        assert state.his_lat is his_lat
        assert state.max_steps == 7
        assert state.cfg == 1.5
        assert state.seed == _stable_request_seed("req-1")
        assert state.generator is not None

        manager.evict("req-1")

        assert "req-1" not in manager
        assert len(manager) == 0

    def test_create_rejects_duplicate_request_id(self) -> None:
        manager = MingTalkerStateManager()
        manager.create("req-1")

        with pytest.raises(ValueError, match="already exists"):
            manager.create("req-1")

    def test_missing_get_has_request_id_in_error(self) -> None:
        manager = MingTalkerStateManager()

        with pytest.raises(KeyError, match="missing"):
            manager.get("missing")

    def test_stable_seed_is_deterministic_and_request_specific(self) -> None:
        assert _stable_request_seed("same") == _stable_request_seed("same")
        assert _stable_request_seed("same") != _stable_request_seed("other")

        first = MingTalkerStateManager().create("same")
        second = MingTalkerStateManager().create("same")

        assert first.seed == second.seed
        assert first.generator.initial_seed() == second.generator.initial_seed()


class TestMingTalkerPromptSlotSizing:
    def test_prompt_token_ids_match_build_tts_input(self) -> None:
        tokenizer = _FakeTokenizer()
        embed_tokens = torch.nn.Embedding(1400, 3)
        spk_emb = [torch.ones(3)]
        prompt_wav_emb = torch.ones(1, 2, 3)

        expected_ids = build_tts_prompt_token_ids(
            tokenizer=tokenizer,
            text="hello",
            prompt="prompt",
            spk_emb_count=1,
            instruction="speak softly",
            prompt_text="reference",
            prompt_wav_len=2,
        )
        _embeds, input_ids = build_tts_input(
            tokenizer=tokenizer,
            embed_tokens=embed_tokens,
            device=torch.device("cpu"),
            dtype=torch.float32,
            text="hello",
            prompt="prompt",
            spk_emb=spk_emb,
            instruction="speak softly",
            prompt_text="reference",
            prompt_wav_emb=prompt_wav_emb,
        )

        assert input_ids[0].tolist() == expected_ids

    def test_native_voice_meta_stamps_preset_prompt_wav_slots(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("VLLM_OMNI_MING_TALKER_NATIVE_PAGED", raising=False)
        from vllm_omni.model_executor.models.ming_flash_omni.talker_module import write_ming_voice_meta
        from vllm_omni.model_executor.stage_input_processors.ming_flash_omni import (
            _stamp_native_talker_voice_meta,
            build_ming_talker_prompt_token_ids_for_info,
        )

        model_id = "unit-test/ming-voice-meta"
        write_ming_voice_meta(model_id, {"DB30": {"prompt_text": "reference", "prompt_wav_len": 4, "spk_emb_count": 1}})
        stage_client = SimpleNamespace(
            model_config=SimpleNamespace(ming_talker_native_paged=True, model=model_id),
        )
        request_info = {"ming_task": "omni", "voice_name": "DB30", "spk_emb": None, "prompt_text": None}
        _stamp_native_talker_voice_meta(request_info, stage_client=stage_client)

        # The preset's prompt_wav length (AudioVAE-derived, unknown to the input
        # processor without the sidecar) is now recorded on the request.
        assert request_info["native_talker_prompt_wav_len"] == 4
        assert request_info["native_talker_spk_emb_count"] == 1
        assert request_info["native_talker_prompt_text"] == "reference"

        tokenizer = _FakeTokenizer()
        with_preset = build_ming_talker_prompt_token_ids_for_info(
            text="hello", additional_info=request_info, tokenizer=tokenizer
        )
        without_preset = build_ming_talker_prompt_token_ids_for_info(
            text="hello",
            additional_info={"ming_task": "omni", "voice_name": "DB30", "spk_emb": None},
            tokenizer=tokenizer,
        )
        # Preset adds prompt_text tokens + one <audioPatch> per prompt_wav frame.
        assert len(with_preset) > len(without_preset)

    def test_missing_voice_meta_leaves_request_unstamped(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("VLLM_OMNI_MING_TALKER_NATIVE_PAGED", raising=False)
        from vllm_omni.model_executor.stage_input_processors.ming_flash_omni import (
            _stamp_native_talker_voice_meta,
        )

        stage_client = SimpleNamespace(
            model_config=SimpleNamespace(ming_talker_native_paged=True, model="unit-test/no-such-model"),
        )
        request_info = {"ming_task": "omni", "voice_name": "DB30", "spk_emb": None, "prompt_text": None}
        _stamp_native_talker_voice_meta(request_info, stage_client=stage_client)

        # No sidecar -> no reservation signal -> talker safely skips the preset.
        assert "native_talker_prompt_wav_len" not in request_info

    def test_token_only_native_prompt_uses_exact_slot_ids(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("VLLM_OMNI_MING_TALKER_NATIVE_PAGED", raising=False)
        from vllm_omni.model_executor.stage_input_processors.ming_flash_omni import (
            build_ming_talker_prompt_token_ids_for_info,
            thinker2talker_token_only,
        )

        class _Out:
            text = "hello world"

        class _Wrap:
            outputs = [_Out()]

        class _Prompt:
            additional_information = {"spk_emb": [0.1, 0.2, 0.3], "voice_name": None}

        tokenizer = _FakeTokenizer()
        stage_client = SimpleNamespace(
            _ming_talker_tokenizer=tokenizer,
            model_config=SimpleNamespace(ming_talker_native_paged=True),
        )
        out = thinker2talker_token_only([_Wrap()], prompt=_Prompt(), stage_client=stage_client)
        info = out[0]["additional_information"]
        expected_ids = build_ming_talker_prompt_token_ids_for_info(
            text="hello world",
            additional_info=info,
            tokenizer=tokenizer,
        )

        assert out[0]["prompt_token_ids"] == expected_ids
        assert len(out[0]["prompt_token_ids"]) > 1

    def test_native_flag_resolves_from_serving_tts_stage_vllm_config(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("VLLM_OMNI_MING_TALKER_NATIVE_PAGED", raising=False)
        from vllm_omni.model_executor.stage_input_processors.ming_flash_omni import (
            ming_talker_native_paged_enabled,
        )

        model_config = SimpleNamespace(ming_talker_native_paged=True)
        serving = SimpleNamespace(
            _tts_stage=SimpleNamespace(
                stage_vllm_config=SimpleNamespace(model_config=model_config),
            )
        )

        assert ming_talker_native_paged_enabled(serving) is True

    def test_serving_tts_stage_config_takes_precedence_over_outer_config(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.delenv("VLLM_OMNI_MING_TALKER_NATIVE_PAGED", raising=False)
        from vllm_omni.model_executor.stage_input_processors.ming_flash_omni import (
            get_ming_talker_tokenizer,
            ming_talker_native_paged_enabled,
        )

        loaded_paths = []

        def _from_pretrained(path, **kwargs):
            loaded_paths.append((path, kwargs))
            return SimpleNamespace(path=path)

        fake_transformers = types.ModuleType("transformers")
        fake_transformers.AutoTokenizer = SimpleNamespace(from_pretrained=_from_pretrained)
        monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
        outer_config = SimpleNamespace(
            ming_talker_native_paged=False,
            tokenizer="/wrong/root-tokenizer",
        )
        talker_config = SimpleNamespace(
            ming_talker_native_paged=True,
            tokenizer="/model/talker/llm",
        )
        serving = SimpleNamespace(
            model_config=outer_config,
            _tts_stage=SimpleNamespace(
                stage_vllm_config=SimpleNamespace(model_config=talker_config),
            ),
        )

        tokenizer = get_ming_talker_tokenizer(serving)

        assert ming_talker_native_paged_enabled(serving) is True
        assert loaded_paths == [("/model/talker/llm", {"trust_remote_code": True})]
        assert tokenizer.path == "/model/talker/llm"
        assert serving._ming_talker_tokenizer is tokenizer

    def test_openai_speech_ming_prompt_carries_request_seed(self) -> None:
        from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest
        from vllm_omni.entrypoints.openai.serving_speech import OmniOpenAIServingSpeech

        serving = SimpleNamespace(
            model_config=SimpleNamespace(ming_talker_native_paged=False),
            _parse_ming_instruction_fields=lambda request: {},
        )
        request = OpenAICreateSpeechRequest(input="hello ming", seed=2026)

        prompt = OmniOpenAIServingSpeech._build_ming_flash_omni_prompt(serving, request)

        assert prompt["prompt_token_ids"] == [0]
        assert prompt["additional_information"]["seed"] == 2026


class _FakeAudioGenerator:
    def __init__(self) -> None:
        self.calls = []
        self.noise_calls = []
        self.patch_size = 2
        self._config = SimpleNamespace(steps=3)

    def cfm_sample_step(self, last_hidden, his_lat, *, cfg, sigma, temperature, randn_tensor=None, sde_rnd=None):
        self.calls.append(
            {
                "last_hidden_shape": tuple(last_hidden.shape),
                "his_lat_shape": tuple(his_lat.shape),
                "cfg": cfg,
                "sigma": sigma,
                "temperature": temperature,
            }
        )
        if randn_tensor is not None or sde_rnd is not None:
            self.noise_calls.append((randn_tensor.clone(), sde_rnd.clone()))
        gen_lat = his_lat[:, -2:, :] + 1.0
        next_inputs_embeds = last_hidden + 2.0
        stop_out = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=last_hidden.dtype, device=last_hidden.device)
        return gen_lat, next_inputs_embeds, stop_out

    @staticmethod
    def _update_his_lat(his_lat, gen_lat):
        return torch.cat([his_lat[:, gen_lat.shape[1] :], gen_lat], dim=1)


class _FakeCache:
    def __init__(self, seq_len: int) -> None:
        self.seq_len = seq_len

    def get_seq_length(self) -> int:
        return self.seq_len


class _RecordingHFModel:
    def __init__(self) -> None:
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(last_hidden_state=kwargs["inputs_embeds"] + 1.0)


class TestMingAudioGeneratorLegacyCache:
    def test_llm_step_passes_static_cache_position_on_prefill(self) -> None:
        audio_generator = MingAudioGenerator.__new__(MingAudioGenerator)
        model = _RecordingHFModel()
        audio_generator._model = model
        inputs = torch.zeros(1, 3, 4)

        out = audio_generator.llm_step(
            inputs,
            step=0,
            past_key_values=_FakeCache(seq_len=0),
            use_static_cache=True,
        )

        assert out.shape == (1, 1, 4)
        call = model.calls[0]
        assert call["past_key_values"].get_seq_length() == 0
        assert call["use_cache"] is True
        assert torch.equal(call["cache_position"], torch.arange(3))


class TestMingTalkerAudioBatch:
    def test_stop_decision_mask_accepts_probabilities_and_logits(self) -> None:
        probs = torch.tensor([[0.6, 0.4], [0.25, 0.75]])
        logits = torch.tensor([[3.0, 1.0], [1.0, 3.0]])

        assert torch.equal(stop_decision_mask(probs), torch.tensor([False, True]))
        assert torch.equal(stop_decision_mask(logits), torch.tensor([False, True]))

    def test_batched_audio_step_updates_each_state_without_host_stop_bool(self) -> None:
        states = [
            MingTalkerRequestState(
                req_id="req-a",
                his_lat=torch.zeros(1, 4, 3),
                cfg=2.0,
                sigma=0.25,
                temperature=0.0,
            ),
            MingTalkerRequestState(
                req_id="req-b",
                his_lat=torch.ones(1, 4, 3),
                cfg=2.0,
                sigma=0.25,
                temperature=0.0,
            ),
        ]
        generator = _FakeAudioGenerator()
        last_hidden = torch.zeros(2, 3)

        result = batched_audio_step(states=states, last_hidden=last_hidden, audio_generator=generator)

        assert generator.calls == [
            {
                "last_hidden_shape": (2, 1, 3),
                "his_lat_shape": (2, 4, 3),
                "cfg": 2.0,
                "sigma": 0.25,
                "temperature": 0.0,
            }
        ]
        assert result.gen_lat.shape == (2, 2, 3)
        assert result.next_inputs_embeds.shape == (2, 1, 3)
        assert torch.equal(result.stop_mask, torch.tensor([False, True]))
        assert states[0].step == 1
        assert states[1].step == 1
        assert states[0].all_latents[0].shape == (1, 2, 3)
        assert states[1].all_latents[0].shape == (1, 2, 3)
        assert states[0].next_inputs_embed.shape == (1, 1, 3)
        assert states[1].next_inputs_embed.shape == (1, 1, 3)
        assert torch.equal(states[0].his_lat[:, -2:, :], torch.ones(1, 2, 3))
        assert torch.equal(states[1].his_lat[:, -2:, :], torch.full((1, 2, 3), 2.0))

    def test_batched_audio_step_samples_noise_from_request_local_generators(self) -> None:
        gen_a = torch.Generator()
        gen_a.manual_seed(11)
        gen_b = torch.Generator()
        gen_b.manual_seed(22)
        expected_gen_a = torch.Generator()
        expected_gen_a.manual_seed(11)
        expected_gen_b = torch.Generator()
        expected_gen_b.manual_seed(22)
        states = [
            MingTalkerRequestState(
                req_id="req-a",
                his_lat=torch.zeros(1, 4, 3),
                cfg=2.0,
                sigma=0.25,
                temperature=0.0,
                generator=gen_a,
            ),
            MingTalkerRequestState(
                req_id="req-b",
                his_lat=torch.ones(1, 4, 3),
                cfg=2.0,
                sigma=0.25,
                temperature=0.0,
                generator=gen_b,
            ),
        ]
        generator = _FakeAudioGenerator()

        batched_audio_step(states=states, last_hidden=torch.zeros(2, 3), audio_generator=generator)

        randn_tensor, sde_rnd = generator.noise_calls[0]
        expected_randn_a = torch.randn((1, 2, 3), generator=expected_gen_a)
        expected_randn_b = torch.randn((1, 2, 3), generator=expected_gen_b)
        expected_sde_a = torch.randn((3, 1, 2, 3), generator=expected_gen_a)
        expected_sde_b = torch.randn((3, 1, 2, 3), generator=expected_gen_b)
        assert torch.equal(randn_tensor, torch.cat([expected_randn_a, expected_randn_b], dim=0))
        assert torch.equal(sde_rnd, torch.cat([expected_sde_a, expected_sde_b], dim=1))

    def test_batched_audio_step_rejects_incompatible_sampling_params(self) -> None:
        states = [
            MingTalkerRequestState(req_id="req-a", his_lat=torch.zeros(1, 4, 3), cfg=2.0),
            MingTalkerRequestState(req_id="req-b", his_lat=torch.zeros(1, 4, 3), cfg=1.0),
        ]

        with pytest.raises(ValueError, match="incompatible"):
            validate_compatible_audio_states(states)

    def test_batched_audio_step_rejects_short_audio_outputs_before_state_update(self) -> None:
        class _ShortAudioGenerator(_FakeAudioGenerator):
            def cfm_sample_step(self, last_hidden, his_lat, *, cfg, sigma, temperature, **kwargs):
                return (
                    torch.zeros(1, 2, 3, dtype=last_hidden.dtype),
                    torch.zeros(1, 1, 3, dtype=last_hidden.dtype),
                    torch.tensor([[1.0, 0.0]], dtype=last_hidden.dtype),
                )

        states = [
            MingTalkerRequestState(req_id="req-a", his_lat=torch.zeros(1, 4, 3), cfg=2.0),
            MingTalkerRequestState(req_id="req-b", his_lat=torch.ones(1, 4, 3), cfg=2.0),
        ]

        with pytest.raises(
            RuntimeError,
            match=r"output=gen_lat, rows=1, batch_size=2, request_ids=\['req-a', 'req-b'\]",
        ):
            batched_audio_step(states=states, last_hidden=torch.zeros(2, 3), audio_generator=_ShortAudioGenerator())

        assert states[0].step == 0
        assert states[1].step == 0
        assert states[0].all_latents == []
        assert states[1].all_latents == []
        assert torch.equal(states[0].his_lat, torch.zeros(1, 4, 3))
        assert torch.equal(states[1].his_lat, torch.ones(1, 4, 3))

    def test_batched_audio_step_rejects_1d_stop_output_before_state_update(self) -> None:
        class _OneDimStopAudioGenerator(_FakeAudioGenerator):
            def cfm_sample_step(self, last_hidden, his_lat, *, cfg, sigma, temperature, **kwargs):
                return (
                    torch.zeros(1, 2, 3, dtype=last_hidden.dtype),
                    torch.zeros(1, 1, 3, dtype=last_hidden.dtype),
                    torch.tensor([1.0, 0.0], dtype=last_hidden.dtype),
                )

        state = MingTalkerRequestState(req_id="req-stop-shape", his_lat=torch.zeros(1, 4, 3), cfg=2.0)

        with pytest.raises(
            RuntimeError,
            match=r"stop output shape mismatch: shape=\(2,\), expected=\(1, >=2\).*req-stop-shape",
        ):
            batched_audio_step(
                states=[state],
                last_hidden=torch.zeros(1, 3),
                audio_generator=_OneDimStopAudioGenerator(),
            )

        assert state.step == 0
        assert state.all_latents == []
        assert torch.equal(state.his_lat, torch.zeros(1, 4, 3))

    def test_batched_audio_step_rejects_bad_generated_latent_shape_before_state_update(self) -> None:
        class _BadLatentAudioGenerator(_FakeAudioGenerator):
            def cfm_sample_step(self, last_hidden, his_lat, *, cfg, sigma, temperature, **kwargs):
                return (
                    torch.zeros(1, 3, dtype=last_hidden.dtype),
                    torch.zeros(1, 1, 3, dtype=last_hidden.dtype),
                    torch.tensor([[1.0, 0.0]], dtype=last_hidden.dtype),
                )

        state = MingTalkerRequestState(req_id="req-lat-shape", his_lat=torch.zeros(1, 4, 3), cfg=2.0)

        with pytest.raises(
            RuntimeError,
            match=r"generated latent shape mismatch: shape=\(1, 3\), expected=\(1, 2, 3\).*req-lat-shape",
        ):
            batched_audio_step(
                states=[state],
                last_hidden=torch.zeros(1, 3),
                audio_generator=_BadLatentAudioGenerator(),
            )

        assert state.step == 0
        assert state.all_latents == []
        assert torch.equal(state.his_lat, torch.zeros(1, 4, 3))

    def test_batched_audio_step_rejects_bad_feedback_embedding_shape_before_state_update(self) -> None:
        class _BadFeedbackAudioGenerator(_FakeAudioGenerator):
            def cfm_sample_step(self, last_hidden, his_lat, *, cfg, sigma, temperature, **kwargs):
                return (
                    torch.zeros(1, 2, 3, dtype=last_hidden.dtype),
                    torch.zeros(1, 2, 3, dtype=last_hidden.dtype),
                    torch.tensor([[1.0, 0.0]], dtype=last_hidden.dtype),
                )

        state = MingTalkerRequestState(req_id="req-feedback-shape", his_lat=torch.zeros(1, 4, 3), cfg=2.0)

        with pytest.raises(
            RuntimeError,
            match=r"feedback embedding shape mismatch: shape=\(1, 2, 3\), expected=\(1, 1, hidden\).*req-feedback-shape",
        ):
            batched_audio_step(
                states=[state],
                last_hidden=torch.zeros(1, 3),
                audio_generator=_BadFeedbackAudioGenerator(),
            )

        assert state.step == 0
        assert state.all_latents == []
        assert torch.equal(state.his_lat, torch.zeros(1, 4, 3))

    def test_batched_audio_step_rejects_short_updated_history_before_state_update(self) -> None:
        class _ShortHistoryAudioGenerator(_FakeAudioGenerator):
            @staticmethod
            def _update_his_lat(his_lat, gen_lat):
                return his_lat[:1]

        states = [
            MingTalkerRequestState(req_id="req-a", his_lat=torch.zeros(1, 4, 3), cfg=2.0),
            MingTalkerRequestState(req_id="req-b", his_lat=torch.ones(1, 4, 3), cfg=2.0),
        ]

        with pytest.raises(
            RuntimeError,
            match=r"latent history row mismatch: rows=1, batch_size=2, request_ids=\['req-a', 'req-b'\]",
        ):
            batched_audio_step(
                states=states,
                last_hidden=torch.zeros(2, 3),
                audio_generator=_ShortHistoryAudioGenerator(),
            )

        assert states[0].step == 0
        assert states[1].step == 0
        assert states[0].all_latents == []
        assert states[1].all_latents == []
        assert torch.equal(states[0].his_lat, torch.zeros(1, 4, 3))
        assert torch.equal(states[1].his_lat, torch.ones(1, 4, 3))


class _FakeStepBackbone(torch.nn.Module):
    def __init__(self, hidden_size: int = 3, vocab_size: int = 8) -> None:
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(vocab_size, hidden_size)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        if inputs_embeds is None:
            inputs_embeds = self.embed_input_ids(input_ids.reshape(-1).to(torch.long))
        return inputs_embeds + positions.reshape(-1, 1).to(inputs_embeds.dtype)


class _FakeNativeAudioGenerator:
    def __init__(self, stop_rows: list[torch.Tensor] | None = None) -> None:
        self.stop_rows = list(stop_rows or [])
        self.calls = []
        self.duration_cap_calls = []
        self.patch_size = 2
        self._config = SimpleNamespace(steps=3)

    @staticmethod
    def _init_his_lat(prompt_wav_lat, device, dtype):
        return torch.zeros(1, 4, 3, device=device, dtype=dtype)

    def cfm_sample_step(self, last_hidden, his_lat, *, cfg, sigma, temperature, randn_tensor=None, sde_rnd=None):
        self.calls.append(
            {
                "last_hidden_shape": tuple(last_hidden.shape),
                "his_lat_shape": tuple(his_lat.shape),
                "cfg": cfg,
                "sigma": sigma,
                "temperature": temperature,
            }
        )
        batch = int(last_hidden.shape[0])
        gen_lat = his_lat[:, -2:, :] + 1.0
        next_inputs_embeds = last_hidden + 10.0
        if self.stop_rows:
            stop_out = self.stop_rows.pop(0).to(device=last_hidden.device, dtype=last_hidden.dtype)
        else:
            stop_out = torch.tensor([[1.0, 0.0]], device=last_hidden.device, dtype=last_hidden.dtype)
        if stop_out.shape[0] == 1 and batch > 1:
            stop_out = stop_out.expand(batch, -1).contiguous()
        return gen_lat, next_inputs_embeds, stop_out

    @staticmethod
    def _update_his_lat(his_lat, gen_lat):
        return torch.cat([his_lat[:, gen_lat.shape[1] :], gen_lat], dim=1)

    @staticmethod
    def decode_to_waveform(latents, stream_decode=True):
        return torch.cat(latents, dim=1).reshape(-1)

    @staticmethod
    def trim_trailing_silence(waveform):
        return waveform

    def duration_capped_steps(self, text_len: int, requested_max_steps: int) -> int:
        self.duration_cap_calls.append((text_len, requested_max_steps))
        return min(requested_max_steps, text_len + 2)


class _FailingDecodeAudioGenerator(_FakeNativeAudioGenerator):
    @staticmethod
    def decode_to_waveform(latents, stream_decode=True):
        raise RuntimeError("audio decode failed")


def _make_native_talker_shell(stop_rows: list[torch.Tensor] | None = None):
    pytest.importorskip("vllm")
    from vllm_omni.model_executor.models.ming_flash_omni.ming_flash_omni_talker import (
        MingFlashOmniTalkerForConditionalGeneration,
    )

    talker = MingFlashOmniTalkerForConditionalGeneration.__new__(MingFlashOmniTalkerForConditionalGeneration)
    torch.nn.Module.__init__(talker)
    talker.model = _FakeStepBackbone()
    talker.llm_config = SimpleNamespace(vocab_size=8)
    talker.hidden_size = 3
    talker.latent_dim = 3
    talker.patch_size = 2
    talker.his_patch_size = 4
    talker.cfg_strength = 2.0
    talker.audio_generator = _FakeNativeAudioGenerator(stop_rows)
    talker.audio_vae = SimpleNamespace(config=SimpleNamespace(sample_rate=24000))
    talker._vae_weight_source = None
    talker.voice_presets = SimpleNamespace(load_presets_from_manifest=lambda **_: None)
    talker.state_manager = MingTalkerStateManager()
    talker._pending_requests = []
    talker._pending_state_creations = set()
    talker._pending_prefill_done_updates = {}
    talker._results_queue = []
    talker._audio_queue = []
    talker._deferred_cleanup_ids = set()
    talker._native_paged_talker = True
    return talker


class TestMingTalkerNativeARAdapter:
    def test_resolve_voice_injects_preset_only_when_slots_reserved(self) -> None:
        talker = _make_native_talker_shell()
        talker._native_paged_talker = True
        talker.voice_presets = {
            "DB30": {
                "prompt_text": "感谢你的认可。",
                "prompt_wav_lat": None,
                "prompt_wav_emb": None,
                "spk_emb": [torch.ones(3)],
            }
        }

        # No native_talker_prompt_wav_len signal -> input processor did not size
        # the slots for the preset, so the talker must skip it to stay aligned.
        skipped = talker._resolve_voice({"voice_name": "DB30"})
        assert skipped.prompt_text is None
        assert skipped.spk_emb is None

        # Signal present -> input processor reserved matching slots -> inject.
        injected = talker._resolve_voice({"voice_name": "DB30", "native_talker_prompt_wav_len": 4})
        assert injected.prompt_text == "感谢你的认可。"
        assert injected.already_projected is True

    def test_prefill_step_emits_stop_logits_and_final_audio(self) -> None:
        talker = _make_native_talker_shell([torch.tensor([[0.0, 1.0]])])
        input_ids = torch.tensor([4, 4])
        prefill_embeds = torch.ones(2, 3)

        ids_out, embeds, _ = talker.preprocess(
            input_ids,
            None,
            request_id="req-stop",
            _omni_is_prefill=True,
            _omni_num_computed_tokens=0,
            _omni_prompt_len=2,
            prefill_embeds=prefill_embeds,
            max_steps=1,
            min_steps=0,
        )
        hidden = talker.forward_step(ids_out, torch.tensor([0, 1]), inputs_embeds=embeds)
        logits = talker.compute_logits(hidden[-1:])
        output = talker.make_omni_output(hidden)

        assert torch.equal(ids_out, torch.zeros_like(input_ids))
        assert torch.equal(embeds, prefill_embeds)
        # Delay-stop: the detection step emits CONTINUE so the finalized audio
        # (assembled before compute_logits within a runner step) ships with the
        # following stop-token step instead of being dropped.
        assert logits[0, 0] > logits[0, 1]
        assert "req-stop" in talker.state_manager
        assert talker.state_manager.get("req-stop").finished is True
        assert "audio" in output.multimodal_outputs
        assert "model_outputs" in output.multimodal_outputs
        assert output.multimodal_outputs["meta"]["req_id"] == ["req-stop"]
        assert len(output.multimodal_outputs["audio"]) == 1
        assert len(output.multimodal_outputs["model_outputs"]) == 1
        assert int(output.multimodal_outputs["sr"][0].item()) == 24000

        # The stop token is emitted on the following decode step via the
        # finished-state branch.
        ids_decode, embeds_decode, _ = talker.preprocess(
            torch.tensor([5]),
            None,
            request_id="req-stop",
            _omni_is_prefill=False,
        )
        hidden_decode = talker.forward_step(ids_decode, torch.tensor([2]), inputs_embeds=embeds_decode)
        stop_logits = talker.compute_logits(hidden_decode[-1:])
        assert stop_logits[0, 1] > stop_logits[0, 0]

        talker.on_requests_finished(["req-stop"])
        assert "req-stop" not in talker.state_manager

    def test_prefill_uses_explicit_seed_for_request_local_rng(self) -> None:
        talker = _make_native_talker_shell()

        talker.preprocess(
            torch.tensor([4]),
            None,
            request_id="req-seeded",
            _omni_is_prefill=True,
            _omni_num_computed_tokens=0,
            _omni_prompt_len=1,
            prefill_embeds=torch.ones(1, 3),
            max_steps=4,
            min_steps=0,
            seed=1234,
        )

        state = talker.state_manager.get("req-seeded")
        assert state.seed == 1234
        assert state.generator is not None
        assert state.generator.initial_seed() == 1234

    def test_prefill_applies_duration_cap_to_native_request_state(self) -> None:
        talker = _make_native_talker_shell()

        talker.preprocess(
            torch.tensor([4, 4]),
            None,
            request_id="req-duration",
            _omni_is_prefill=True,
            _omni_num_computed_tokens=0,
            _omni_prompt_len=2,
            prefill_embeds=torch.ones(2, 3),
            text="hello world",
            max_steps=200,
            min_steps=0,
        )

        state = talker.state_manager.get("req-duration")
        assert talker.audio_generator.duration_cap_calls == [(11, 200)]
        assert state.max_steps == 13

    def test_max_step_forces_stop_logits_when_stop_head_continues(self) -> None:
        talker = _make_native_talker_shell([torch.tensor([[1.0, 0.0]])])

        ids_out, embeds, _ = talker.preprocess(
            torch.tensor([4]),
            None,
            request_id="req-force-stop",
            _omni_is_prefill=True,
            _omni_num_computed_tokens=0,
            _omni_prompt_len=1,
            prefill_embeds=torch.ones(1, 3),
            max_steps=1,
            min_steps=0,
        )
        hidden = talker.forward_step(ids_out, torch.tensor([0]), inputs_embeds=embeds)
        logits = talker.compute_logits(hidden[-1:])
        output = talker.make_omni_output(hidden)

        # Delay-stop: CONTINUE on the detection step; the stop token follows on
        # the next step from the finished-state branch.
        assert logits[0, 0] > logits[0, 1]
        assert "req-force-stop" in talker.state_manager
        assert talker.state_manager.get("req-force-stop").finished is True
        assert output.multimodal_outputs["meta"]["req_id"] == ["req-force-stop"]
        assert "audio" in output.multimodal_outputs
        talker.on_requests_finished(["req-force-stop"])
        assert "req-force-stop" not in talker.state_manager

    def test_decode_uses_aggregator_feedback_embedding(self) -> None:
        talker = _make_native_talker_shell(
            [
                torch.tensor([[1.0, 0.0]]),
                torch.tensor([[1.0, 0.0]]),
            ]
        )

        ids_out, embeds, _ = talker.preprocess(
            torch.tensor([4]),
            None,
            request_id="req-decode",
            _omni_is_prefill=True,
            _omni_num_computed_tokens=0,
            _omni_prompt_len=1,
            prefill_embeds=torch.ones(1, 3),
            max_steps=3,
            min_steps=0,
        )
        hidden = talker.forward_step(ids_out, torch.tensor([0]), inputs_embeds=embeds)
        _ = talker.compute_logits(hidden[-1:])
        state = talker.state_manager.get("req-decode")
        feedback = state.next_inputs_embed.clone()

        ids_decode, embeds_decode, _ = talker.preprocess(
            torch.tensor([5]),
            None,
            request_id="req-decode",
            _omni_is_prefill=False,
        )
        hidden_decode = talker.forward_step(ids_decode, torch.tensor([1]), inputs_embeds=embeds_decode)
        _ = talker.compute_logits(hidden_decode[-1:])

        assert torch.equal(embeds_decode, feedback.reshape(1, -1))
        assert hidden_decode.shape == (1, 3)
        assert talker.state_manager.get("req-decode").step == 2
        assert len(talker.audio_generator.calls) == 2

    def test_decode_without_prefill_state_raises_instead_of_bootstrapping(self) -> None:
        talker = _make_native_talker_shell()

        with pytest.raises(RuntimeError, match="missing request state.*req-missing"):
            talker.preprocess(
                torch.tensor([5]),
                None,
                request_id="req-missing",
                _omni_is_prefill=False,
            )

        assert "req-missing" not in talker.state_manager
        assert talker._pending_requests == []

    def test_preprocess_error_rolls_back_pending_batch_state(self) -> None:
        talker = _make_native_talker_shell()

        talker.preprocess(
            torch.tensor([4]),
            None,
            request_id="req-pending",
            _omni_is_prefill=True,
            _omni_num_computed_tokens=0,
            _omni_prompt_len=1,
            prefill_embeds=torch.ones(1, 3),
            max_steps=4,
            min_steps=0,
        )

        assert talker._pending_requests == [("req-pending", True, 1)]
        assert "req-pending" in talker.state_manager

        with pytest.raises(RuntimeError, match="missing request state.*req-missing"):
            talker.preprocess(
                torch.tensor([5]),
                None,
                request_id="req-missing",
                _omni_is_prefill=False,
            )

        assert talker._pending_requests == []
        assert talker._pending_state_creations == set()
        assert "req-pending" not in talker.state_manager
        assert "req-missing" not in talker.state_manager

    def test_preprocess_error_restores_pending_prefill_done_update(self) -> None:
        talker = _make_native_talker_shell()
        state = talker.state_manager.create(
            "req-existing",
            his_lat=torch.zeros(1, 4, 3),
            min_steps=0,
            max_steps=4,
            prefill_done=False,
        )
        full_embeds = torch.arange(6, dtype=torch.float32).reshape(2, 3)

        talker.preprocess(
            torch.tensor([0]),
            None,
            request_id="req-existing",
            _omni_is_prefill=True,
            _omni_num_computed_tokens=1,
            _omni_prompt_len=2,
            prefill_embeds=full_embeds,
            max_steps=4,
            min_steps=0,
        )

        assert state.prefill_done is True
        assert talker._pending_requests == [("req-existing", True, 1)]

        with pytest.raises(RuntimeError, match="missing request state.*req-missing"):
            talker.preprocess(
                torch.tensor([5]),
                None,
                request_id="req-missing",
                _omni_is_prefill=False,
            )

        assert "req-existing" in talker.state_manager
        assert talker.state_manager.get("req-existing").prefill_done is False
        assert talker._pending_requests == []
        assert talker._pending_prefill_done_updates == {}

    def test_forward_step_model_error_rolls_back_pending_batch_state(self) -> None:
        class _FailingBackbone(_FakeStepBackbone):
            def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
                raise RuntimeError("paged qwen2 failed")

        talker = _make_native_talker_shell()
        talker.model = _FailingBackbone()
        ids_out, embeds, _ = talker.preprocess(
            torch.tensor([4]),
            None,
            request_id="req-model-fail",
            _omni_is_prefill=True,
            _omni_num_computed_tokens=0,
            _omni_prompt_len=1,
            prefill_embeds=torch.ones(1, 3),
            max_steps=4,
            min_steps=0,
        )

        with pytest.raises(RuntimeError, match="paged qwen2 failed"):
            talker.forward_step(ids_out, torch.tensor([0]), inputs_embeds=embeds)

        assert talker._pending_requests == []
        assert talker._pending_state_creations == set()
        assert "req-model-fail" not in talker.state_manager

    def test_forward_step_rejects_bad_hidden_state_rank_before_audio_step(self) -> None:
        class _BadRankBackbone(_FakeStepBackbone):
            def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
                return torch.zeros(3)

        talker = _make_native_talker_shell()
        talker.model = _BadRankBackbone()
        talker.state_manager.create("req-rank", his_lat=torch.zeros(1, 4, 3), min_steps=0, max_steps=4)
        talker._pending_requests = [("req-rank", True, 1)]

        with pytest.raises(RuntimeError, match=r"hidden-state shape mismatch: shape=\(3,\)"):
            talker.forward_step(
                torch.tensor([4]),
                torch.tensor([0]),
                inputs_embeds=torch.zeros(1, 3),
            )

        assert talker.state_manager.get("req-rank").step == 0
        assert talker._pending_requests == []
        assert talker._results_queue == []
        assert talker._audio_queue == []

    def test_forward_step_rejects_bad_hidden_size_before_audio_step(self) -> None:
        class _BadHiddenSizeBackbone(_FakeStepBackbone):
            def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
                return torch.zeros(1, 2)

        talker = _make_native_talker_shell()
        talker.model = _BadHiddenSizeBackbone()
        talker.state_manager.create("req-hidden", his_lat=torch.zeros(1, 4, 3), min_steps=0, max_steps=4)
        talker._pending_requests = [("req-hidden", True, 1)]

        with pytest.raises(RuntimeError, match="hidden-state size mismatch: got 2, expected 3"):
            talker.forward_step(
                torch.tensor([4]),
                torch.tensor([0]),
                inputs_embeds=torch.zeros(1, 3),
            )

        assert talker.state_manager.get("req-hidden").step == 0
        assert talker._pending_requests == []
        assert talker._results_queue == []
        assert talker._audio_queue == []

    def test_forward_step_handles_mixed_finished_batch(self) -> None:
        talker = _make_native_talker_shell([torch.tensor([[1.0, 0.0], [0.0, 1.0]])])
        talker.state_manager.create("req-a", his_lat=torch.zeros(1, 4, 3), min_steps=0, max_steps=4)
        talker.state_manager.create("req-b", his_lat=torch.ones(1, 4, 3), min_steps=0, max_steps=4)
        talker.state_manager.get("req-b").step = 1
        talker._pending_requests = [("req-a", True, 1), ("req-b", True, 1)]

        hidden = talker.forward_step(
            torch.tensor([4, 4]),
            torch.tensor([0, 0]),
            inputs_embeds=torch.zeros(2, 3),
        )
        logits = talker.compute_logits(hidden)
        output = talker.make_omni_output(hidden)

        assert logits[0, 0] > logits[0, 1]
        # Delay-stop: the newly finished row also emits CONTINUE on the
        # detection step; STOP follows on the next scheduled step.
        assert logits[1, 0] > logits[1, 1]
        assert "req-a" in talker.state_manager
        assert talker.state_manager.get("req-a").step == 1
        assert "req-b" in talker.state_manager
        assert talker.state_manager.get("req-b").finished is True
        assert output.multimodal_outputs["meta"]["req_id"] == ["req-b"]
        assert "audio" in output.multimodal_outputs
        assert len(output.multimodal_outputs["audio"]) == 1
        assert len(output.multimodal_outputs["model_outputs"]) == 1
        talker.on_requests_finished(["req-b"])
        assert "req-b" not in talker.state_manager

    def test_forward_step_does_not_mark_finished_before_audio_finalize_succeeds(self) -> None:
        talker = _make_native_talker_shell([torch.tensor([[0.0, 1.0]])])
        talker.audio_generator = _FailingDecodeAudioGenerator()
        state = talker.state_manager.create("req-finalize", his_lat=torch.zeros(1, 4, 3), min_steps=0, max_steps=1)
        talker._pending_requests = [("req-finalize", True, 1)]

        hidden = talker.forward_step(
            torch.tensor([4]),
            torch.tensor([0]),
            inputs_embeds=torch.zeros(1, 3),
        )
        with pytest.raises(RuntimeError, match="audio decode failed"):
            talker.compute_logits(hidden)

        assert "req-finalize" in talker.state_manager
        assert state.step == 1
        assert state.finished is False
        assert talker._pending_requests == []
        assert talker._results_queue == []
        assert talker._audio_queue == []

    def test_forward_step_finalizes_finished_rows_atomically(self) -> None:
        talker = _make_native_talker_shell([torch.tensor([[0.0, 1.0], [0.0, 1.0]])])
        state_a = talker.state_manager.create("req-finalize-a", his_lat=torch.zeros(1, 4, 3), max_steps=1)
        state_b = talker.state_manager.create("req-finalize-b", his_lat=torch.ones(1, 4, 3), max_steps=1)
        talker._pending_requests = [("req-finalize-a", True, 1), ("req-finalize-b", True, 1)]
        decode_calls = []

        def _decode_to_output(latents, *, stream_decode):
            decode_calls.append(len(latents))
            if len(decode_calls) == 2:
                raise RuntimeError("second audio decode failed")
            return SimpleNamespace(multimodal_outputs={"audio": torch.zeros(1)})

        talker._decode_to_output = _decode_to_output

        hidden = talker.forward_step(
            torch.tensor([4, 4]),
            torch.tensor([0, 0]),
            inputs_embeds=torch.zeros(2, 3),
        )
        with pytest.raises(RuntimeError, match="second audio decode failed"):
            talker.compute_logits(hidden)

        assert decode_calls == [1, 1]
        assert "req-finalize-a" in talker.state_manager
        assert "req-finalize-b" in talker.state_manager
        assert state_a.finished is False
        assert state_b.finished is False
        assert talker._pending_requests == []
        assert talker._results_queue == []
        assert talker._audio_queue == []

    def test_forward_step_keeps_logits_aligned_for_non_audio_prefill_rows(self) -> None:
        talker = _make_native_talker_shell([torch.tensor([[0.0, 1.0]])])
        talker.state_manager.create("req-prefill", his_lat=torch.zeros(1, 4, 3), min_steps=0, max_steps=4)
        talker.state_manager.create("req-decode", his_lat=torch.ones(1, 4, 3), min_steps=0, max_steps=4)
        talker.state_manager.get("req-decode").step = 1
        talker._pending_requests = [("req-prefill", False, 1), ("req-decode", True, 1)]

        hidden = talker.forward_step(
            torch.tensor([4, 4]),
            torch.tensor([0, 0]),
            inputs_embeds=torch.zeros(2, 3),
        )
        logits = talker.compute_logits(hidden)

        assert logits[0, 0] > logits[0, 1]
        # Delay-stop: CONTINUE on the detection step for the finished decode
        # row; STOP follows on the next scheduled step.
        assert logits[1, 0] > logits[1, 1]
        assert talker.state_manager.get("req-prefill").step == 0
        assert "req-decode" in talker.state_manager
        assert talker.state_manager.get("req-decode").finished is True
        talker.on_requests_finished(["req-decode"])
        assert "req-decode" not in talker.state_manager

    def test_audio_step_rejects_pending_row_mismatch(self) -> None:
        talker = _make_native_talker_shell()
        talker.state_manager.create("req-short", his_lat=torch.zeros(1, 4, 3), min_steps=0, max_steps=4)
        talker._pending_requests = [("req-short", True, 1), ("req-extra", True, 1)]

        hidden = talker.forward_step(
            torch.tensor([4]),
            torch.tensor([0]),
            inputs_embeds=torch.zeros(1, 3),
        )
        with pytest.raises(RuntimeError, match=r"row mismatch: pending=2, hidden_rows=1"):
            talker.compute_logits(hidden)

        assert talker.state_manager.get("req-short").step == 0
        assert talker._pending_requests == []
        assert talker._results_queue == []
        assert talker._audio_queue == []

    def test_forward_step_rejects_duplicate_pending_request_ids_before_state_update(self) -> None:
        talker = _make_native_talker_shell()
        talker.state_manager.create("req-dup", his_lat=torch.zeros(1, 4, 3), min_steps=0, max_steps=4)
        talker._pending_requests = [("req-dup", True, 1), ("req-dup", True, 1)]

        hidden = talker.forward_step(
            torch.tensor([4, 4]),
            torch.tensor([0, 1]),
            inputs_embeds=torch.zeros(2, 3),
        )
        with pytest.raises(RuntimeError, match=r"duplicate scheduler rows: request_ids=\['req-dup'\]"):
            talker.compute_logits(hidden)

        assert talker.state_manager.get("req-dup").step == 0
        assert talker._pending_requests == []
        assert talker._results_queue == []
        assert talker._audio_queue == []

    def test_forward_step_clears_pending_rows_on_intermediate_tensor_return(self) -> None:
        pytest.importorskip("vllm")
        from vllm.sequence import IntermediateTensors

        class _IntermediateBackbone(_FakeStepBackbone):
            def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
                return IntermediateTensors({"hidden_states": torch.zeros(1, 3)})

        talker = _make_native_talker_shell()
        talker.model = _IntermediateBackbone()

        ids_out, embeds, _ = talker.preprocess(
            torch.tensor([4]),
            None,
            request_id="req-intermediate",
            _omni_is_prefill=True,
            _omni_num_computed_tokens=0,
            _omni_prompt_len=1,
            prefill_embeds=torch.ones(1, 3),
            max_steps=4,
            min_steps=0,
        )
        output = talker.forward_step(ids_out, torch.tensor([0]), inputs_embeds=embeds)

        assert isinstance(output, IntermediateTensors)
        assert talker._pending_requests == []
        assert talker._results_queue == []
        assert talker._audio_queue == []
        assert talker.state_manager.get("req-intermediate").step == 0

    def test_compute_logits_rejects_short_sampled_rows_before_dropping_queue(self) -> None:
        talker = _make_native_talker_shell()
        stop_logits = torch.tensor([[float("-inf"), 0.0]])
        talker._results_queue = [
            ("req-a", None),
            ("req-b", stop_logits),
        ]

        with pytest.raises(
            RuntimeError,
            match=r"queued_results=2, logits_rows=1, request_ids=\['req-a', 'req-b'\]",
        ):
            talker.compute_logits(torch.zeros(1, 3))

        assert [req_id for req_id, _ in talker._results_queue] == ["req-a", "req-b"]

    def test_compute_logits_rejects_malformed_stop_logits_before_dropping_queue(self) -> None:
        talker = _make_native_talker_shell()
        talker._results_queue = [("req-bad-stop", torch.zeros(1, 1))]

        with pytest.raises(
            RuntimeError,
            match=r"request_id='req-bad-stop', shape=\(1, 1\), expected=\(\*, >=2\)",
        ):
            talker.compute_logits(torch.zeros(1, 3))

        assert [req_id for req_id, _ in talker._results_queue] == ["req-bad-stop"]

    def test_stop_probabilities_emit_deterministic_scheduler_logits(self) -> None:
        talker = _make_native_talker_shell([torch.tensor([[0.51, 0.49], [0.49, 0.51]])])
        talker.state_manager.create("req-continue", his_lat=torch.zeros(1, 4, 3), min_steps=0, max_steps=5)
        talker.state_manager.create("req-stop", his_lat=torch.ones(1, 4, 3), min_steps=0, max_steps=5)
        talker.state_manager.get("req-continue").step = 1
        talker.state_manager.get("req-stop").step = 1
        talker._pending_requests = [("req-continue", True, 1), ("req-stop", True, 1)]

        hidden = talker.forward_step(
            torch.tensor([4, 4]),
            torch.tensor([0, 0]),
            inputs_embeds=torch.zeros(2, 3),
        )
        logits = talker.compute_logits(hidden)

        assert logits[0, 0] == 0
        assert torch.isneginf(logits[0, 1])
        # Delay-stop: the stop row also emits CONTINUE on the detection step;
        # the stop token is re-emitted from the finished-state branch on the
        # next step (see test_finished_request_reemits_stop_logits_until_
        # finished_hook).
        assert logits[1, 0] == 0
        assert torch.isneginf(logits[1, 1])
        assert "req-continue" in talker.state_manager
        assert "req-stop" in talker.state_manager
        assert talker.state_manager.get("req-stop").finished is True
        talker.on_requests_finished(["req-stop"])
        assert "req-stop" not in talker.state_manager

    def test_finished_request_reemits_stop_logits_until_finished_hook(self) -> None:
        talker = _make_native_talker_shell()
        state = talker.state_manager.create("req-stop", his_lat=torch.zeros(1, 4, 3), min_steps=0, max_steps=1)
        state.finished = True
        state.next_inputs_embed = torch.ones(1, 1, 3)

        ids_out, embeds, _ = talker.preprocess(
            torch.tensor([5]),
            None,
            request_id="req-stop",
            _omni_is_prefill=False,
            _omni_num_computed_tokens=10,
            _omni_prompt_len=10,
        )
        hidden = talker.forward_step(ids_out, torch.tensor([10]), inputs_embeds=embeds)
        logits = talker.compute_logits(hidden)

        assert torch.isneginf(logits[0, 0])
        assert logits[0, 1] == 0
        assert "req-stop" in talker.state_manager
        talker.on_requests_finished(["req-stop"])
        assert "req-stop" not in talker.state_manager

    def test_legacy_audio_output_emits_scheduler_stop_logits(self) -> None:
        talker = _make_native_talker_shell()
        talker._native_paged_talker = False

        output = talker._decode_to_output([torch.ones(1, 2, 3)], stream_decode=True)
        logits = talker.compute_logits(output)

        assert output.text_hidden_states.shape == (1, 3)
        assert "audio" in output.multimodal_outputs
        assert torch.isneginf(logits[0, 0])
        assert logits[0, 1] == 0

    def test_legacy_forward_audio_output_keeps_scheduler_token_rows(self) -> None:
        talker = _make_native_talker_shell()
        talker._native_paged_talker = False
        talker._generate_latents = lambda **_: [torch.ones(1, 2, 3)]

        output = talker.forward(
            torch.tensor([4, 5, 6, 7]),
            torch.tensor([0, 1, 2, 3]),
            runtime_additional_information=[{"text": "hello"}],
        )
        logits = talker.compute_logits(output)

        assert output.text_hidden_states.shape == (4, 3)
        assert "audio" in output.multimodal_outputs
        assert output.multimodal_outputs["sr"].shape == (1,)
        assert int(output.multimodal_outputs["sr"][0].item()) == 24000
        assert logits.shape == (4, 8)
        assert torch.isneginf(logits[:, 0]).all()
        assert torch.equal(logits[:, 1], torch.zeros(4))

    def test_legacy_sampler_forces_scheduler_stop_token(self) -> None:
        talker = _make_native_talker_shell()
        logits = torch.zeros(2, 8)

        assert talker.sample(logits, sampling_metadata=None) is None

        talker._native_paged_talker = False
        sample_output = talker.sample(logits, sampling_metadata=None)

        assert torch.equal(sample_output.sampled_token_ids.cpu(), torch.ones(2, 1, dtype=torch.int32))

    def test_native_nonfinal_output_marks_empty_sparse_audio(self) -> None:
        talker = _make_native_talker_shell()

        output = talker.make_omni_output(torch.zeros(1, 3))

        assert torch.equal(output.text_hidden_states, torch.zeros(1, 3))
        assert output.multimodal_outputs == {"meta": {"req_id": [], "sparse_audio": ["1"]}}

    def test_legacy_warmup_without_request_info_returns_dummy_hidden(self) -> None:
        talker = _make_native_talker_shell()
        talker._native_paged_talker = False

        output = talker.forward(
            torch.tensor([4, 5, 6]),
            torch.tensor([0, 1, 2]),
            runtime_additional_information=None,
        )

        assert output.text_hidden_states.shape == (3, 3)
        assert output.multimodal_outputs == {}

    def test_min_steps_suppresses_early_stop_logits_until_audio_can_finalize(self) -> None:
        talker = _make_native_talker_shell([torch.tensor([[0.0, 1.0]])])
        talker.state_manager.create("req-min", his_lat=torch.zeros(1, 4, 3), min_steps=2, max_steps=5)
        talker._pending_requests = [("req-min", True, 1)]

        hidden = talker.forward_step(
            torch.tensor([4]),
            torch.tensor([0]),
            inputs_embeds=torch.zeros(1, 3),
        )
        logits = talker.compute_logits(hidden)

        assert logits[0, 0] > logits[0, 1]
        assert "req-min" in talker.state_manager
        assert talker.state_manager.get("req-min").step == 1
        assert talker._audio_queue == []

    def test_min_steps_matches_legacy_zero_based_loop_gate(self) -> None:
        talker = _make_native_talker_shell(
            [
                torch.tensor([[0.0, 1.0]]),
                torch.tensor([[0.0, 1.0]]),
            ]
        )
        talker.state_manager.create("req-legacy-min", his_lat=torch.zeros(1, 4, 3), min_steps=0, max_steps=5)

        talker._pending_requests = [("req-legacy-min", True, 1)]
        hidden_0 = talker.forward_step(
            torch.tensor([4]),
            torch.tensor([0]),
            inputs_embeds=torch.zeros(1, 3),
        )
        logits_0 = talker.compute_logits(hidden_0)

        assert logits_0[0, 0] > logits_0[0, 1]
        assert "req-legacy-min" in talker.state_manager
        assert talker.state_manager.get("req-legacy-min").step == 1
        assert talker._audio_queue == []

        talker._pending_requests = [("req-legacy-min", True, 1)]
        hidden_1 = talker.forward_step(
            torch.tensor([4]),
            torch.tensor([1]),
            inputs_embeds=torch.zeros(1, 3),
        )
        logits_1 = talker.compute_logits(hidden_1)
        output = talker.make_omni_output(hidden_1)

        # Delay-stop: CONTINUE on the detection step; STOP follows on the next
        # scheduled step from the finished-state branch.
        assert logits_1[0, 0] > logits_1[0, 1]
        assert "req-legacy-min" in talker.state_manager
        assert talker.state_manager.get("req-legacy-min").finished is True
        assert output.multimodal_outputs["meta"]["req_id"] == ["req-legacy-min"]
        assert "audio" in output.multimodal_outputs
        talker.on_requests_finished(["req-legacy-min"])
        assert "req-legacy-min" not in talker.state_manager

    def test_chunked_prefill_slices_full_embeds_and_waits_for_final_chunk(self) -> None:
        talker = _make_native_talker_shell([torch.tensor([[1.0, 0.0]])])
        full_embeds = torch.arange(12, dtype=torch.float32).reshape(4, 3)

        ids_0, embeds_0, _ = talker.preprocess(
            torch.tensor([0, 0]),
            None,
            request_id="req-chunk",
            _omni_is_prefill=True,
            _omni_num_computed_tokens=0,
            _omni_prompt_len=4,
            prefill_embeds=full_embeds,
            max_steps=4,
            min_steps=0,
        )
        hidden_0 = talker.forward_step(ids_0, torch.tensor([0, 1]), inputs_embeds=embeds_0)

        assert torch.equal(embeds_0, full_embeds[:2])
        assert talker.audio_generator.calls == []
        assert talker.state_manager.get("req-chunk").prefill_done is False
        assert talker.compute_logits(hidden_0[-1:])[0, 0] == 1.0

        ids_1, embeds_1, _ = talker.preprocess(
            torch.tensor([0, 0]),
            None,
            request_id="req-chunk",
            _omni_is_prefill=True,
            _omni_num_computed_tokens=2,
            _omni_prompt_len=4,
            prefill_embeds=full_embeds,
            max_steps=4,
            min_steps=0,
        )
        hidden_1 = talker.forward_step(ids_1, torch.tensor([2, 3]), inputs_embeds=embeds_1)
        _ = talker.compute_logits(hidden_1[-1:])

        assert torch.equal(embeds_1, full_embeds[2:])
        assert talker.state_manager.get("req-chunk").prefill_done is True
        assert len(talker.audio_generator.calls) == 1

    def test_prefill_rejects_unsized_dummy_prompt_slots(self) -> None:
        talker = _make_native_talker_shell()

        with pytest.raises(ValueError, match="prompt slots are shorter"):
            talker.preprocess(
                torch.tensor([0]),
                None,
                request_id="req-too-short",
                _omni_is_prefill=True,
                _omni_num_computed_tokens=0,
                _omni_prompt_len=1,
                prefill_embeds=torch.ones(4, 3),
                max_steps=4,
                min_steps=0,
            )

    def test_finished_hook_evicts_state_without_next_forward(self) -> None:
        talker = _make_native_talker_shell()
        talker.state_manager.create("req-a", his_lat=torch.zeros(1, 4, 3))
        talker.state_manager.create("req-b", his_lat=torch.zeros(1, 4, 3))
        talker._pending_requests = [("req-a", True, 1), ("req-b", True, 1)]
        talker._results_queue = [("req-a", torch.zeros(1, 2)), ("req-b", torch.zeros(1, 2))]
        talker._audio_queue = [("req-a", {"audio": torch.zeros(2)}), ("req-b", {"audio": torch.ones(2)})]

        talker.on_requests_finished(["req-a"])

        assert "req-a" not in talker.state_manager
        assert "req-b" in talker.state_manager
        assert talker._deferred_cleanup_ids == set()
        assert talker._pending_requests == [("req-b", True, 1)]
        assert [req_id for req_id, _ in talker._results_queue] == ["req-b"]
        assert [req_id for req_id, _ in talker._audio_queue] == ["req-b"]

    def test_native_weight_loader_routes_backbone_and_components(self, monkeypatch: pytest.MonkeyPatch) -> None:
        pytest.importorskip("vllm")
        from vllm_omni.model_executor.models.ming_flash_omni import ming_flash_omni_talker as talker_mod

        class _FakeAutoWeightsLoader:
            def __init__(self, module, skip_prefixes=(), skip_substrs=()) -> None:
                self.module = module
                self.skip_prefixes = tuple(skip_prefixes)
                self.skip_substrs = tuple(skip_substrs)
                self.received = []
                loader_instances.append(self)

            def load_weights(self, weights):
                self.received = list(weights)
                return {
                    name
                    for name, _ in self.received
                    if not any(name.startswith(prefix) for prefix in self.skip_prefixes)
                    and not any(substr in name for substr in self.skip_substrs)
                }

        class _FakeNativePagedBackbone(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.anchor = torch.nn.Parameter(torch.zeros(1))
                self.received = []

            def load_weights(self, weights):
                self.received = list(weights)
                return {name for name, _ in self.received}

        loader_instances = []
        monkeypatch.setattr(talker_mod, "AutoWeightsLoader", _FakeAutoWeightsLoader)
        talker = _make_native_talker_shell()
        fake_model = _FakeNativePagedBackbone()
        talker.model = fake_model
        talker.audio_vae = None
        weights = [
            ("model.embed_tokens.weight", torch.zeros(16, 3)),
            ("model.layers.0.self_attn.q_proj.weight", torch.zeros(3, 3)),
            ("aggregator.proj.weight", torch.zeros(3, 3)),
            ("stop_head.weight", torch.zeros(2, 3)),
            ("audio_vae.decoder.weight", torch.zeros(1)),
            ("rotary_embed.inv_freq", torch.zeros(1)),
        ]

        loaded = talker._load_native_paged_weights(weights)

        assert [name for name, _ in fake_model.received] == [
            "model.embed_tokens.weight",
            "model.layers.0.self_attn.q_proj.weight",
        ]
        assert len(loader_instances) == 1
        assert [name for name, _ in loader_instances[0].received] == [
            "aggregator.proj.weight",
            "stop_head.weight",
            "audio_vae.decoder.weight",
            "rotary_embed.inv_freq",
        ]
        assert "aggregator.proj.weight" in loaded
        assert "stop_head.weight" in loaded
        assert "model.model.embed_tokens.weight" in loaded
        assert "model.model.layers.0.self_attn.q_proj.weight" in loaded
        assert "audio_vae.decoder.weight" not in loaded
        assert "rotary_embed.inv_freq" not in loaded
