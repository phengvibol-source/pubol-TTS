# SPDX-License-Identifier: Apache-2.0
# Copyright 2025 The vLLM-Omni team.
# Copyright (c) Ant Group. All rights reserved.
"""vLLM-native paged LLM backbone for the Ming-flash-omni-2.0 talker.

Replaces the HuggingFace ``Qwen2Model`` + ``StaticCache`` used by
``MingAudioGenerator`` with vLLM's ``Qwen2Model`` (PagedAttention, KV cache
owned by the engine ``KVCacheManager``).

References:
- cosyvoice3/cosyvoice3_talker.py  (VLLMQwen2Encoder: minimal native-Qwen2 + ForwardContext KV)
- voxcpm2/minicpm4_paged.py        (custom paged backbone keeping model-specific numerics)
"""

from __future__ import annotations

import copy
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.sequence import IntermediateTensors

try:
    from vllm.logger import init_logger
except ModuleNotFoundError:  # pragma: no cover - local unit tests may not install vLLM.
    import logging

    def init_logger(name: str) -> logging.Logger:
        return logging.getLogger(name)

logger = init_logger(__name__)


class MingTalkerPagedLM(nn.Module):
    """Thin wrapper over vLLM-native ``Qwen2Model`` for the talker AR backbone.

    Responsibilities:
      * own the paged-attention Qwen2 stack (KV cache lives in the engine pool);
      * expose ``embed_input_ids`` so the runner can build ``inputs_embeds``;
      * run one scheduler-driven step (prefill or decode) and return hidden states
        — the per-step control loop lives in the scheduler/runner, NOT here
        (this is the inversion described in design doc section 3.1).
    """

    def __init__(
        self,
        *,
        vllm_config: "VllmConfig",
        prefix: str = "",
        hf_config: Any | None = None,
        model_cls: type[nn.Module] | None = None,
    ) -> None:
        super().__init__()
        self.vllm_config = vllm_config
        self.prefix = prefix
        self.llm_config = hf_config if hf_config is not None else getattr(vllm_config.model_config, "hf_config", None)
        if self.llm_config is None:
            raise ValueError("MingTalkerPagedLM requires vllm_config.model_config.hf_config")
        model_vllm_config = _replace_hf_config(vllm_config, self.llm_config) if hf_config is not None else vllm_config

        if model_cls is None:
            try:
                from vllm.model_executor.models.qwen2 import Qwen2Model
            except ModuleNotFoundError as e:  # pragma: no cover - depends on deployment env.
                raise RuntimeError("vLLM is required to construct MingTalkerPagedLM") from e
            model_cls = Qwen2Model

        self.model = model_cls(vllm_config=model_vllm_config, prefix=prefix)
        self.hidden_size = int(getattr(self.llm_config, "hidden_size"))

    # -------------------- vLLM model hooks --------------------

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Token ids -> input embeddings (delegates to the backbone embedding)."""
        if hasattr(self.model, "embed_input_ids"):
            return self.model.embed_input_ids(input_ids)
        return self.model.get_input_embeddings()(input_ids)

    def get_input_embeddings(self):
        """Return the inner token embedding callable/module when available."""
        get_embeddings = getattr(self.model, "get_input_embeddings", None)
        if callable(get_embeddings):
            return get_embeddings()
        embed_tokens = getattr(self.model, "embed_tokens", None)
        if embed_tokens is not None:
            return embed_tokens
        return self.embed_input_ids

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: "IntermediateTensors | None" = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> "torch.Tensor | IntermediateTensors":
        """One scheduler-driven step over a flattened batch of tokens.

        Args:
            input_ids:  [total_tokens]  (ignored when inputs_embeds is given).
            positions:  [total_tokens]  RoPE positions.
            inputs_embeds: [total_tokens, hidden] — precomputed embeddings
                (for the talker, the aggregator feedback embedding at decode steps).

        Returns:
            hidden_states [total_tokens, hidden]; KV is read/written to paged
            blocks via the ForwardContext set by the model runner.
        """
        if inputs_embeds is not None:
            if inputs_embeds.ndim not in (2, 3):
                raise ValueError(
                    f"inputs_embeds must be 2D or 3D, got shape={tuple(inputs_embeds.shape)}"
                )
            if not torch.is_floating_point(inputs_embeds):
                raise ValueError(
                    "inputs_embeds must be floating point for MingTalkerPagedLM, "
                    f"got {inputs_embeds.dtype}"
                )
            if inputs_embeds.shape[-1] != self.hidden_size:
                raise ValueError(
                    "inputs_embeds hidden size mismatch: "
                    f"got {inputs_embeds.shape[-1]}, expected {self.hidden_size}"
                )
            if inputs_embeds.ndim == 3:
                inputs_embeds = inputs_embeds.reshape(-1, self.hidden_size)

        if positions is not None:
            positions = positions.reshape(-1)
            if positions.dtype not in (torch.int32, torch.int64):
                raise ValueError(
                    "positions must be int32 or int64 for MingTalkerPagedLM paged attention, "
                    f"got {positions.dtype}"
                )
        else:
            raise ValueError("positions must be provided for MingTalkerPagedLM paged attention")

        if input_ids is None:
            if inputs_embeds is None:
                raise ValueError("input_ids or inputs_embeds must be provided")
            input_ids = torch.zeros(inputs_embeds.shape[0], dtype=torch.long, device=inputs_embeds.device)
        else:
            input_ids = input_ids.reshape(-1)
            if input_ids.dtype not in (torch.int32, torch.int64):
                raise ValueError(
                    "input_ids must be int32 or int64 for MingTalkerPagedLM, "
                    f"got {input_ids.dtype}"
                )
        self._validate_forward_rows(input_ids=input_ids, positions=positions, inputs_embeds=inputs_embeds)
        self._validate_forward_devices(input_ids=input_ids, positions=positions, inputs_embeds=inputs_embeds)

        return self.model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
        )

    @staticmethod
    def _validate_forward_rows(
        *,
        input_ids: torch.Tensor,
        positions: torch.Tensor | None,
        inputs_embeds: torch.Tensor | None,
    ) -> None:
        num_tokens = int(input_ids.shape[0])
        if positions is not None and int(positions.shape[-1]) != num_tokens:
            raise RuntimeError(
                "MingTalkerPagedLM scheduler row mismatch: "
                f"input_ids={num_tokens}, positions={int(positions.shape[-1])}"
            )
        if inputs_embeds is not None and int(inputs_embeds.shape[0]) != num_tokens:
            raise RuntimeError(
                "MingTalkerPagedLM scheduler row mismatch: "
                f"input_ids={num_tokens}, inputs_embeds={int(inputs_embeds.shape[0])}"
            )

    @staticmethod
    def _validate_forward_devices(
        *,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None,
    ) -> None:
        if positions.device != input_ids.device:
            raise RuntimeError(
                "MingTalkerPagedLM scheduler device mismatch: "
                f"input_ids={input_ids.device}, positions={positions.device}"
            )
        if inputs_embeds is not None and inputs_embeds.device != input_ids.device:
            raise RuntimeError(
                "MingTalkerPagedLM scheduler device mismatch: "
                f"input_ids={input_ids.device}, inputs_embeds={inputs_embeds.device}"
            )

    def make_empty_intermediate_tensors(
        self,
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> "IntermediateTensors | None":
        """Delegate pipeline-parallel intermediate allocation to Qwen2Model."""
        make_empty = getattr(self.model, "make_empty_intermediate_tensors", None)
        if callable(make_empty):
            return make_empty(batch_size, dtype, device)
        return None

    # -------------------- weight loading --------------------

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load talker LLM weights, remapping HF Qwen2 names -> vLLM names.

        The talker checkpoint stores the backbone under ``model.*``. The inner
        vLLM ``Qwen2Model`` expects bare Qwen2 names and owns the q/k/v and
        gate/up fusion rules, so this wrapper strips one ``model.`` prefix and
        delegates loading to the inner model.
        """
        inner_weights: list[tuple[str, torch.Tensor]] = []
        for name, tensor in weights:
            if name.startswith("model."):
                name = name[len("model.") :]
            inner_weights.append((name, tensor))

        if hasattr(self.model, "load_weights"):
            loaded = self.model.load_weights(iter(inner_weights))
            return {name if name.startswith("model.") else f"model.{name}" for name in loaded}

        # Test-only fallback for tiny fake backbones without a custom loader.
        params = dict(self.model.named_parameters())
        loaded: set[str] = set()
        for name, tensor in inner_weights:
            param = params.get(name)
            if param is None:
                continue
            with torch.no_grad():
                param.copy_(tensor.to(device=param.device, dtype=param.dtype))
            loaded.add(f"model.{name}")
        return loaded

    # -------------------- helpers --------------------

    def kv_cache_spec(self) -> dict[str, Any]:
        """KV cache spec for this backbone (heads/layers/dtype/block).

        Local introspection helper for tests/debug logs. This is not the
        ``StagePipelineConfig.omni_kv_config`` connector-transfer contract.
        """
        num_heads = int(getattr(self.llm_config, "num_attention_heads"))
        hidden_size = int(getattr(self.llm_config, "hidden_size"))
        num_kv_heads = int(getattr(self.llm_config, "num_key_value_heads", num_heads))
        cache_config = getattr(self.vllm_config, "cache_config", None)
        model_config = getattr(self.vllm_config, "model_config", None)
        return {
            "num_hidden_layers": int(getattr(self.llm_config, "num_hidden_layers")),
            "num_attention_heads": num_heads,
            "num_key_value_heads": num_kv_heads,
            "hidden_size": hidden_size,
            "head_size": hidden_size // num_heads,
            "block_size": getattr(cache_config, "block_size", None),
            "dtype": str(getattr(model_config, "dtype", "")),
        }


def _replace_hf_config(vllm_config: "VllmConfig", hf_config: Any) -> "VllmConfig":
    """Return a shallow vLLM config clone whose model_config uses hf_config.

    Prefer vLLM's native ``with_hf_config`` helper when present. The shallow
    copy fallback keeps older/minimal test configs working without re-running
    model validators.
    """
    with_hf_config = getattr(vllm_config, "with_hf_config", None)
    if callable(with_hf_config):
        cloned = with_hf_config(hf_config)
        model_config = getattr(cloned, "model_config", None)
        if hasattr(model_config, "hf_text_config"):
            model_config.hf_text_config = hf_config
        return cloned

    cloned = copy.copy(vllm_config)
    model_config = copy.copy(vllm_config.model_config)
    model_config.hf_config = hf_config
    if hasattr(model_config, "hf_text_config"):
        model_config.hf_text_config = hf_config
    cloned.model_config = model_config
    return cloned
