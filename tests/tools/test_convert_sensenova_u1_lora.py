# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from tools.sensenova_u1.convert_lora_to_peft import convert_sensenova_lora

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _source_tensors(rank: int = 2, alpha: int = 2) -> dict[str, torch.Tensor]:
    return {
        "language_model.model.layers.0.self_attn.q_proj_mot_gen.lora_down.weight": torch.arange(
            rank * 4, dtype=torch.float32
        ).reshape(rank, 4),
        "language_model.model.layers.0.self_attn.q_proj_mot_gen.lora_up.weight": torch.arange(
            4 * rank, dtype=torch.float32
        ).reshape(4, rank),
        "language_model.model.layers.0.self_attn.q_proj_mot_gen.alpha": torch.tensor(alpha, dtype=torch.int32),
        "fm_modules.fm_head.0.lora_down.weight": torch.ones((rank, 4), dtype=torch.float32),
        "fm_modules.fm_head.0.lora_up.weight": torch.full((4, rank), 2.0, dtype=torch.float32),
        "fm_modules.fm_head.0.alpha": torch.tensor(alpha, dtype=torch.int32),
    }


def test_convert_sensenova_lora_writes_peft_adapter(tmp_path):
    source_path = tmp_path / "official.safetensors"
    output_dir = tmp_path / "peft"
    source_tensors = _source_tensors()
    save_file(source_tensors, str(source_path))

    convert_sensenova_lora(source_path, output_dir)

    converted = load_file(str(output_dir / "adapter_model.safetensors"))
    assert set(converted) == {
        "base_model.model.language_model.model.layers.0.self_attn.q_proj_mot_gen.lora_A.weight",
        "base_model.model.language_model.model.layers.0.self_attn.q_proj_mot_gen.lora_B.weight",
        "base_model.model.fm_modules.fm_head.0.lora_A.weight",
        "base_model.model.fm_modules.fm_head.0.lora_B.weight",
    }
    assert torch.equal(
        converted["base_model.model.language_model.model.layers.0.self_attn.q_proj_mot_gen.lora_A.weight"],
        source_tensors["language_model.model.layers.0.self_attn.q_proj_mot_gen.lora_down.weight"],
    )
    assert torch.equal(
        converted["base_model.model.fm_modules.fm_head.0.lora_B.weight"],
        source_tensors["fm_modules.fm_head.0.lora_up.weight"],
    )

    config = json.loads((output_dir / "adapter_config.json").read_text(encoding="utf-8"))
    assert config == {
        "bias": "none",
        "lora_alpha": 2,
        "peft_type": "LORA",
        "r": 2,
        "target_modules": [
            "fm_modules.fm_head.0",
            "language_model.model.layers.0.self_attn.q_proj_mot_gen",
        ],
    }


def test_convert_sensenova_lora_rejects_inconsistent_alpha(tmp_path):
    source_path = tmp_path / "official.safetensors"
    tensors = _source_tensors()
    tensors["fm_modules.fm_head.0.alpha"] = torch.tensor(4, dtype=torch.int32)
    save_file(tensors, str(source_path))

    with pytest.raises(ValueError, match="single alpha"):
        convert_sensenova_lora(source_path, tmp_path / "peft")


def test_convert_sensenova_lora_rejects_missing_pair(tmp_path):
    source_path = tmp_path / "official.safetensors"
    tensors = _source_tensors()
    del tensors["fm_modules.fm_head.0.lora_up.weight"]
    save_file(tensors, str(source_path))

    with pytest.raises(ValueError, match="missing lora_up"):
        convert_sensenova_lora(source_path, tmp_path / "peft")
