# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from tests.helpers import media

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _stub_transcribe(monkeypatch, platform=None) -> dict:
    """Stub Whisper and the platform, and capture transcription arguments."""
    captured: dict = {}

    class FakeModel:
        def transcribe(self, path, **kwargs):
            captured.update(kwargs)
            return {"text": "London"}

    def load_model(size, device=None):
        captured["device"] = device
        return FakeModel()

    monkeypatch.setitem(sys.modules, "whisper", SimpleNamespace(load_model=load_model))
    monkeypatch.setattr(media, "_serialize_whisper_model_download", lambda model_size: nullcontext())
    if platform is None:
        # Keep the unit test off the accelerator probe so it stays hermetic.
        platform = SimpleNamespace(is_available=lambda: False)
    monkeypatch.setitem(
        sys.modules,
        "vllm_omni.platforms",
        SimpleNamespace(current_omni_platform=platform),
    )
    return captured


def test_transcribe_forwards_requested_language(monkeypatch):
    captured = _stub_transcribe(monkeypatch)

    media._whisper_transcribe_in_current_process("/tmp/does-not-matter.wav", "small", language="en")

    assert captured["language"] == "en"


def test_transcribe_defaults_to_auto_language(monkeypatch):
    # Auto-detect must stay the default: forcing a language globally would break
    # the non-English audio tests (e.g. the Chinese Qwen3-Omni prompts).
    captured = _stub_transcribe(monkeypatch)

    media._whisper_transcribe_in_current_process("/tmp/does-not-matter.wav", "small")

    assert captured.get("language") is None


@pytest.mark.parametrize(
    ("free_memory_by_device", "expected_device", "expected_probe_order"),
    [
        ([media._MIN_FREE_VRAM], "cuda:0", [0]),
        ([media._MIN_FREE_VRAM] * 3, "cuda:2", [2]),
        ([8 * 1024**3, 20 * 1024**3, 24 * 1024**3], "cuda:2", [2]),
        ([media._MIN_FREE_VRAM - 1], "cpu", [0]),
        ([20 * 1024**3, 8 * 1024**3], "cuda:0", [1, 0]),
        ([8 * 1024**3, 12 * 1024**3], "cpu", [1, 0]),
    ],
)
def test_transcribe_selects_device_by_available_memory(
    monkeypatch, free_memory_by_device, expected_device, expected_probe_order
):
    probed_devices = []

    def get_free_memory(device):
        index = int(device.rsplit(":", 1)[1])
        probed_devices.append(index)
        return free_memory_by_device[index]

    platform = SimpleNamespace(
        is_available=lambda: True,
        get_device_count=lambda: len(free_memory_by_device),
        get_torch_device=lambda index: f"cuda:{index}",
        get_free_memory=get_free_memory,
        set_device=lambda device: None,
        synchronize=lambda: None,
        empty_cache=lambda: None,
    )
    captured = _stub_transcribe(monkeypatch, platform)

    media._whisper_transcribe_in_current_process("/tmp/does-not-matter.wav")

    assert captured["device"] == expected_device
    assert probed_devices == expected_probe_order


def test_bytes_entrypoint_forwards_language_to_subprocess(monkeypatch, tmp_path):
    """Cover the two hops the tests above skip: bytes -> file -> executor.submit.

    The real call crosses a spawn ProcessPoolExecutor, so capture what gets
    submitted rather than what the worker eventually does.
    """
    submitted: dict = {}

    class FakeExecutor:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def submit(self, fn, *args):
            submitted["fn"] = fn
            submitted["args"] = args
            return SimpleNamespace(result=lambda: "London")

    monkeypatch.setattr(media.concurrent.futures, "ProcessPoolExecutor", lambda *a, **kw: FakeExecutor())

    wav = tmp_path / "clip.wav"
    sf.write(wav, np.zeros(2400, dtype=np.float32), 24000)

    assert media.convert_audio_bytes_to_text(wav.read_bytes(), "small", "en") == "London"

    assert submitted["fn"] is media._whisper_transcribe_in_current_process
    assert submitted["args"][1:] == ("small", "en")
