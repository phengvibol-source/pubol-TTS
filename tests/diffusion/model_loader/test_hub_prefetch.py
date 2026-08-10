# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import contextlib

import pytest

from vllm_omni.diffusion.model_loader import hub_prefetch

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_prefetch_subfolders_forwards_revision(mocker):
    snapshot_download = mocker.patch("huggingface_hub.snapshot_download")
    mocker.patch.object(hub_prefetch, "_repo_prefetch_lock", return_value=contextlib.nullcontext())

    hub_prefetch.prefetch_subfolders(
        "test-org/test-model",
        ["transformer"],
        local_files_only=False,
        revision="test-revision",
    )

    snapshot_download.assert_called_once_with(
        repo_id="test-org/test-model",
        allow_patterns=["transformer/*", "transformer/**", "*.json", "*.txt"],
        revision="test-revision",
    )


def test_from_pretrained_retry_prefetches_same_revision(mocker):
    expected = object()
    factory = mocker.Mock(side_effect=[OSError("missing shard"), expected])
    prefetch = mocker.patch.object(hub_prefetch, "prefetch_subfolders")
    mocker.patch.object(hub_prefetch.time, "sleep")

    result = hub_prefetch.from_pretrained_with_prefetch(
        factory,
        "test-org/test-model",
        subfolder="transformer",
        prefetch_list=["transformer"],
        local_files_only=False,
        max_attempts=2,
        revision="test-revision",
    )

    assert result is expected
    prefetch.assert_called_once_with(
        "test-org/test-model",
        ["transformer"],
        local_files_only=False,
        revision="test-revision",
    )
