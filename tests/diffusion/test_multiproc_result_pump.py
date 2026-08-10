# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Regression tests for https://github.com/vllm-project/vllm-omni/issues/5793."""

import concurrent.futures
import queue
import threading
from typing import Any

import pytest
import torch

from vllm_omni.diffusion.data import AsyncDiffusionOutput, AsyncOutputKind, DiffusionOutput
from vllm_omni.diffusion.executor.multiproc_executor import MultiprocDiffusionExecutor

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model, pytest.mark.cpu]


class _RacyFuture(concurrent.futures.Future):
    # done() always lies and reports False, to deterministically force the
    # pump's check-then-act race window without needing real thread timing.
    def done(self) -> bool:
        return False


def _make_bare_executor() -> MultiprocDiffusionExecutor:
    executor = object.__new__(MultiprocDiffusionExecutor)
    executor._futures_lock = threading.RLock()
    executor._rpc_futures = {}
    executor._output_futures = {}
    executor._batch_split_map = {}
    executor._completed_outputs = {}
    executor._sync_result_buffer = queue.Queue()
    executor._pump_stop = threading.Event()
    executor._is_failed = False
    return executor


class _OneShotResultMQ:
    def __init__(self, executor: MultiprocDiffusionExecutor, messages: list[AsyncDiffusionOutput]) -> None:
        self._executor = executor
        self._messages = list(messages)

    def dequeue(self, timeout: float | None = None) -> AsyncDiffusionOutput:
        if self._messages:
            return self._messages.pop(0)
        self._executor._pump_stop.set()
        raise TimeoutError


def _output_ready_msg(async_output_id: str, tag: str) -> AsyncDiffusionOutput:
    return AsyncDiffusionOutput(
        kind=AsyncOutputKind.OUTPUT_READY,
        async_output_id=async_output_id,
        output=DiffusionOutput(output=torch.tensor([0]), error=tag),
    )


def _racy_cancelled_future() -> concurrent.futures.Future[Any]:
    fut = _RacyFuture()
    fut.cancel()
    assert fut.cancelled()
    return fut


class TestResultPumpCancelledFutureRace:
    def test_late_output_for_racing_cancel_does_not_crash_pump(self):
        executor = _make_bare_executor()

        fut = _racy_cancelled_future()
        executor._output_futures["req-aborted"] = fut

        result_mq = _OneShotResultMQ(executor, [_output_ready_msg("req-aborted", "late")])

        executor._result_pump(result_mq)

        assert fut.cancelled()
        assert "req-aborted" not in executor._output_futures

    def test_late_rpc_result_racing_cancel_does_not_crash_pump(self):
        executor = _make_bare_executor()

        fut = _racy_cancelled_future()
        executor._rpc_futures["rpc-aborted"] = fut

        msg = AsyncDiffusionOutput(kind=AsyncOutputKind.RPC_RESULT, rpc_id="rpc-aborted")
        result_mq = _OneShotResultMQ(executor, [msg])

        executor._result_pump(result_mq)

        assert fut.cancelled()

    def test_pump_keeps_processing_after_a_cancelled_future_race(self):
        executor = _make_bare_executor()

        cancelled_fut = _racy_cancelled_future()
        executor._output_futures["req-aborted"] = cancelled_fut

        healthy_fut: concurrent.futures.Future = concurrent.futures.Future()
        executor._output_futures["req-healthy"] = healthy_fut

        result_mq = _OneShotResultMQ(
            executor,
            [
                _output_ready_msg("req-aborted", "late"),
                _output_ready_msg("req-healthy", "result_for_req-healthy"),
            ],
        )

        executor._result_pump(result_mq)

        assert healthy_fut.done()
        assert healthy_fut.result().error == "result_for_req-healthy"
