# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from types import SimpleNamespace

import pytest

from vllm_omni.model_executor.models.ming_flash_omni.talker_module import (
    CFM,
    Aggregator,
    CFMGraphExecutor,
    CFMGraphExecutorPool,
    DiT,
    cfm_graph_capture_sizes,
)

torch = pytest.importorskip("torch")
pytest.importorskip("x_transformers")

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA for graph capture"),
]

_LATENT_DIM = 8
_PATCH_SIZE = 4
_HIS_PATCH_SIZE = 8
_LLM_HIDDEN = 16
_DIT_HIDDEN = 32
_AGG_HIDDEN = 32
_NUM_HEADS = 4
_DEPTH = 2
_STEPS = 5
_DTYPE = torch.float32


def _warmup_pipeline(cfm: CFM, aggregator: Aggregator, stop_head: torch.nn.Linear, device: torch.device) -> None:
    llm_cond = torch.randn(1, 1, _LLM_HIDDEN, device=device, dtype=_DTYPE)
    lat_cond = torch.randn(1, _HIS_PATCH_SIZE, _LATENT_DIM, device=device, dtype=_DTYPE)
    y0 = torch.randn(1, _PATCH_SIZE, _LATENT_DIM, device=device, dtype=_DTYPE)
    t = torch.linspace(0.0, 1.0, _STEPS + 1, device=device, dtype=_DTYPE)
    sde_args = torch.tensor([2.0, 0.25, 0.0], device=device, dtype=_DTYPE)
    sde_rnd = torch.randn(_STEPS, 1, _PATCH_SIZE, _LATENT_DIM, device=device, dtype=_DTYPE)

    with torch.no_grad():
        gen_lat = cfm.sample(llm_cond, lat_cond, y0, t, sde_args, sde_rnd)
        aggregator(gen_lat)
        stop_head(llm_cond[:, -1, :]).softmax(dim=-1)
    torch.accelerator.synchronize(device)


def _build_pipeline():
    device = torch.device("cuda")
    dit = (
        DiT(
            in_channels=_LATENT_DIM,
            hidden_size=_DIT_HIDDEN,
            depth=_DEPTH,
            num_heads=_NUM_HEADS,
            mlp_ratio=2.0,
            llm_cond_dim=_LLM_HIDDEN,
        )
        .to(device=device, dtype=_DTYPE)
        .eval()
    )
    cfm = CFM(dit, steps=_STEPS, sway_sampling_coef=-1.0).to(device=device, dtype=_DTYPE).eval()
    aggregator = (
        Aggregator(
            in_channels=_LATENT_DIM,
            hidden_size=_AGG_HIDDEN,
            depth=_DEPTH,
            num_heads=_NUM_HEADS,
            mlp_ratio=2.0,
            llm_input_dim=_LLM_HIDDEN,
        )
        .to(device=device, dtype=_DTYPE)
        .eval()
    )
    stop_head = torch.nn.Linear(_LLM_HIDDEN, 2).to(device=device, dtype=_DTYPE).eval()

    config = SimpleNamespace(steps=_STEPS, patch_size=_PATCH_SIZE)
    _warmup_pipeline(cfm, aggregator, stop_head, device)
    return config, cfm, aggregator, stop_head, device


@pytest.fixture(scope="module")
def pipeline():
    """Build the CFM/Aggregator/StopHead pipeline once per module.

    Module scope keeps the eager warmup RNG (``_warmup_pipeline``) from being
    replayed after graphs are captured in earlier tests, which otherwise trips
    ``Offset increment outside graph capture``. Each test still builds its own
    executor (with its own dedicated graph pool) from these shared modules.
    """
    return _build_pipeline()


class TestCFMGraphExecutor:
    """Capture once, replay twice: outputs must stay consistently-shaped."""

    def test_execute_shapes_and_replay(self, pipeline) -> None:
        config, cfm, aggregator, stop_head, device = pipeline
        executor = CFMGraphExecutor(config, cfm, aggregator, stop_head)

        bsz = 1
        input_tensor = torch.randn(bsz, 1, _LLM_HIDDEN, device=device, dtype=_DTYPE)
        his_lat = torch.randn(bsz, _HIS_PATCH_SIZE, _LATENT_DIM, device=device, dtype=_DTYPE)

        gen_lat, inputs_embeds, stop_out = executor.execute(input_tensor, his_lat)
        torch.accelerator.synchronize()

        assert gen_lat.shape == (bsz, _PATCH_SIZE, _LATENT_DIM)
        assert inputs_embeds.shape == (bsz, 1, _LLM_HIDDEN)
        assert stop_out.shape == (bsz, 2)
        assert torch.isfinite(gen_lat).all()
        assert torch.isfinite(inputs_embeds).all()
        # stop_head output is softmax-normalized across the last dim.
        assert torch.allclose(stop_out.sum(dim=-1), torch.ones(bsz, device=device, dtype=_DTYPE), atol=1e-4)

        # Replay the captured graph with fresh inputs — shapes must match.
        new_input = torch.randn_like(input_tensor)
        new_his = torch.randn_like(his_lat)
        gen_lat2, inputs_embeds2, stop_out2 = executor.execute(new_input, new_his)
        torch.accelerator.synchronize()
        assert gen_lat2.shape == gen_lat.shape
        assert inputs_embeds2.shape == inputs_embeds.shape
        assert stop_out2.shape == stop_out.shape
        assert 1 in executor._buckets  # bucket for batch size 1 was captured

    def test_execute_is_noninplace_on_inputs(self, pipeline) -> None:
        config, cfm, aggregator, stop_head, device = pipeline
        executor = CFMGraphExecutor(config, cfm, aggregator, stop_head)

        input_tensor = torch.randn(1, 1, _LLM_HIDDEN, device=device, dtype=_DTYPE)
        his_lat = torch.randn(1, _HIS_PATCH_SIZE, _LATENT_DIM, device=device, dtype=_DTYPE)
        snapshot_input = input_tensor.clone()
        snapshot_his = his_lat.clone()

        executor.execute(input_tensor, his_lat)
        torch.accelerator.synchronize()
        assert torch.equal(input_tensor, snapshot_input)
        assert torch.equal(his_lat, snapshot_his)

    def _noise(self, bsz: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        randn = torch.randn(bsz, _PATCH_SIZE, _LATENT_DIM, device=device, dtype=_DTYPE)
        sde = torch.randn(_STEPS, bsz, _PATCH_SIZE, _LATENT_DIM, device=device, dtype=_DTYPE)
        return randn, sde

    def test_growing_batch_does_not_crash(self, pipeline) -> None:
        """The pre-fix crash: capture at batch=1, then a batch=2 step under
        continuous batching. With bucketing each size gets its own graph."""
        config, cfm, aggregator, stop_head, device = pipeline
        executor = CFMGraphExecutor(config, cfm, aggregator, stop_head, capture_sizes=[1, 2, 4])

        for bsz in (1, 2, 3, 4):
            input_tensor = torch.randn(bsz, 1, _LLM_HIDDEN, device=device, dtype=_DTYPE)
            his_lat = torch.randn(bsz, _HIS_PATCH_SIZE, _LATENT_DIM, device=device, dtype=_DTYPE)
            gen_lat, inputs_embeds, stop_out = executor.execute(input_tensor, his_lat)
            torch.accelerator.synchronize()
            assert gen_lat.shape == (bsz, _PATCH_SIZE, _LATENT_DIM)
            assert inputs_embeds.shape == (bsz, 1, _LLM_HIDDEN)
            assert stop_out.shape == (bsz, 2)
            assert torch.isfinite(gen_lat).all()

        # batch 3 rounds up to bucket 4; buckets {1,2,4} captured, not {3}.
        assert set(executor._buckets) == {1, 2, 4}

    def test_batch_above_max_bucket_falls_back_to_eager(self, pipeline) -> None:
        """A batch larger than the largest bucket must degrade to the eager,
        shape-flexible path (correct output, no graph captured) rather than
        crash. Should not happen in practice since the largest bucket equals
        max_num_seqs, but guards against a graph shape mismatch ever recurring."""
        config, cfm, aggregator, stop_head, device = pipeline
        executor = CFMGraphExecutor(config, cfm, aggregator, stop_head, capture_sizes=[1, 2])

        bsz = 3  # exceeds the largest bucket (2)
        input_tensor = torch.randn(bsz, 1, _LLM_HIDDEN, device=device, dtype=_DTYPE)
        his_lat = torch.randn(bsz, _HIS_PATCH_SIZE, _LATENT_DIM, device=device, dtype=_DTYPE)
        gen_lat, inputs_embeds, stop_out = executor.execute(input_tensor, his_lat)
        torch.accelerator.synchronize()

        assert gen_lat.shape == (bsz, _PATCH_SIZE, _LATENT_DIM)
        assert inputs_embeds.shape == (bsz, 1, _LLM_HIDDEN)
        assert stop_out.shape == (bsz, 2)
        assert torch.isfinite(gen_lat).all()
        assert executor._buckets == {}  # eager path captures nothing

    def test_padding_does_not_perturb_real_rows(self, pipeline) -> None:
        """Row 0's output must be identical whether run alone (bucket 1) or as
        the first row of a padded batch (bucket 2), given the same per-row
        noise. Proves the round-up padding leaves real rows untouched."""
        config, cfm, aggregator, stop_head, device = pipeline
        executor = CFMGraphExecutor(config, cfm, aggregator, stop_head, capture_sizes=[1, 2, 4])

        x0 = torch.randn(1, 1, _LLM_HIDDEN, device=device, dtype=_DTYPE)
        h0 = torch.randn(1, _HIS_PATCH_SIZE, _LATENT_DIM, device=device, dtype=_DTYPE)
        randn0, sde0 = self._noise(1, device)

        alone = executor.execute(x0, h0, randn_tensor=randn0, sde_rnd=sde0)
        torch.accelerator.synchronize()

        # Same row 0 inputs/noise, plus an unrelated row 1.
        x1 = torch.randn(1, 1, _LLM_HIDDEN, device=device, dtype=_DTYPE)
        h1 = torch.randn(1, _HIS_PATCH_SIZE, _LATENT_DIM, device=device, dtype=_DTYPE)
        randn1, sde1 = self._noise(1, device)
        batched = executor.execute(
            torch.cat([x0, x1], dim=0),
            torch.cat([h0, h1], dim=0),
            randn_tensor=torch.cat([randn0, randn1], dim=0),
            sde_rnd=torch.cat([sde0, sde1], dim=1),
        )
        torch.accelerator.synchronize()

        for alone_t, batched_t in zip(alone, batched):
            assert torch.allclose(alone_t[0], batched_t[0], atol=1e-4, rtol=1e-4)


class TestCFMGraphCaptureSizes:
    def test_power_of_two_buckets(self) -> None:
        assert cfm_graph_capture_sizes(1) == [1]
        assert cfm_graph_capture_sizes(4) == [1, 2, 4]
        assert cfm_graph_capture_sizes(6) == [1, 2, 4, 6]
        assert cfm_graph_capture_sizes(16) == [1, 2, 4, 8, 16]


class TestCFMGraphExecutorPool:
    def test_pool_acquires_and_releases(self, pipeline) -> None:
        config, cfm, aggregator, stop_head, device = pipeline
        pool = CFMGraphExecutorPool(config, cfm, aggregator, stop_head, pool_size=2)

        input_tensor = torch.randn(1, 1, _LLM_HIDDEN, device=device, dtype=_DTYPE)
        his_lat = torch.randn(1, _HIS_PATCH_SIZE, _LATENT_DIM, device=device, dtype=_DTYPE)

        gen_lat, inputs_embeds, stop_out = pool.execute(input_tensor, his_lat)
        torch.accelerator.synchronize()
        assert gen_lat.shape == (1, _PATCH_SIZE, _LATENT_DIM)
        assert inputs_embeds.shape == (1, 1, _LLM_HIDDEN)
        assert stop_out.shape == (1, 2)
        assert pool.pool.qsize() == 2
