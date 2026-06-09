# SPDX-License-Identifier: Apache-2.0
# Copyright 2025 The vLLM-Omni team.
# Copyright (c) Ant Group. All rights reserved.
"""Batched audio-side step helpers for the native-paged Ming talker."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from .talker_request_state import MingTalkerRequestState


@dataclass(slots=True)
class MingTalkerAudioBatchStep:
    """Result of one batched CFM/Aggregator step."""

    gen_lat: torch.Tensor
    next_inputs_embeds: torch.Tensor
    stop_out: torch.Tensor
    stop_mask: torch.Tensor


def normalize_last_hidden_for_batch(last_hidden: torch.Tensor, batch_size: int) -> torch.Tensor:
    """Normalize hidden states to [batch, 1, hidden] for CFM conditioning."""
    if last_hidden.ndim == 1:
        if batch_size != 1:
            raise ValueError(f"1D last_hidden only supports batch_size=1, got {batch_size}")
        return last_hidden.reshape(1, 1, -1)

    if last_hidden.ndim == 2:
        if last_hidden.shape[0] == batch_size:
            return last_hidden.unsqueeze(1)
        if batch_size == 1:
            return last_hidden[-1:, :].unsqueeze(0)
        raise ValueError(
            f"2D last_hidden first dim {last_hidden.shape[0]} does not match batch_size={batch_size}"
        )

    if last_hidden.ndim == 3:
        if last_hidden.shape[0] != batch_size:
            raise ValueError(
                f"3D last_hidden batch dim {last_hidden.shape[0]} does not match batch_size={batch_size}"
            )
        return last_hidden[:, -1:, :]

    raise ValueError(f"last_hidden must be 1D, 2D, or 3D, got shape={tuple(last_hidden.shape)}")


def stop_decision_mask(stop_out: torch.Tensor) -> torch.Tensor:
    """Return a GPU-resident stop mask from probability or logit-style stop outputs.

    Existing Ming CFM code returns softmax probabilities. Native scheduler paths
    can also carry synthetic logits. This helper accepts either representation
    and avoids scalar ``.item()`` decisions.
    """
    if stop_out.shape[-1] < 2:
        raise ValueError(f"stop_out last dimension must be at least 2, got shape={tuple(stop_out.shape)}")

    rows = stop_out.reshape(-1, stop_out.shape[-1])[:, :2]
    sums = rows.sum(dim=-1)
    prob_like = (rows >= 0).all(dim=-1) & (rows <= 1).all(dim=-1) & torch.isclose(
        sums,
        torch.ones_like(sums),
        atol=1e-3,
    )
    prob_stop = rows[:, 1] > 0.5
    logit_stop = rows[:, 1] > rows[:, 0]
    return torch.where(prob_like, prob_stop, logit_stop)


def validate_compatible_audio_states(states: Sequence[MingTalkerRequestState]) -> tuple[float, float, float]:
    """Return shared (cfg, sigma, temperature) or raise if states cannot batch."""
    if not states:
        raise ValueError("at least one Ming talker state is required")

    first = states[0]
    key = (float(first.cfg), float(first.sigma), float(first.temperature))
    for state in states:
        if state.his_lat is None:
            raise RuntimeError(f"Ming talker state {state.req_id!r} has no latent history")
        state_key = (float(state.cfg), float(state.sigma), float(state.temperature))
        if state_key != key:
            raise ValueError("Ming talker audio states have incompatible sampling parameters")
    return key


def _randn_for_state(
    state: MingTalkerRequestState,
    shape: tuple[int, ...],
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Sample noise from the request-local generator when available."""
    generator = state.generator
    if generator is None:
        return torch.randn(shape, device=device, dtype=dtype)
    try:
        return torch.randn(shape, device=device, dtype=dtype, generator=generator)
    except RuntimeError as exc:
        raise RuntimeError(
            f"Ming talker RNG for request {state.req_id!r} is not compatible "
            f"with sampling on device {device}"
        ) from exc


def sample_request_local_noise(
    states: Sequence[MingTalkerRequestState],
    *,
    audio_generator,
    device: torch.device,
    dtype: torch.dtype,
    z_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return CFM initial noise and SDE noise sampled per request.

    The batch tensors keep the CFM call batched, while each row advances only
    that request's RNG. This keeps B>1 output independent of batch ordering.
    """
    patch_size = int(audio_generator.patch_size)
    steps = int(audio_generator._config.steps)

    randn_rows = [
        _randn_for_state(state, (1, patch_size, z_dim), device=device, dtype=dtype) for state in states
    ]
    sde_rows = [
        _randn_for_state(state, (steps, 1, patch_size, z_dim), device=device, dtype=dtype)
        for state in states
    ]
    return torch.cat(randn_rows, dim=0), torch.cat(sde_rows, dim=1)


def _audio_step_rows(name: str, tensor: torch.Tensor) -> int:
    if tensor.ndim == 0:
        return 0
    return int(tensor.shape[0])


def validate_audio_step_outputs(
    states: Sequence[MingTalkerRequestState],
    *,
    gen_lat: torch.Tensor,
    next_inputs_embeds: torch.Tensor,
    stop_out: torch.Tensor,
    expected_patch_size: int,
    expected_z_dim: int,
) -> None:
    """Validate CFM/Aggregator outputs before mutating request states."""
    batch_size = len(states)
    req_ids = [state.req_id for state in states]
    if stop_out.ndim != 2 or stop_out.shape[-1] < 2:
        raise RuntimeError(
            "Ming talker stop output shape mismatch: "
            f"shape={tuple(stop_out.shape)}, expected=({batch_size}, >=2), request_ids={req_ids}"
        )
    outputs = {
        "gen_lat": gen_lat,
        "next_inputs_embeds": next_inputs_embeds,
        "stop_out": stop_out,
    }
    for name, tensor in outputs.items():
        rows = _audio_step_rows(name, tensor)
        if rows != batch_size:
            raise RuntimeError(
                "Ming talker audio batch row mismatch: "
                f"output={name}, rows={rows}, batch_size={batch_size}, request_ids={req_ids}"
            )
    expected_gen_lat_shape = (batch_size, expected_patch_size, expected_z_dim)
    if gen_lat.ndim != 3 or tuple(gen_lat.shape) != expected_gen_lat_shape:
        raise RuntimeError(
            "Ming talker generated latent shape mismatch: "
            f"shape={tuple(gen_lat.shape)}, expected={expected_gen_lat_shape}, request_ids={req_ids}"
        )
    if next_inputs_embeds.ndim != 3 or next_inputs_embeds.shape[1] != 1:
        raise RuntimeError(
            "Ming talker feedback embedding shape mismatch: "
            f"shape={tuple(next_inputs_embeds.shape)}, expected=({batch_size}, 1, hidden), request_ids={req_ids}"
        )


def validate_updated_his_lat(
    states: Sequence[MingTalkerRequestState],
    updated_his_lat: torch.Tensor,
) -> None:
    """Validate updated latent history before assigning rows to states."""
    batch_size = len(states)
    rows = 0 if updated_his_lat.ndim == 0 else int(updated_his_lat.shape[0])
    if rows != batch_size:
        req_ids = [state.req_id for state in states]
        raise RuntimeError(
            "Ming talker latent history row mismatch: "
            f"rows={rows}, batch_size={batch_size}, request_ids={req_ids}"
        )


def batched_audio_step(
    *,
    states: Sequence[MingTalkerRequestState],
    last_hidden: torch.Tensor,
    audio_generator,
) -> MingTalkerAudioBatchStep:
    """Run one batched CFM/Aggregator step and update per-request states."""
    cfg, sigma, temperature = validate_compatible_audio_states(states)
    hidden = normalize_last_hidden_for_batch(last_hidden, len(states))
    his_lat = torch.cat([state.his_lat for state in states if state.his_lat is not None], dim=0)
    if his_lat.shape[0] != len(states):
        raise RuntimeError("Ming talker latent history batch assembly failed")

    randn_tensor, sde_rnd = sample_request_local_noise(
        states,
        audio_generator=audio_generator,
        device=last_hidden.device,
        dtype=last_hidden.dtype,
        z_dim=int(his_lat.shape[-1]),
    )
    gen_lat, next_inputs_embeds, stop_out = audio_generator.cfm_sample_step(
        hidden,
        his_lat,
        cfg=cfg,
        sigma=sigma,
        temperature=temperature,
        randn_tensor=randn_tensor,
        sde_rnd=sde_rnd,
    )
    validate_audio_step_outputs(
        states,
        gen_lat=gen_lat,
        next_inputs_embeds=next_inputs_embeds,
        stop_out=stop_out,
        expected_patch_size=int(audio_generator.patch_size),
        expected_z_dim=int(his_lat.shape[-1]),
    )
    updated_his_lat = audio_generator._update_his_lat(his_lat, gen_lat)
    validate_updated_his_lat(states, updated_his_lat)

    for idx, state in enumerate(states):
        state.his_lat = updated_his_lat[idx : idx + 1]
        state.all_latents.append(gen_lat[idx : idx + 1])
        state.next_inputs_embed = next_inputs_embeds[idx : idx + 1]
        state.step += 1

    return MingTalkerAudioBatchStep(
        gen_lat=gen_lat,
        next_inputs_embeds=next_inputs_embeds,
        stop_out=stop_out,
        stop_mask=stop_decision_mask(stop_out),
    )
