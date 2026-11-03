"""Scripted friction probe (SPEC Section 2.1, step 2)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from scs.config import EnvConfig
from scs.envs.geometry import contact_point
from scs.envs.physics import BodyState, simulate


def run_probe(
    cfg: EnvConfig, mu: float, state: BodyState, u: np.ndarray
) -> tuple[BodyState, np.ndarray, list[BodyState]]:
    """Push along ``u`` at ~60 px/s for ``probe_push_steps``, then hold the pusher still.

    The pusher is stopped dead (velocity zeroed) when the coast starts, so the disk slides freely.
    Returns the state at the end of the probe, ``probe_true`` (the disk displacement along ``u``
    after each probe step, px) and the per-step states (for rendering).
    """
    start = state.disk_pos
    probe_true = np.empty(cfg.probe_len)
    trace = []
    for k in range(cfg.probe_len):
        if k < cfg.probe_push_steps:
            target = contact_point(state.disk_pos, u, cfg) + cfg.probe_lead * u
        else:
            if k == cfg.probe_push_steps:
                state = replace(state, pusher_vel=np.zeros(2))
            target = state.pusher_pos
        state = simulate(cfg, mu, state, target)
        probe_true[k] = float(np.dot(state.disk_pos - start, u))
        trace.append(state)
    return state, probe_true, trace
