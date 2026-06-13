from __future__ import annotations

import logging

LOGGER = logging.getLogger(__name__)


def _clip_unit_interval(value: float, label: str) -> float:
    clipped = min(max(value, 0.0), 1.0)
    if clipped != value:
        LOGGER.warning("%s clipped from %.5f to %.5f", label, value, clipped)
    return clipped


def compute_instantaneous_trust(
    S_i: float,
    A_i: float,
    C_i: float,
    alpha: float,
    beta: float,
    gamma: float,
) -> float:
    """
    S_i: transmission success rate [0,1] — higher is better
    A_i: anomaly indicator score [0,1] — higher means MORE anomalous
    C_i: crypto verification failure rate [0,1] — higher means more failures
    """
    assert abs(alpha + beta + gamma - 1.0) < 1e-6
    S_i = _clip_unit_interval(S_i, "S_i")
    A_i = _clip_unit_interval(A_i, "A_i")
    C_i = _clip_unit_interval(C_i, "C_i")
    trust = alpha * S_i + beta * (1 - A_i) + gamma * (1 - C_i)
    return _clip_unit_interval(trust, "trust")


def update_smoothed_trust(T_prev: float, T_instant: float, lambda_smooth: float) -> float:
    assert 0.0 < lambda_smooth <= 1.0
    T_prev = _clip_unit_interval(T_prev, "T_prev")
    T_instant = _clip_unit_interval(T_instant, "T_instant")
    trust = (1 - lambda_smooth) * T_prev + lambda_smooth * T_instant
    return _clip_unit_interval(trust, "smoothed_trust")


def count_oscillations(values: list[float]) -> int:
    if len(values) < 3:
        return 0
    deltas = []
    for previous, current in zip(values, values[1:]):
        delta = current - previous
        if abs(delta) > 1e-9:
            deltas.append(1 if delta > 0 else -1)
    if len(deltas) < 2:
        return 0
    return sum(1 for previous, current in zip(deltas, deltas[1:]) if previous != current)
