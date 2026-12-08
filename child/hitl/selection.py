"""Risk-aware sample selection.

At every streaming step the accumulated OOD scores define an empirical
one-dimensional distribution. An Otsu reference boundary ``tau_t`` localises
the decision-uncertain region, and an asymmetric risk interval around it
decides which samples are worth a physician review. Because the critical
failure mode in clinical deployment is an OOD sample accepted as ID, the
default interval expands towards the ID side of the boundary.

The width term is ``Delta_t = Q_alpha(H_t) - min(H_t)`` and the released
implementation queries ``[tau_t, tau_t + 2 * Delta_t]``, which is the
parameterisation used for the results reported in the paper.
"""

import numpy as np

from child.otsu import get_division_threshold

#: interval selection strategies defined relative to the reference boundary
RISK_MODES = ("risk", "risk_two", "risk_left")

SELECT_CHOICES = RISK_MODES + ("random", "time")


def risk_interval(history, quantile, mode):
    """Return the ``(lower, upper)`` bounds of the risk query interval.

    With ``Delta_t = Q_alpha(H_t) - min(H_t)``, the strategies query
    ``[tau_t, tau_t + 2 * Delta_t]`` (``risk``), ``[tau_t - Delta_t, tau_t + Delta_t]``
    (``risk_two``) and ``[tau_t - 2 * Delta_t, tau_t]`` (``risk_left``).

    Args:
        history: accumulated OOD scores ``H_t`` (larger = more ID).
        quantile: quantile level ``alpha`` in percent, used for the width term.
        mode: ``risk`` (right/ID side), ``risk_two`` (symmetric) or
            ``risk_left`` (left/OOD side).
    """
    tau = get_division_threshold(history)
    quantile_value = np.percentile(np.sort(history), quantile)
    width = quantile_value - np.min(history)

    if mode == "risk":
        return tau, tau + 2 * width
    if mode == "risk_two":
        return tau - width, tau + width
    if mode == "risk_left":
        return tau - 2 * width, tau
    raise ValueError(f"Unknown risk mode: {mode}")


def select_samples(strategy, batch_score, history, quantile, feedback_ratio):
    """Boolean mask of the samples in ``batch_score`` to query for feedback."""
    if strategy in RISK_MODES:
        lower, upper = risk_interval(history, quantile, strategy)
        return (batch_score >= lower) & (batch_score <= upper)

    if strategy == "random":
        # independent random stream so that the global RNG state is untouched
        rng_state = np.random.get_state()
        np.random.seed(10)
        mask = np.random.rand(len(batch_score)) < 0.5
        np.random.set_state(rng_state)
        return mask

    if strategy == "time":
        # query every 1 / feedback_ratio-th sample
        return np.arange(len(batch_score)) % int(1 / feedback_ratio) == 0

    raise ValueError(f"Unknown selection strategy: {strategy}")
