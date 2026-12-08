"""Otsu-style reference boundary for risk-aware sample selection.

The streaming detector keeps the OOD scores seen so far and estimates a
time-evolving reference boundary ``tau_t`` that separates the lower- and
higher-score regimes of the empirical score distribution. Following the paper,
``tau_t`` is obtained by maximising the between-class variance, which is
equivalent to minimising the weighted within-class variance implemented here.
"""

import numpy as np


def compute_os_variance(os, th):
    """Weighted within-class variance of ``os`` when split at threshold ``th``.

    Borrowed from OWTTT (ICCV 2023): https://github.com/Yushu-Li/OWTTT

    Args:
        os: 1-D array of OOD scores.
        th: candidate threshold separating the two groups.

    Returns:
        Weighted variance at the given threshold (``np.inf`` if one group is empty).
    """
    thresholded_os = np.zeros(os.shape)
    thresholded_os[os >= th] = 1

    nb_pixels = os.size
    nb_pixels1 = np.count_nonzero(thresholded_os)
    weight1 = nb_pixels1 / nb_pixels
    weight0 = 1 - weight1

    if weight1 == 0 or weight0 == 0:
        return np.inf

    val_pixels1 = os[thresholded_os == 1]
    val_pixels0 = os[thresholded_os == 0]

    var0 = np.var(val_pixels0) if len(val_pixels0) > 0 else 0
    var1 = np.var(val_pixels1) if len(val_pixels1) > 0 else 0

    return weight0 * var0 + weight1 * var1


def get_division_threshold(scores, num_candidates=100):
    """Estimate the reference boundary ``tau_t`` from the accumulated scores.

    The criterion is flat for every candidate that falls between two well
    separated score regimes; ties are resolved towards the smallest candidate
    threshold, as in the original implementation.

    Args:
        scores: sequence of accumulated OOD scores.
        num_candidates: number of candidate thresholds spanning the score range.

    Returns:
        The candidate threshold minimising the weighted within-class variance.
    """
    score_min = min(scores)
    score_max = max(scores)
    candidates = np.arange(score_min, score_max, (score_max - score_min) / num_candidates)
    criteria = [compute_os_variance(np.array(scores), th) for th in candidates]
    return candidates[int(np.argmin(criteria))]
