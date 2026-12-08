"""Retrieval-based score calibration from physician feedback.

The features of physician-confirmed ID and OOD samples are stored in two
compact caches. For an incoming sample the maximum cosine similarity to each
cache gives a soft calibration term ``delta_t = S_ID - S_OOD``; when the
similarity is high enough, a gated hard-assignment term ``H_t`` makes the
adjustment decisive. No model parameter is updated.
"""

import numpy as np

from child.similarity import max_cosine_similarity


class FeedbackCaches:
    """Compact feature caches of physician-confirmed ID / OOD samples."""

    def __init__(self):
        self.id_features = []
        self.ood_features = []
        self.id_scores = []
        self.ood_scores = []
        self.count = 0

    def __len__(self):
        return self.count

    def sizes(self):
        """Number of cached ID and OOD samples."""
        return len(self.id_features), len(self.ood_features)


def _cache_similarity(features, feature, k):
    if not features:
        return 0.0
    return max_cosine_similarity(np.array(features), feature[np.newaxis, :], k)[0]


def calibrate_score(base_score, feature, caches, args):
    """Calibrate one sample.

    Returns:
        ``(calibrated_score, sim_id, sim_ood, hard_assignment)`` where the
        similarities and the hard assignment are returned for logging.
    """
    sim_id = _cache_similarity(caches.id_features, feature, args.K)
    sim_ood = _cache_similarity(caches.ood_features, feature, args.K)

    hard_assignment = 0
    if sim_id >= args.skip_threshold or sim_ood >= args.skip_threshold:
        hard_assignment = 1 if sim_id > sim_ood else -1

    calibrated = (base_score
                  + args.alpha * sim_id
                  - args.alpha * sim_ood
                  + args.alpha * args.hard_assign_alpha * hard_assignment)
    return calibrated, sim_id, sim_ood, hard_assignment


def _is_redundant(feature, caches, threshold):
    """True if ``feature`` is already highly similar to a cached sample."""
    for stored in caches.id_features:
        if np.dot(feature, stored) >= threshold:
            return True
    for stored in caches.ood_features:
        if np.dot(feature, stored) >= threshold:
            return True
    return False


def store_feedback(caches, feature, label, base_score, args, budget):
    """Store a physician-confirmed sample if the budget and filter allow it."""
    if caches.count >= budget:
        return False
    if _is_redundant(feature, caches, args.filter_threshold):
        return False

    if label == 1:
        caches.id_features.append(feature)
        caches.id_scores.append(-base_score)
    else:
        caches.ood_features.append(feature)
        caches.ood_scores.append(-base_score)
    caches.count += 1
    return True
