"""Interface shared by all base OOD detectors."""

import numpy as np
import torch
from tqdm import tqdm


class Detector:
    """Base class of an OOD detector.

    A detector turns a batch of images into a scalar OOD score (larger = more
    in-distribution) and returns the L2-normalised feature used by CHILD's
    similarity search.
    """

    name = ""
    requires_train_set = False

    def prepare(self, args, net, train_loader, context):
        """Estimate detector statistics on the ID training set (optional)."""
        return context

    def score_batch(self, args, net, images, context, state):
        """Return ``(scores, features)`` for one batch of images."""
        raise NotImplementedError


def score_loader(args, detector, net, loader, context=None):
    """Run a detector over a loader.

    Returns:
        ``(scores, features)`` where ``scores`` follows the convention of the
        rest of the code base: smaller values indicate in-distribution samples
        (the negated detector confidence).
    """
    context = {} if context is None else context
    state = {}
    device = "cuda" if torch.cuda.is_available() else "cpu"

    all_scores, all_features = [], []
    with torch.no_grad():
        for images, _ in tqdm(loader, total=len(loader)):
            images = images.to(device)
            batch_scores, feature = detector.score_batch(args, net, images, context, state)
            all_scores.append(-batch_scores.data.cpu().numpy())
            all_features.append(feature.data.cpu().numpy())
    return np.concatenate(all_scores, axis=0), np.concatenate(all_features, axis=0)
