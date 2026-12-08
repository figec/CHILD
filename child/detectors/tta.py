"""Test-time-adaptation OOD detectors."""

import torch
import torch.nn.functional as F

from child.detectors.base import Detector


class OnlineRTL(Detector):
    """Online RTL: fit a linear map from features to MSP scores on the fly.

    The regression is solved in closed form on the current and the previous
    batch, and the fitted vector is applied to the current batch.
    """

    name = "online_RTL"

    def score_batch(self, args, net, images, context, state):
        logit, feature = net.forward_with_features(images)
        base_scores = F.softmax(logit, dim=1).max(1)[0]

        prev_feature = state.get("prev_feature")
        prev_scores = state.get("prev_scores")
        if prev_feature is not None and prev_scores is not None:
            combined_features = torch.cat([prev_feature, feature], dim=0)
            combined_scores = torch.cat([prev_scores, base_scores], dim=0)
        else:
            combined_features = feature
            combined_scores = base_scores

        # closed-form least squares via the pseudo-inverse (numerically stable)
        xtx = combined_features.T @ combined_features
        xty = combined_features.T @ combined_scores
        w = torch.linalg.pinv(xtx) @ xty

        state["prev_feature"] = feature
        state["prev_scores"] = base_scores
        return feature @ w, feature
