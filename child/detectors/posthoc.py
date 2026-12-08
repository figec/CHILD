"""Post-hoc OOD detectors (no test-time adaptation)."""

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from child.data import get_num_classes
from child.detectors.base import Detector, score_loader


class MaxLogit(Detector):
    """Maximum logit."""

    name = "maxlogit"

    def score_batch(self, args, net, images, context, state):
        logit, feature = net.forward_with_features(images)
        return logit.max(1)[0], feature


class MSP(Detector):
    """Maximum softmax probability."""

    name = "msp"

    def score_batch(self, args, net, images, context, state):
        logit, feature = net.forward_with_features(images)
        return F.softmax(logit, dim=1).max(1)[0], feature


class Energy(Detector):
    """Energy score: ``T * logsumexp(logit / T)`` with ``T = 1``."""

    name = "energy"

    def score_batch(self, args, net, images, context, state):
        logit, feature = net.forward_with_features(images)
        return torch.logsumexp(logit, dim=1), feature


class LogitGap(Detector):
    """Gap between the maximum logit and the mean of the next ``N`` logits."""

    name = "logitGap"

    def score_batch(self, args, net, images, context, state):
        logit, feature = net.forward_with_features(images)
        n = int(args.logitGap_N_ratio * logit.shape[1])
        if n < 2:
            n = 2
        top = logit.sort(1, descending=True)[0]
        return logit.max(1)[0] - top[:, 1:n].mean(1), feature


class ReAct(Detector):
    """ReAct: clip the penultimate activations at a train-set percentile."""

    name = "react"
    requires_train_set = True

    def prepare(self, args, net, train_loader, context):
        features = []
        device = "cuda" if torch.cuda.is_available() else "cpu"
        net.eval()
        with torch.no_grad():
            for images, _ in tqdm(train_loader, desc="Calculating REACT threshold"):
                images = images.to(device)
                _, _, feature_react = net.forward_with_features_react(images)
                features.append(feature_react.cpu().numpy())
        all_features = np.concatenate(features, axis=0)
        context["threshold"] = np.percentile(all_features.flatten(), args.react_threshold)
        print(f"REACT threshold calculated as: {context['threshold']}")
        return context

    def score_batch(self, args, net, images, context, state):
        logit, feature, _ = net.forward_with_features_react(images, context["threshold"])
        return torch.logsumexp(logit, dim=1), feature


class ASH(Detector):
    """ASH-S: activation shaping before the classifier."""

    name = "ash-s"

    def score_batch(self, args, net, images, context, state):
        logit, feature = net.forward_with_features_ash(images, args.ash_percentile)
        return torch.logsumexp(logit, dim=1), feature


class CADRef(Detector):
    """CADRef: class-aware decoupled relative feature leveraging."""

    name = "CADRef"
    requires_train_set = True

    def prepare(self, args, net, train_loader, context):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        num_classes = get_num_classes(args.in_dataset)
        per_class = [[] for _ in range(num_classes)]

        with torch.no_grad():
            for images, _ in train_loader:
                images = images.to(device)
                logit, feature = net.forward_with_features(images)
                # class means follow the model's own predictions, not the labels
                predictions = logit.argmax(dim=1).cpu().numpy()
                feature_np = feature.cpu().numpy()
                for i, pred in enumerate(predictions):
                    per_class[pred].append(feature_np[i])

        dim = feature_np.shape[1]
        class_means = np.array([np.mean(f, axis=0) if len(f) > 0 else np.zeros(dim)
                                for f in per_class])
        context["class_means"] = torch.from_numpy(class_means).to(device)

        # mean energy of the training set, used to normalise the negative error
        train_scores, _ = score_loader(args, Energy(), net, train_loader)
        context["train_mean_logit"] = float(np.mean(-train_scores))
        print(f"训练集energy分数均值: {context['train_mean_logit']}")
        return context

    def score_batch(self, args, net, images, context, state):
        logit, feature, w_max = net.forward_with_features_CADRef(images)
        class_mean = context["class_means"][logit.argmax(dim=1)]

        diff = feature - class_mean
        same_sign = (torch.sign(feature) == torch.sign(w_max)).float()
        different_sign = 1 - same_sign

        positive_error = torch.sum(torch.abs(diff) * same_sign, dim=1)
        negative_error = torch.sum(torch.abs(diff) * different_sign, dim=1)

        feature_norm = torch.clamp(torch.norm(feature, p=1, dim=1), min=1e-8)
        positive_error = positive_error / feature_norm
        negative_error = negative_error / feature_norm

        positive_error = positive_error / torch.logsumexp(logit, dim=1)
        negative_error = negative_error / context["train_mean_logit"]

        return -(positive_error + negative_error), feature
