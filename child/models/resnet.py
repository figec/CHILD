"""ResNet-50 backbone with feature access for the OOD detectors.

All experiments share an ImageNet-pretrained ResNet-50 fine-tuned on the ID
training set. ``ResNetWithFeatures`` exposes the penultimate (avg-pooled)
feature together with the logits, plus the feature transformations required by
ReAct, ASH-S and CADRef.
"""

import os

import numpy as np
import torch
from torchvision import models

from child.utils import extract_acc


def ash_s(x, percentile=65):
    """Activation shaping (ASH-S): prune the lowest activations and rescale."""
    assert x.dim() == 4
    assert 0 <= percentile <= 100
    b, c, h, w = x.shape

    s1 = x.sum(dim=[1, 2, 3])
    n = x.shape[1:].numel()
    k = n - int(np.round(n * percentile / 100.0))
    t = x.view((b, c * h * w))
    v, i = torch.topk(t, k, dim=1)
    t.zero_().scatter_(dim=1, index=i, src=v)

    s2 = x.sum(dim=[1, 2, 3])
    scale = s1 / s2
    return x * torch.exp(scale[:, None, None, None])


class ResNetWithFeatures(torch.nn.Module):
    """ResNet-50 wrapper returning logits and L2-normalised features."""

    def __init__(self, resnet_model):
        super().__init__()
        self.resnet = resnet_model

        self.conv1 = self.resnet.conv1
        self.bn1 = self.resnet.bn1
        self.relu = self.resnet.relu
        self.maxpool = self.resnet.maxpool
        self.layer1 = self.resnet.layer1
        self.layer2 = self.resnet.layer2
        self.layer3 = self.resnet.layer3
        self.layer4 = self.resnet.layer4
        self.avgpool = self.resnet.avgpool
        self.fc = self.resnet.fc

    def forward(self, x):
        """Plain forward pass returning only the logits."""
        return self.resnet(x)

    def _backbone(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return self.avgpool(x)

    def forward_with_features(self, x):
        """Return ``(logit, feature)``; the feature is L2-normalised."""
        feature = torch.flatten(self._backbone(x), 1)
        logit = self.fc(feature)
        feature = torch.nn.functional.normalize(feature, p=2, dim=1)
        return logit, feature

    def forward_with_features_react(self, x, threshold=1e10):
        """Return ``(logit_react, feature, feature_react)``.

        ``feature_react`` is the un-normalised activation clipped at
        ``threshold`` (ReAct); ``feature`` stays the un-clipped L2-normalised
        feature used by the similarity search.
        """
        feature = torch.flatten(self._backbone(x), 1)
        feature_react = torch.clamp(feature, max=threshold).clone()
        logit_react = self.fc(feature_react)
        feature = torch.nn.functional.normalize(feature, p=2, dim=1)
        return logit_react, feature, feature_react

    def forward_with_features_ash(self, x, percentile=65):
        """Return ``(logit_ash, feature)`` with activation shaping applied."""
        pooled = self._backbone(x)
        feature_ash = torch.flatten(ash_s(pooled.clone(), percentile=percentile), 1)
        feature = torch.flatten(pooled, 1)
        logit_ash = self.fc(feature_ash)
        feature = torch.nn.functional.normalize(feature, p=2, dim=1)
        return logit_ash, feature

    def forward_with_features_CADRef(self, x):
        """Return ``(logit, feature, w_max)`` where ``w_max`` is the classifier
        weight of the predicted class (required by CADRef)."""
        feature = torch.flatten(self._backbone(x), 1)
        logit = self.fc(feature)
        feature = torch.nn.functional.normalize(feature, p=2, dim=1)
        w_max = self.fc.weight[logit.argmax(dim=1)]
        return logit, feature, w_max


def load_trained_model(args, log, split=None, checkpoint_root="./result/classification"):
    """Load the best ID classifier of the selected benchmark.

    The checkpoint with the highest validation accuracy is selected from
    ``<checkpoint_root>/<in_dataset>/best/trained_weights[/<split>]``.
    """
    net = models.resnet50(pretrained=False)
    net.fc = torch.nn.Linear(net.fc.in_features, args.n_cls)

    ckpt_dir = os.path.join(checkpoint_root, args.in_dataset, "best", "trained_weights")
    if split is not None:
        ckpt_dir = os.path.join(ckpt_dir, split)
    if not os.path.isdir(ckpt_dir):
        log.error(f"Checkpoint directory {ckpt_dir} does not exist")
        raise FileNotFoundError(f"Checkpoint directory {ckpt_dir} does not exist")

    candidates = [f for f in os.listdir(ckpt_dir)
                  if f.endswith(".pth") and "best_resnet50" in f and "acc" in f]
    if not candidates:
        log.error(f"No suitable checkpoint found in {ckpt_dir}")
        raise FileNotFoundError(f"No suitable checkpoint found in {ckpt_dir}")

    best_name = max(candidates, key=extract_acc)
    best_path = os.path.join(ckpt_dir, best_name)
    net.load_state_dict(torch.load(best_path, map_location="cpu"))
    log.info(f"Loaded best checkpoint (acc={extract_acc(best_name):.4f}) from {best_path}")

    net = net.cuda().eval()
    return ResNetWithFeatures(net).cuda().eval()
