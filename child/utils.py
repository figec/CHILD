"""Small shared helpers: seeding, preprocessing, logging and result files."""

import logging
import os
import random
import re

import numpy as np
import pandas as pd
import torch
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def setup_seed(seed):
    """Seed python, numpy and torch RNGs."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def get_preprocess():
    """Evaluation preprocessing shared by all benchmarks."""
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def extract_acc(filename):
    """Parse the validation accuracy encoded in a checkpoint file name."""
    match = re.search(r"acc(\d+\.?\d*)", filename)
    return float(match.group(1)) if match else -1.0


def setup_log(log_directory):
    """Create a logger writing both to ``ood_eval_info.log`` and to stdout."""
    log = logging.getLogger("child")
    log.setLevel(logging.DEBUG)
    log.handlers.clear()

    formatter = logging.Formatter("%(asctime)s : %(message)s")
    file_handler = logging.FileHandler(os.path.join(log_directory, "ood_eval_info.log"), mode="w")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)

    log.addHandler(file_handler)
    log.addHandler(stream_handler)
    return log


def log_config(args, log):
    """Record the full run configuration."""
    for key, value in sorted(vars(args).items()):
        log.debug(f"{key}: {value}")


def save_as_dataframe(args, split_names, fpr_list, auroc_list, aupr_list):
    """Write the per-split and averaged metrics to ``<name>.csv``."""
    fpr_list = [float("{:.2f}".format(100 * fpr)) for fpr in fpr_list]
    auroc_list = [float("{:.2f}".format(100 * auroc)) for auroc in auroc_list]
    aupr_list = [float("{:.2f}".format(100 * aupr)) for aupr in aupr_list]

    data = {name: values for name, values in zip(split_names, zip(fpr_list, auroc_list, aupr_list))}
    data["AVG"] = [
        float("{:.2f}".format(np.mean(fpr_list))),
        float("{:.2f}".format(np.mean(auroc_list))),
        float("{:.2f}".format(np.mean(aupr_list))),
    ]

    df = pd.DataFrame.from_dict(data, orient="index", columns=["FPR95", "AUROC", "AUPR"])
    df.to_csv(os.path.join(args.log_directory, f"{args.name}.csv"))
