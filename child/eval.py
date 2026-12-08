"""Evaluation entry point: base OOD detectors with optional CHILD calibration.

Examples::

    # main result: OODD + CHILD on ISIC-4
    python -m child.eval --config configs/child.yaml --in_dataset ISIC2019

    # base detector only
    python -m child.eval --config configs/baseline.yaml --in_dataset ISIC2019
"""

import numpy as np
import torch
from scipy import stats

from child.config import load_config
from child.data import build_loader, get_dataset_dir, list_splits
from child.detectors import CACHED_SCORES, build_detector, load_cached_oodd, score_loader
from child.hitl import run_streaming_calibration
from child.metrics import (get_and_print_results, get_and_print_results_openood,
                           print_measures)
from child.models import load_trained_model
from child.utils import (get_preprocess, log_config, save_as_dataframe, setup_log,
                         setup_seed)
from child.visualize import plot_distribution


def evaluate_split(args, log, data_dir, preprocess, split_name=None, split_path=None):
    """Compute base OOD scores and features for one (split of a) benchmark."""
    if split_name:
        print(f"\nProcessing {split_name}...")
        log.info(f"Processing {split_name}...")
    else:
        print("\nProcessing traditional data structure...")
        log.info("Processing traditional data structure...")

    if args.score in CACHED_SCORES:
        in_score, in_feature, out_score, out_feature = load_cached_oodd(args, split_name)
    else:
        net = load_trained_model(args, log, split=split_name,
                                 checkpoint_root=args.checkpoint_root)
        base_path = split_path or data_dir
        detector = build_detector(args.score)

        context = {}
        if detector.requires_train_set:
            train_loader = build_loader(args, base_path, "train", preprocess)
            context = detector.prepare(args, net, train_loader, context)

        test_loader = build_loader(args, base_path, "test", preprocess)
        ood_loader = build_loader(args, base_path, "ood", preprocess)
        in_score, in_feature = score_loader(args, detector, net, test_loader, context)
        out_score, out_feature = score_loader(args, detector, net, ood_loader, context)

    log.debug(f"in scores: {stats.describe(in_score)}")
    log.debug(f"out scores: {stats.describe(out_score)}")

    if args.plots:
        plot_name = f"{split_name}_ood_data_original" if split_name else "tem_ood_data_name"
        plot_distribution(args, in_score, out_score, plot_name)

    return in_score, in_feature, out_score, out_feature


def main(argv=None):
    args = load_config(argv)
    setup_seed(args.seed)
    log = setup_log(args.log_directory)
    log.debug(f"#########{args.name}############")
    assert torch.cuda.is_available(), "a CUDA device is required"
    torch.cuda.set_device(args.gpu)
    log_config(args, log)

    preprocess = get_preprocess()
    data_dir = get_dataset_dir(args)

    split_names, split_paths = list_splits(data_dir)
    if split_names:
        print(f"Found {len(split_names)} splits: {split_names}")
        jobs = list(zip(split_names, split_paths))
        result_names = split_names
    else:
        print("No split directory found, using traditional data structure...")
        log.info("No split directory found, using traditional data structure...")
        jobs = [(None, None)]
        result_names = ["ood"]

    auroc_list, aupr_list, fpr_list = [], [], []
    for split_name, split_path in jobs:
        in_score, in_feature, out_score, out_feature = evaluate_split(
            args, log, data_dir, preprocess, split_name, split_path)

        if args.use_humun:
            in_score, out_score = run_streaming_calibration(
                args, in_score, in_feature, out_score, out_feature, log)

        if args.use_openood_metrics:
            get_and_print_results_openood(args, log, in_score, out_score,
                                          auroc_list, aupr_list, fpr_list)
        else:
            get_and_print_results(args, log, in_score, out_score,
                                  auroc_list, aupr_list, fpr_list)

        if args.plots:
            plot_name = f"{split_name}_ood_data_TTA" if split_name else "ood_data_TTA"
            plot_distribution(args, in_score, out_score, plot_name)

    log.debug("\n\nMean Test Results")
    print_measures(log, np.mean(auroc_list), np.mean(aupr_list), np.mean(fpr_list),
                   method_name=args.score)
    save_as_dataframe(args, result_names, fpr_list, auroc_list, aupr_list)


if __name__ == "__main__":
    main()
