"""Streaming human-in-the-loop loop tying selection and calibration together."""

import numpy as np
from tqdm import tqdm

from child.hitl.calibration import FeedbackCaches, calibrate_score, store_feedback
from child.hitl.selection import select_samples
from child.visualize import (plot_distribution_selected, plot_distribution_selected_all)

#: number of samples arriving per streaming step
STREAM_BATCH_SIZE = 64

#: the selected samples are up-weighted in the distribution plots
PLOT_REPEAT = 5


def run_streaming_calibration(args, in_score, in_feature, out_score, out_feature, log):
    """Calibrate the OOD scores of a stream under a strict feedback budget.

    The ID and OOD samples are shuffled into a single unlabeled stream. For
    every arriving sample the score is first calibrated with the feedback
    collected so far (strictly causal, no information leakage), and only then
    the sample may be queried and added to the caches.

    Returns:
        ``(calibrated_in_score, calibrated_out_score)``.
    """
    caches = FeedbackCaches()

    features = np.concatenate([in_feature, out_feature], axis=0)
    scores = np.concatenate([in_score, out_score], axis=0)
    labels = np.concatenate([np.ones(in_feature.shape[0]), np.zeros(out_feature.shape[0])], axis=0)

    order = np.random.permutation(features.shape[0])
    features, labels, scores = features[order], labels[order], scores[order]

    budget = int(args.feedback_ratio * features.shape[0])
    num_batches = features.shape[0] // STREAM_BATCH_SIZE + (features.shape[0] % STREAM_BATCH_SIZE > 0)

    history = []          # accumulated scores H_t (larger = more ID)
    calibrated_batches = []

    for b in tqdm(range(num_batches), desc="Streaming calibration"):
        start = b * STREAM_BATCH_SIZE
        end = min(start + STREAM_BATCH_SIZE, features.shape[0])
        batch_features = features[start:end]
        batch_labels = labels[start:end]
        # larger values are more in-distribution
        batch_score = -scores[start:end]

        history.extend(batch_score.tolist())

        if len(history) > args.cold_num:
            mask = select_samples(args.select, batch_score, history,
                                  args.quantile, args.feedback_ratio)
            calibrated = np.copy(batch_score)

            for i in range(len(batch_score)):
                # 1) calibrate with the feedback available before this sample
                calibrated[i], _, _, _ = calibrate_score(
                    batch_score[i], batch_features[i], caches, args)
                # 2) only afterwards the sample may be queried
                if mask[i]:
                    store_feedback(caches, batch_features[i], batch_labels[i],
                                   batch_score[i], args, budget)

            batch_score = calibrated

        calibrated_batches.append(batch_score)

    all_calibrated = np.concatenate(calibrated_batches, axis=0)
    in_final = all_calibrated[labels == 1]
    out_final = all_calibrated[labels == 0]

    num_id, num_ood = caches.sizes()
    print(f"len of in scores: {in_final.shape}")
    print(f"len of out scores: {out_final.shape}")
    print(f"queue_id size: {num_id}")
    print(f"queue_ood size: {num_ood}")
    log.info(f"len of in scores: {in_final.shape}")
    log.info(f"len of out scores: {out_final.shape}")
    log.info(f"queue_id size: {num_id}")
    log.info(f"queue_ood size: {num_ood}")

    if args.plots:
        selected_id_scores = np.repeat(caches.id_scores, PLOT_REPEAT, axis=0)
        selected_ood_scores = np.repeat(caches.ood_scores, PLOT_REPEAT, axis=0)
        plot_distribution_selected(args, in_score, selected_id_scores, "挑选样本在ID")
        plot_distribution_selected(args, out_score, selected_ood_scores, "挑选样本在OOD")
        if num_id > 0 and num_ood > 0:
            plot_distribution_selected_all(
                args, in_score, in_feature, out_score, out_feature,
                selected_id_scores, caches.id_features,
                selected_ood_scores, caches.ood_features, "all_distributions")

    # the metric code negates the scores again
    return -in_final, -out_final
