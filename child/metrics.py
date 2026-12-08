"""OOD detection metrics (FPR95 / AUROC / AUPR) and result reporting."""

import numpy as np
import sklearn.metrics as sk


def print_measures(log, auroc, aupr, fpr, method_name="Ours", recall_level=0.95):
    """Log the three metrics in the layout used by the paper's tables."""
    if log is None:
        print("FPR{:d}:\t\t\t{:.2f}".format(int(100 * recall_level), 100 * fpr))
        print("AUROC: \t\t\t{:.2f}".format(100 * auroc))
        print("AUPR:  \t\t\t{:.2f}".format(100 * aupr))
    else:
        log.debug("\t\t\t\t" + method_name)
        log.debug("  FPR{:d} AUROC AUPR".format(int(100 * recall_level)))
        log.debug("& {:.2f} & {:.2f} & {:.2f}".format(100 * fpr, 100 * auroc, 100 * aupr))


def stable_cumsum(arr, rtol=1e-05, atol=1e-08):
    """Cumulative sum in float64 with a consistency check."""
    out = np.cumsum(arr, dtype=np.float64)
    expected = np.sum(arr, dtype=np.float64)
    if not np.allclose(out[-1], expected, rtol=rtol, atol=atol):
        raise RuntimeError("cumsum was found to be unstable: "
                           "its last element does not correspond to sum")
    return out


def fpr_and_fdr_at_recall(y_true, y_score, recall_level=0.95, pos_label=None):
    """False positive rate at a given recall level."""
    classes = np.unique(y_true)
    if (pos_label is None
            and not (np.array_equal(classes, [0, 1])
                     or np.array_equal(classes, [-1, 1])
                     or np.array_equal(classes, [0])
                     or np.array_equal(classes, [-1])
                     or np.array_equal(classes, [1]))):
        raise ValueError("Data is not binary and pos_label is not specified")
    elif pos_label is None:
        pos_label = 1.0

    y_true = (y_true == pos_label)

    desc_score_indices = np.argsort(y_score, kind="mergesort")[::-1]
    y_score = y_score[desc_score_indices]
    y_true = y_true[desc_score_indices]

    distinct_value_indices = np.where(np.diff(y_score))[0]
    threshold_idxs = np.r_[distinct_value_indices, y_true.size - 1]

    tps = stable_cumsum(y_true)[threshold_idxs]
    fps = 1 + threshold_idxs - tps

    recall = tps / tps[-1]

    last_ind = tps.searchsorted(tps[-1])
    sl = slice(last_ind, None, -1)
    recall, fps, tps = np.r_[recall[sl], 1], np.r_[fps[sl], 0], np.r_[tps[sl], 0]

    cutoff = np.argmin(np.abs(recall - recall_level))
    return fps[cutoff] / (np.sum(np.logical_not(y_true)))


def get_measures(_pos, _neg, recall_level=0.95):
    """Default convention: ID samples are the positive class."""
    pos = np.array(_pos[:]).reshape((-1, 1))
    neg = np.array(_neg[:]).reshape((-1, 1))
    examples = np.squeeze(np.vstack((pos, neg)))
    labels = np.zeros(len(examples), dtype=np.int32)
    labels[:len(pos)] += 1

    auroc = sk.roc_auc_score(labels, examples)
    aupr = sk.average_precision_score(labels, examples)
    fpr = fpr_and_fdr_at_recall(labels, examples, recall_level)
    return auroc, aupr, fpr


def get_measures_openood(_pos, _neg, recall_level=0.95):
    """OpenOOD convention: OOD samples are the positive class."""
    pos = np.array(_pos[:]).reshape((-1, 1))
    neg = np.array(_neg[:]).reshape((-1, 1))
    conf = np.squeeze(np.vstack((pos, neg)))

    ood_indicator = np.zeros(len(conf), dtype=np.int32)
    ood_indicator[len(pos):] = 1

    fpr_list, tpr_list, _ = sk.roc_curve(ood_indicator, -conf)
    fpr = fpr_list[np.argmax(tpr_list >= recall_level)]
    auroc = sk.auc(fpr_list, tpr_list)

    precision, recall, _ = sk.precision_recall_curve(ood_indicator, -conf)
    aupr = sk.auc(recall, precision)
    return auroc, aupr, fpr


def get_and_print_results(args, log, in_score, out_score, auroc_list, aupr_list, fpr_list):
    """Evaluate one (ID, OOD) score pair and append the metrics to the lists."""
    measures = get_measures(-in_score, -out_score)
    auroc, aupr, fpr = measures
    auroc_list.append(auroc)
    aupr_list.append(aupr)
    fpr_list.append(fpr)
    print(f"in score samples (random sampled): {in_score[:3]}, out score samples: {out_score[:3]}")
    print_measures(log, auroc, aupr, fpr, args.score)


def get_and_print_results_openood(args, log, in_score, out_score, auroc_list, aupr_list, fpr_list):
    """Same as :func:`get_and_print_results` with OpenOOD's metric convention."""
    measures = get_measures_openood(-in_score, -out_score)
    auroc, aupr, fpr = measures
    auroc_list.append(auroc)
    aupr_list.append(aupr)
    fpr_list.append(fpr)
    print(f"in score samples (random sampled): {in_score[:3]}, out score samples: {out_score[:3]}")
    print_measures(log, auroc, aupr, fpr, f"{args.score}_openood")
