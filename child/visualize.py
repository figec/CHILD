"""Diagnostic plots produced during evaluation.

These figures are written next to the metrics of each run: the score
distributions before/after calibration, the distribution of the samples
selected for physician review, and a t-SNE view of the selected samples.
"""

import os

import numpy as np
import seaborn as sns
from matplotlib import pyplot as plt

PALETTE = ["#A8BAE3", "#55AB83"]
PALETTE_ALL = ["#A8BAE3", "#55AB83", "#e3d1a8", "#ab557d", "#11231b"]


def _unique_path(log_directory, base_name):
    """Return a path that does not exist yet by appending an index."""
    full_path = os.path.join(log_directory, base_name)
    counter = 1
    while os.path.exists(full_path):
        full_path = os.path.join(log_directory, f"{base_name[:-4]}_{counter}.png")
        counter += 1
    return full_path


def plot_distribution(args, id_scores, ood_scores, out_dataset):
    """Kernel density of the ID and OOD scores."""
    sns.set(style="white", palette="muted")
    sns.displot({"ID": -1 * id_scores, "OOD": -1 * ood_scores},
                kind="kde", palette=PALETTE, fill=True, alpha=0.8)
    plt.savefig(os.path.join(args.log_directory, f"{args.score}_{out_dataset}.png"),
                bbox_inches="tight")


def plot_distribution_selected(args, in_scores, selected_scores, out_dataset):
    """Kernel density of a score population together with the selected samples."""
    sns.set(style="white", palette="muted")
    sns.displot({"IN": -1 * in_scores, "Selected": -1 * selected_scores},
                kind="kde", palette=PALETTE, fill=True, alpha=0.8)
    plt.savefig(_unique_path(args.log_directory, f"{args.score}_{out_dataset}.png"),
                bbox_inches="tight")


def plot_distribution_selected_all(args, in_scores, in_feature, ood_scores, ood_feature,
                                   selected_id_scores, selected_id_feature,
                                   selected_ood_scores, selected_ood_feature, out_dataset):
    """Joint distribution of all populations plus a t-SNE view of the selection."""
    sns.set(style="white", palette="muted")
    all_scores = np.concatenate([in_scores, ood_scores])
    sns.displot(
        {"ID": -1 * in_scores, "OOD": -1 * ood_scores,
         "Selected ID": -1 * selected_id_scores,
         "Selected OOD": -1 * selected_ood_scores,
         "All": -1 * all_scores},
        kind="kde", palette=PALETTE_ALL, fill=False, alpha=0.8, linewidth=2.5,
    )
    plt.savefig(_unique_path(args.log_directory, f"{args.score}_{out_dataset}.png"),
                bbox_inches="tight", dpi=300, format="png", pil_kwargs={"compress_level": 0})

    from sklearn.manifold import TSNE

    all_features = np.concatenate([in_feature, ood_feature,
                                   selected_id_feature, selected_ood_feature])
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=300)
    embedding = tsne.fit_transform(all_features)

    n_in, n_ood, n_sel_id = len(in_feature), len(ood_feature), len(selected_id_feature)
    tsne_in = embedding[:n_in]
    tsne_ood = embedding[n_in:n_in + n_ood]
    tsne_sel_id = embedding[n_in + n_ood:n_in + n_ood + n_sel_id]
    tsne_sel_ood = embedding[n_in + n_ood + n_sel_id:]

    fig, ax = plt.subplots(figsize=(12, 10))
    if len(tsne_in) > 0:
        ax.scatter(tsne_in[:, 0], tsne_in[:, 1], s=20, c="#A8BAE3", alpha=0.4, label="ID")
    if len(tsne_ood) > 0:
        ax.scatter(tsne_ood[:, 0], tsne_ood[:, 1], s=20, c="#55AB83", alpha=0.4, label="OOD")
    if len(tsne_sel_id) > 0:
        ax.scatter(tsne_sel_id[:, 0], tsne_sel_id[:, 1], s=100, c="#e3d1a8", alpha=1.0,
                   edgecolors="black", linewidths=1.5, label="Selected ID")
    if len(tsne_sel_ood) > 0:
        ax.scatter(tsne_sel_ood[:, 0], tsne_sel_ood[:, 1], s=100, c="#ab557d", alpha=1.0,
                   edgecolors="black", linewidths=1.5, label="Selected OOD")

    ax.legend(markerscale=1.5, fontsize=12)
    ax.set_title(f"t-SNE Visualization - {args.score} - {out_dataset}", fontsize=16)
    plt.savefig(_unique_path(args.log_directory, f"{args.score}_{out_dataset}_tsne.png"),
                bbox_inches="tight", dpi=300, format="png", pil_kwargs={"compress_level": 0})
    plt.close()
