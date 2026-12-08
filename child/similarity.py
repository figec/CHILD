"""Similarity search between test features and the physician-feedback caches."""

import numpy as np
import torch


def kth_largest_per_column(matrix, k):
    """Return the k-th largest element of every column of ``matrix``."""
    kth_values, _ = torch.kthvalue(matrix, matrix.size(0) - k + 1, dim=0)
    return kth_values.cpu().numpy()


def max_cosine_similarity(cache_features, query_features, k=1, batch_size=9000):
    """Top-k cosine similarity between two sets of L2-normalised features.

    Args:
        cache_features: ``(n, d)`` array of cached (physician-confirmed) features.
        query_features: ``(p, d)`` array of query features.
        k: rank of the similarity to return per query (``k=1`` is the maximum,
            which is what the paper uses).
        batch_size: number of queries processed at once.

    Returns:
        ``(p,)`` array with the k-th largest similarity of every query.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache_tensor = torch.tensor(cache_features, device=device)
    query_tensor = torch.tensor(query_features, device=device)

    num_queries = query_tensor.shape[0]
    num_batches = num_queries // batch_size + (num_queries % batch_size > 0)

    results = []
    for i in range(num_batches):
        start = i * batch_size
        end = min(start + batch_size, num_queries)
        similarities = cache_tensor @ query_tensor[start:end].T
        results.append(kth_largest_per_column(similarities, k))
    return np.concatenate(results, axis=0)
