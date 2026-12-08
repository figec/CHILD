"""Benchmark registry and ImageFolder data loading.

Expected layout under ``--root-dir`` (default ``data``)::

    SD198/                     Skin-40   : train/ test/ ood/
    ISIC2019/                  ISIC-4    : train/ test/ ood/
    NCT-CRC-HE-100K/           NCT-CRC   : split/splitN/{train,test,ood}
    BreaKHis_v1/               BreakHis  : split/splitN/{train,test,ood}
"""

import os

from torch.utils.data import DataLoader
from torchvision import datasets

# number of in-distribution classes per benchmark
NUM_CLASSES = {
    "skin40": 40,
    "ISIC2019": 4,
    "BreaKHis": 6,
    "NCT_CRC": 6,
}

DATASET_DIRS = {
    "skin40": "SD198",
    "ISIC2019": "ISIC2019",
    "BreaKHis": "BreaKHis_v1",
    "NCT_CRC": "NCT-CRC-HE-100K",
}


def get_num_classes(in_dataset):
    """Number of ID classes of a benchmark."""
    if in_dataset not in NUM_CLASSES:
        raise ValueError(f"Unsupported dataset: {in_dataset}")
    return NUM_CLASSES[in_dataset]


def get_dataset_dir(args):
    """Directory of the benchmark selected by ``args.in_dataset``."""
    if args.in_dataset not in DATASET_DIRS:
        raise ValueError(f"Unsupported dataset: {args.in_dataset}")
    return os.path.join(args.root_dir, DATASET_DIRS[args.in_dataset])


def list_splits(data_dir):
    """Return ``(split_names, split_paths)``; empty list for non-split benchmarks."""
    split_dir = os.path.join(data_dir, "split")
    if not os.path.isdir(split_dir):
        return [], []
    names = sorted(f for f in os.listdir(split_dir) if os.path.isdir(os.path.join(split_dir, f)))
    return names, [os.path.join(split_dir, name) for name in names]


def build_loader(args, base_path, split, preprocess, shuffle=False, batch_size=None):
    """Build an ImageFolder loader for ``<base_path>/<split>``."""
    dataset = datasets.ImageFolder(root=os.path.join(base_path, split), transform=preprocess)
    return DataLoader(
        dataset,
        batch_size=batch_size or args.batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        pin_memory=True,
    )
