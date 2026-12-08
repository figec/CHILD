"""Build the OOD split of SD-198 (Skin-40 setting).

Skin-40 designates 40 SD-198 categories as ID classes (placed under
``<sd198_root>/train`` and ``<sd198_root>/test``). All remaining categories of
``<sd198_root>/images`` are copied to ``<sd198_root>/ood`` and therefore serve
as OOD data.

Usage:
    python tools/prepare_sd198_ood.py --sd198-root data/SD198
"""

import argparse
import os
import shutil


def parse_args():
    parser = argparse.ArgumentParser(description="Build the OOD split of SD-198 (Skin-40)")
    parser.add_argument("--sd198-root", type=str, default="data/SD198",
                        help="root directory of SD-198, containing images/ and train/")
    parser.add_argument("--images-dir", type=str, default=None,
                        help="directory with all SD-198 category folders "
                             "(default: <sd198-root>/images)")
    parser.add_argument("--train-dir", type=str, default=None,
                        help="directory with the ID category folders "
                             "(default: <sd198-root>/train)")
    parser.add_argument("--ood-dir", type=str, default=None,
                        help="target directory for OOD categories "
                             "(default: <sd198-root>/ood)")
    return parser.parse_args()


def main():
    args = parse_args()
    images_dir = args.images_dir or os.path.join(args.sd198_root, "images")
    train_dir = args.train_dir or os.path.join(args.sd198_root, "train")
    ood_dir = args.ood_dir or os.path.join(args.sd198_root, "ood")

    if not os.path.exists(images_dir):
        raise FileNotFoundError(f"源目录不存在: {images_dir}")
    if not os.path.exists(train_dir):
        raise FileNotFoundError(f"对比目录不存在: {train_dir}")

    os.makedirs(ood_dir, exist_ok=True)

    train_subdirs = {
        item for item in os.listdir(train_dir)
        if os.path.isdir(os.path.join(train_dir, item))
    }
    print(f"train 目录下有 {len(train_subdirs)} 个子目录")

    copied_count, same_count = 0, 0
    for item in os.listdir(images_dir):
        item_path = os.path.join(images_dir, item)
        if not os.path.isdir(item_path):
            continue
        if item not in train_subdirs:
            target_path = os.path.join(ood_dir, item)
            shutil.copytree(item_path, target_path)
            print(f"复制目录: {item} -> {target_path}")
            copied_count += 1
        else:
            print(f"跳过重复目录: {item}")
            same_count += 1

    print("\n复制完成!")
    print(f"总共处理了 {copied_count + same_count} 个子目录")
    print(f"复制了 {copied_count} 个子目录到 ood 目录")
    print(f"跳过了 {same_count} 个与 train 重复的子目录")


if __name__ == "__main__":
    main()
