"""Training entry point for the ID classifiers (ResNet-50, cross-entropy).

Two augmentation recipes are used in the paper and differ only in the training
transforms and the default optimisation settings:

* ``general``    - Cutout; used for Skin-40, BreakHis and NCT-CRC.
* ``dermoscopy`` - vertical flips, ColorJitter and RandAugment instead of
  Cutout; used for ISIC-4.

Example::

    python -m child.train --dataset ISIC2019 --num-classes 4 --recipe dermoscopy
"""

import argparse
import json
import os
import time

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets, models, transforms
from tqdm import tqdm

from child.data import DATASET_DIRS, NUM_CLASSES
from child.utils import IMAGENET_MEAN, IMAGENET_STD

#: per-recipe default batch size and learning rate
RECIPE_DEFAULTS = {
    "general": {"batch_size": 64, "lr": 1e-3},
    "dermoscopy": {"batch_size": 128, "lr": 5e-4},
}

#: benchmarks that are evaluated over several ID/OOD splits
SPLIT_DATASETS = ("BreaKHis", "NCT_CRC")


class Cutout:
    """Randomly erase a square region of a tensor image."""

    def __init__(self, p=0.5, size_ratio=0.15, fill=0.0):
        self.p = p
        self.size_ratio = size_ratio
        self.fill = fill

    def __call__(self, img):
        if torch.rand(1) > self.p:
            return img

        _, height, width = img.shape
        size = int(min(height, width) * self.size_ratio)
        x = torch.randint(0, width - size + 1, (1,)).item()
        y = torch.randint(0, height - size + 1, (1,)).item()
        img[:, y:y + size, x:x + size] = self.fill
        return img


def build_transforms(recipe):
    """Training and validation transforms of a recipe."""
    train_ops = [
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomRotation(15),
        transforms.RandomHorizontalFlip(0.5),
    ]
    if recipe == "dermoscopy":
        train_ops += [
            transforms.RandomVerticalFlip(p=0.2),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            transforms.RandAugment(num_ops=2, magnitude=9, num_magnitude_bins=31),
        ]
    train_ops += [
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
    if recipe == "general":
        train_ops.append(Cutout(p=0.5, size_ratio=0.15, fill=0.0))

    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return transforms.Compose(train_ops), val_transform


def train_one_epoch(epoch, model, train_loader, criterion, optimizer, device, writer, args,
                    train_losses, train_accuracies, learning_rates, scheduler):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epochs} [Train]")
    for inputs, labels in pbar:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        if args.gradient_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        pbar.set_postfix(loss=loss.item())

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    print(f"Epoch {epoch + 1}/{args.epochs} - Train Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}")

    train_losses.append(epoch_loss)
    train_accuracies.append(epoch_acc)
    learning_rates.append(scheduler.get_last_lr()[0])
    writer.add_scalar("Train/Loss", epoch_loss, epoch)
    writer.add_scalar("Train/Accuracy", epoch_acc, epoch)


def validate(epoch, model, val_loader, criterion, device, writer, args,
             val_losses, val_accuracies):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    pbar = tqdm(val_loader, desc=f"Epoch {epoch + 1}/{args.epochs} [Val]")
    with torch.no_grad():
        for inputs, labels in pbar:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    print(f"Epoch {epoch + 1}/{args.epochs} - Val Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}")

    val_losses.append(epoch_loss)
    val_accuracies.append(epoch_acc)
    writer.add_scalar("Validation/Loss", epoch_loss, epoch)
    writer.add_scalar("Validation/Accuracy", epoch_acc, epoch)
    return epoch_acc


def _unique_path(directory, base_name, ext):
    """Path that does not exist yet, appending an index if necessary."""
    path = os.path.join(directory, base_name + ext)
    counter = 0
    while os.path.exists(path):
        counter += 1
        path = os.path.join(directory, f"{base_name}_{counter}{ext}")
    return path


def train_split(args, data_dir, split, train_transform, val_transform, device):
    """Train one split (or the single split of a non-split benchmark)."""
    save_dir = os.path.join(args.save_dir, split) if split else args.save_dir
    log_dir = os.path.join(args.log_dir, split) if split else args.log_dir
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    current_data_dir = os.path.join(data_dir, "split", split) if split else data_dir
    train_dataset = datasets.ImageFolder(os.path.join(current_data_dir, "train"),
                                         transform=train_transform)
    val_dataset = datasets.ImageFolder(os.path.join(current_data_dir, "test"),
                                       transform=val_transform)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size * 4, shuffle=False,
                            num_workers=args.num_workers)

    model = models.resnet50(pretrained=False)
    model.load_state_dict(torch.load(args.local_weight_path, map_location=device))
    model.fc = nn.Linear(model.fc.in_features, args.num_classes)
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    train_losses, train_accuracies = [], []
    val_losses, val_accuracies = [], []
    learning_rates = []
    writer = SummaryWriter(log_dir=log_dir)

    best_acc = 0.5
    patience_counter = 0
    for epoch in range(args.epochs):
        train_one_epoch(epoch, model, train_loader, criterion, optimizer, device, writer,
                        args, train_losses, train_accuracies, learning_rates, scheduler)
        val_acc = validate(epoch, model, val_loader, criterion, device, writer, args,
                           val_losses, val_accuracies)
        scheduler.step()

        if val_acc > best_acc + args.early_stopping_delta:
            best_acc = val_acc
            save_path = os.path.join(save_dir, f"best_resnet50_acc{best_acc:.4f}.pth")
            torch.save(model.state_dict(), save_path)
            print(f"Best model saved with val acc: {best_acc:.4f}")
            patience_counter = 0
        else:
            patience_counter += 1
            print(f"Early stopping counter: {patience_counter}/{args.early_stopping_patience}")

        current_lr = scheduler.get_last_lr()[0]
        print(f"Current learning rate: {current_lr:.6f}")
        writer.add_scalar("Training/Learning_Rate", current_lr, epoch)

        if patience_counter >= args.early_stopping_patience:
            print(f"Early stopping triggered after {epoch + 1} epochs")
            break

    print(f"Training finished for {split}.")

    with open(_unique_path(log_dir, "training_info", ".json"), "w") as handle:
        json.dump({
            "train_losses": train_losses,
            "train_accuracies": train_accuracies,
            "val_losses": val_losses,
            "val_accuracies": val_accuracies,
            "learning_rates": learning_rates,
        }, handle, indent=4)

    plt.figure(figsize=(15, 10))
    plt.subplot(2, 2, 1)
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.title("Loss vs. Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)

    plt.subplot(2, 2, 2)
    plt.plot(train_accuracies, label="Train Accuracy")
    plt.plot(val_accuracies, label="Val Accuracy")
    plt.title("Accuracy vs. Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)

    plt.subplot(2, 2, 3)
    plt.plot(learning_rates, label="Learning Rate")
    plt.title("Learning Rate vs. Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Learning Rate")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(_unique_path(log_dir, "training_plots", ".png"), dpi=300)
    plt.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train a ResNet-50 ID classifier",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--dataset", type=str, default="skin40", choices=sorted(NUM_CLASSES))
    parser.add_argument("--recipe", type=str, default="general",
                        choices=sorted(RECIPE_DEFAULTS),
                        help="augmentation recipe (see module docstring)")
    parser.add_argument("--num-classes", type=int, default=None,
                        help="number of ID classes (default: taken from the benchmark)")
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--local-weight-path", type=str,
                        default="checkpoints/resnet50-11ad3fa6.pth")
    parser.add_argument("--save-dir", type=str, default="trained_weights")
    parser.add_argument("--log-dir", type=str, default="training_logs")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="default: 64 for 'general', 128 for 'dermoscopy'")
    parser.add_argument("--lr", type=float, default=None,
                        help="default: 1e-3 for 'general', 5e-4 for 'dermoscopy'")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--gradient-clip", type=float, default=0.0)
    parser.add_argument("--early-stopping-patience", type=int, default=120)
    parser.add_argument("--early-stopping-delta", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--gpu", type=int, default=None)
    args = parser.parse_args(argv)

    defaults = RECIPE_DEFAULTS[args.recipe]
    if args.batch_size is None:
        args.batch_size = defaults["batch_size"]
    if args.lr is None:
        args.lr = defaults["lr"]
    if args.num_classes is None:
        args.num_classes = NUM_CLASSES[args.dataset]

    if args.gpu is not None and torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    data_dir = os.path.join(args.data_dir, DATASET_DIRS[args.dataset])
    splits = [""]
    if args.dataset in SPLIT_DATASETS:
        split_dir = os.path.join(data_dir, "split")
        if not os.path.exists(split_dir):
            raise ValueError(f"Split directory not found for {args.dataset} at {split_dir}")
        splits = sorted(d for d in os.listdir(split_dir)
                        if os.path.isdir(os.path.join(split_dir, d)) and d.startswith("split"))
        print(f"Found {len(splits)} splits for {args.dataset}: {splits}")

    run_dir = os.path.join("./result/classification", args.dataset,
                           time.strftime("%Y%m%d_%H%M", time.localtime()))
    os.makedirs(run_dir, exist_ok=True)
    args.save_dir = os.path.join(run_dir, args.save_dir)
    args.log_dir = os.path.join(run_dir, args.log_dir)

    train_transform, val_transform = build_transforms(args.recipe)
    for split in splits:
        print(f"\n=== Processing {split} for {args.dataset} ===")
        train_split(args, data_dir, split, train_transform, val_transform, device)

    print(f"\n=== All splits processed for {args.dataset} ===")


if __name__ == "__main__":
    main()
