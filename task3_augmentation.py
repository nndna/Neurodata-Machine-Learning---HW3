"""Task 3: Data augmentation.

1. Implement random crop, rotation, zoom, horizontal flip and vertical flip, and show what each one does.
2. Retrain the Task 1 CNN with and without augmentation and compare test accuracy, learning curves,
   confusion matrices and per-class accuracy.
3. (Ablation) Train with each augmentation alone to see which ones help and which ones hurt.

The augmentations are applied on the fly: every epoch each training image gets a new random version,
so the network effectively sees many additional images instead of the same 45,000 again and again.
All five transformations are combined into one random affine transformation per image and applied on
the GPU with grid_sample, which is much faster than transforming PIL images one by one.
"""
import argparse
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

from common import (CLASSES, FIG_DIR, RES_DIR, setup, set_seed, load_cifar10, train_val_split, fit, evaluate,
                    plot_history, plot_confusions, save_json, save_table, load_json, denormalize)
from models import CNN


class RandomAugment(nn.Module):
    """Per-image random augmentation of a batch of shape (B, 3, 32, 32).

    crop:   random shift of up to 4 pixels (same as padding by 4 and taking a random 32x32 crop)
    rotate: random rotation in [-15, 15] degrees
    zoom:   random zoom factor in [0.9, 1.2] (above 1 zooms in, below 1 zooms out)
    hflip:  mirror left-right with probability 0.5
    vflip:  mirror upside-down with probability 0.5
    """

    def __init__(self, crop=False, rotate=False, zoom=False, hflip=False, vflip=False,
                 max_shift=4, max_deg=15, zoom_range=(0.9, 1.2)):
        super().__init__()
        self.crop, self.rotate, self.zoom, self.hflip, self.vflip = crop, rotate, zoom, hflip, vflip
        self.max_shift, self.max_deg, self.zoom_range = max_shift, max_deg, zoom_range

    def forward(self, x):
        B, dev = x.shape[0], x.device
        angle = torch.zeros(B, device=dev)
        scale = torch.ones(B, device=dev)
        tx = torch.zeros(B, device=dev)
        ty = torch.zeros(B, device=dev)
        sx = torch.ones(B, device=dev)
        sy = torch.ones(B, device=dev)
        if self.rotate:
            angle = (torch.rand(B, device=dev) * 2 - 1) * self.max_deg * math.pi / 180
        if self.zoom:
            scale = torch.empty(B, device=dev).uniform_(*self.zoom_range)
        if self.crop:
            # one pixel = 2/32 in the normalized coordinates used by affine_grid
            tx = torch.randint(-self.max_shift, self.max_shift + 1, (B,), device=dev) * 2 / 32
            ty = torch.randint(-self.max_shift, self.max_shift + 1, (B,), device=dev) * 2 / 32
        if self.hflip:
            sx = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0)
        if self.vflip:
            sy = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0)
        cos, sin = torch.cos(angle), torch.sin(angle)
        # matrix that maps each output pixel to the input location it is read from
        theta = torch.stack([
            torch.stack([cos * sx / scale, -sin * sy / scale, tx], 1),
            torch.stack([sin * sx / scale, cos * sy / scale, ty], 1)], 1)
        grid = F.affine_grid(theta, x.shape, align_corners=False)
        return F.grid_sample(x, grid, padding_mode="zeros", align_corners=False)


AUGS = {
    "Random crop": dict(crop=True),
    "Rotation": dict(rotate=True),
    "Zoom": dict(zoom=True),
    "Horizontal flip": dict(hflip=True),
    "Vertical flip": dict(vflip=True),
}
ALL = dict(crop=True, rotate=True, zoom=True, hflip=True, vflip=True)


def show_augmentations(x, y, path, n=6):
    """One row per transformation, three random draws for each of n images."""
    torch.manual_seed(1)
    idx = [int((y == c).nonzero()[0]) for c in range(n)]   # one image from each of the first n classes
    imgs = x[idx]
    rows = {"Original": imgs}
    for name, kw in AUGS.items():
        rows[name] = RandomAugment(**kw)(imgs)
    rows["All combined"] = RandomAugment(**ALL)(imgs)
    fig, axes = plt.subplots(len(rows), n, figsize=(n * 1.5, len(rows) * 1.55))
    for r, (name, batch) in enumerate(rows.items()):
        batch = denormalize(batch)
        for c in range(n):
            axes[r, c].imshow(batch[c].permute(1, 2, 0).numpy())
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(CLASSES[c], fontsize=9)
        axes[r, 0].set_ylabel(name, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_per_class(preds, y_true, path):
    fig, ax = plt.subplots(figsize=(11, 4))
    width = 0.8 / len(preds)
    for i, (name, p) in enumerate(preds.items()):
        acc = [(p[y_true == c] == c).mean() for c in range(10)]
        ax.bar(np.arange(10) + i * width, acc, width, label=name)
    ax.set_xticks(np.arange(10) + width * (len(preds) - 1) / 2, CLASSES)
    ax.set_ylabel("Test accuracy")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.set_title("Per-class test accuracy")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion_diff(y_true, pred_a, pred_b, path):
    """Confusion matrix with augmentation minus without (blue = more of that prediction, red = fewer)."""
    from sklearn.metrics import confusion_matrix
    d = (confusion_matrix(y_true, pred_b, labels=range(10), normalize="true")
         - confusion_matrix(y_true, pred_a, labels=range(10), normalize="true"))
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    m = np.abs(d).max()
    im = ax.imshow(d, cmap="RdBu", vmin=-m, vmax=m)
    for i in range(10):
        for j in range(10):
            ax.text(j, i, f"{d[i, j]:+.2f}", ha="center", va="center", fontsize=6.5)
    ax.set_xticks(range(10), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(10), CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix difference (with - without augmentation)")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--no-ablation", action="store_true", help="skip the single-augmentation runs")
    p.add_argument("--fake", action="store_true")
    args = p.parse_args()

    device = setup()
    x_train, y_train, x_test, y_test = load_cifar10(device, fake=args.fake)
    x_tr, y_tr, x_val, y_val = train_val_split(x_train, y_train)
    show_augmentations(x_test, y_test, f"{FIG_DIR}/task3_augmentation_examples.png")

    # use the best CNN configuration found in Task 1 if it exists
    t1 = load_json(f"{RES_DIR}/task1_summary.json")
    cfg = t1["CNN"]["best_config"] if t1 else {"c": 32, "lr": 1e-3}
    print("CNN config:", cfg)

    runs = {"No augmentation": None, "All augmentations": RandomAugment(**ALL)}
    if not args.no_ablation:
        runs.update({f"Only {k.lower()}": RandomAugment(**kw) for k, kw in AUGS.items()})

    histories, rows, preds = {}, [], {}
    for name, aug in runs.items():
        set_seed(0)
        model = CNN(c=cfg["c"]).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
        hist, best_state = fit(model, x_tr, y_tr, x_val, y_val, args.epochs, opt, sched, augment=aug,
                               batch_size=args.batch_size, tag=name)
        model.load_state_dict(best_state)
        _, test_acc, pred = evaluate(model, x_test, y_test, return_preds=True)
        histories[name], preds[name] = hist, pred
        rows.append({"run": name, "test_acc": test_acc, "best_val_acc": max(hist["val_acc"]),
                     "final_train_acc": hist["train_acc"][-1],
                     "final_gap_acc": hist["train_acc"][-1] - hist["val_acc"][-1],
                     "sec_per_epoch": float(np.mean(hist["epoch_time"]))})

    save_table(rows, f"{RES_DIR}/task3_summary")
    save_json(histories, f"{RES_DIR}/task3_histories.json")
    main_runs = ["No augmentation", "All augmentations"]
    plot_history({k: histories[k] for k in main_runs}, f"{FIG_DIR}/task3_curves.png",
                 "CNN with and without augmentation")
    y_true = y_test.cpu().numpy()
    plot_confusions(y_true, {f"{k} (test acc {r['test_acc']:.3f})": preds[k] for k, r in zip(runs, rows)
                             if k in main_runs}, f"{FIG_DIR}/task3_confusion.png")
    plot_confusion_diff(y_true, preds["No augmentation"], preds["All augmentations"],
                        f"{FIG_DIR}/task3_confusion_diff.png")
    plot_per_class({k: preds[k] for k in main_runs}, y_true, f"{FIG_DIR}/task3_per_class.png")

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.barh([r["run"] for r in rows], [r["test_acc"] for r in rows])
    for i, r in enumerate(rows):
        ax.text(r["test_acc"], i, f" {r['test_acc']:.4f}", va="center", fontsize=8)
    ax.set_xlabel("Test accuracy")
    ax.set_xlim(min(r["test_acc"] for r in rows) - 0.05, max(r["test_acc"] for r in rows) + 0.03)
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/task3_test_accuracy.png", dpi=150)
    plt.close(fig)
    print("Done.")


if __name__ == "__main__":
    main()
