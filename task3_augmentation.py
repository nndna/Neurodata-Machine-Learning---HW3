# Task 3 - data augmentation
#
# 1. random crop, rotation, zoom, horizontal flip, vertical flip + pictures of what each one does
# 2. retrain the task 1 CNN with and without augmentation -> test acc, curves, confusion matrices, per class acc
# 3. extra: train with each augmentation alone to see which ones help and which hurt
#
# the augmentation happens on the fly: every epoch every train image gets a new random version, so the
# network sees "new" images all the time instead of the same 45k. all transformations are put into one
# random affine transform per image and done on the gpu with grid_sample (much faster than PIL one by one).
#
# main comparison = crop + rotation + zoom + horizontal flip. vertical flip is tested separately,
# because upside down cars/ships/horses never appear in cifar-10.
# run task 1 first (the CNN config comes from there)
#
# python task3_augmentation.py                 everything (8 trainings)
# python task3_augmentation.py --no_ablation   only with / without augmentation (2 trainings)

import math, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from common import *


class RandomAugment(nn.Module):
    # crop:   random shift up to 4 px (same as pad 4 + random 32x32 crop)
    # rotate: random angle in [-15, 15] degrees
    # zoom:   random scale in [0.9, 1.2] (>1 zoom in, <1 zoom out)
    # hflip / vflip: mirror with probability 0.5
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
            # 1 pixel = 2/32 in the [-1, 1] coordinates that affine_grid uses
            tx = torch.randint(-self.max_shift, self.max_shift + 1, (B,), device=dev) * 2 / 32
            ty = torch.randint(-self.max_shift, self.max_shift + 1, (B,), device=dev) * 2 / 32
        if self.hflip:
            sx = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0)
        if self.vflip:
            sy = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0)
        cos, sin = torch.cos(angle), torch.sin(angle)
        # for every output pixel: where in the input image do we read it from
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
MAIN = dict(crop=True, rotate=True, zoom=True, hflip=True)   # main comparison
ALL = dict(MAIN, vflip=True)
WITH_AUG = "Augmented (crop+rot+zoom+hflip)"


def show_augmentations(x, y, path, n=6):
    # one row per transformation, one image from each of the first 6 classes
    torch.manual_seed(1)
    idx = [int((y == c).nonzero()[0]) for c in range(n)]
    imgs = x[idx]
    rows = {"Original": imgs}
    for name, kw in AUGS.items():
        rows[name] = RandomAugment(**kw)(imgs)
    rows["Combined (main)"] = RandomAugment(**MAIN)(imgs)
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
    # confusion matrix with augmentation minus without (blue = more of this prediction, red = less)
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


def run_group(name):
    # color group of a run in the test accuracy chart
    if name == "No augmentation":
        return "baseline (no augmentation)", "C0"
    if name == WITH_AUG:
        return "main combination", "C1"
    if "vertical" in name:
        return "with vertical flip", "C3"
    return "one augmentation alone", "C2"


def plot_test_acc(rows, path):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    groups = [run_group(r["run"]) for r in rows]
    ax.barh([r["run"] for r in rows], [r["test_acc"] for r in rows], color=[c for _, c in groups])
    for i, r in enumerate(rows):
        ax.text(r["test_acc"], i, f" {r['test_acc']:.4f}", va="center", fontsize=8)
    ax.set_xlabel("Test accuracy")
    ax.set_xlim(min(r["test_acc"] for r in rows) - 0.05, max(r["test_acc"] for r in rows) + 0.03)
    ax.invert_yaxis()
    ax.grid(alpha=0.3, axis="x")
    seen = dict(groups)
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in seen.values()], list(seen.keys()),
              loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(args):
    t_start = time.time()
    device = setup()
    x_train, y_train, x_test, y_test = load_cifar10(device, fake=args.fake)
    x_tr, y_tr, x_val, y_val = train_val_split(x_train, y_train)
    show_augmentations(x_test, y_test, f"{FIG_DIR}/task3_augmentation_examples.png")

    t1 = load_json(f"{RES_DIR}/task1_summary.json")
    cfg = t1["CNN"]["best_config"] if t1 else {"c": 32, "lr": 1e-3}
    print("CNN config from task 1:", cfg)

    runs = {"No augmentation": None, WITH_AUG: RandomAugment(**MAIN)}
    if not args.no_ablation:
        for k, kw in AUGS.items():
            runs[f"Only {k.lower()}"] = RandomAugment(**kw)
        runs["All five incl. vertical flip"] = RandomAugment(**ALL)

    histories, rows, preds = {}, [], {}
    for i, (name, aug) in enumerate(runs.items()):
        banner(f"run {i + 1}/{len(runs)}: {name}, {args.epochs} epochs")
        set_seed(0)
        model = CNN(c=cfg["c"], dropout=cfg.get("dropout", 0.0)).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
        hist, best_state = fit(model, x_tr, y_tr, x_val, y_val, args.epochs, opt, sched, augment=aug,
                               batch_size=args.batch_size, tag=name)
        model.load_state_dict(best_state)
        _, test_acc, pred = evaluate(model, x_test, y_test, return_preds=True)
        print(f"{name}: TEST ACCURACY {test_acc:.4f}")
        histories[name], preds[name] = hist, pred
        rows.append({"run": name, "test_acc": test_acc, "best_val_acc": max(hist["val_acc"]),
                     "final_train_acc": hist["train_acc"][-1],
                     "final_gap_acc": hist["train_acc"][-1] - hist["val_acc"][-1],
                     "sec_per_epoch": float(np.mean(hist["epoch_time"]))})

    banner("saving tables and figures")
    save_table(rows, f"{RES_DIR}/task3_summary")
    save_json(histories, f"{RES_DIR}/task3_histories.json")
    main_runs = ["No augmentation", WITH_AUG]
    acc = {r["run"]: r["test_acc"] for r in rows}
    y_true = y_test.cpu().numpy()
    plot_history({k: histories[k] for k in main_runs}, f"{FIG_DIR}/task3_curves.png", "CNN with and without augmentation",
                 colors={"No augmentation": "C0", WITH_AUG: "C1"})
    plot_confusions(y_true, {f"{k} (test acc {acc[k]:.3f})": preds[k] for k in main_runs}, f"{FIG_DIR}/task3_confusion.png")
    plot_confusion_diff(y_true, preds["No augmentation"], preds[WITH_AUG], f"{FIG_DIR}/task3_confusion_diff.png")
    plot_per_class({k: preds[k] for k in main_runs}, y_true, f"{FIG_DIR}/task3_per_class.png")
    plot_test_acc(rows, f"{FIG_DIR}/task3_test_accuracy.png")
    print(f"task 3 done in {nice_time(time.time() - t_start)}")


if __name__ == "__main__":
    main(get_args(epochs=30, batch_size=128, no_ablation=False))
