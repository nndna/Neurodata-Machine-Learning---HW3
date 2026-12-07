"""Shared helpers for all tasks: data loading, training loop, evaluation and plots."""
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]
MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)
FIG_DIR = "figures"
RES_DIR = "results"


def setup():
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(RES_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    return device


def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------- data

def load_cifar10(device, root="./data", fake=False):
    """Returns normalized image tensors of shape (N, 3, 32, 32) and labels, already on the device.

    Keeping the whole dataset on the GPU (about 600 MB) makes training much faster than a DataLoader.
    fake=True returns small random data, only for checking that the code runs.
    """
    if fake:
        g = torch.Generator().manual_seed(0)
        x_train = torch.rand(2000, 3, 32, 32, generator=g)
        y_train = torch.randint(0, 10, (2000,), generator=g)
        x_test = torch.rand(500, 3, 32, 32, generator=g)
        y_test = torch.randint(0, 10, (500,), generator=g)
    else:
        from torchvision.datasets import CIFAR10
        train = CIFAR10(root, train=True, download=True)
        test = CIFAR10(root, train=False, download=True)
        x_train = torch.tensor(train.data).permute(0, 3, 1, 2).float() / 255
        y_train = torch.tensor(train.targets)
        x_test = torch.tensor(test.data).permute(0, 3, 1, 2).float() / 255
        y_test = torch.tensor(test.targets)
    x_train = (x_train - MEAN) / STD
    x_test = (x_test - MEAN) / STD
    return x_train.to(device), y_train.to(device), x_test.to(device), y_test.to(device)


def denormalize(x):
    return (x.cpu() * STD + MEAN).clamp(0, 1)


def train_val_split(x, y, n_val=5000, seed=0):
    """Holds out n_val training images as a validation set (the test set is never used for tuning)."""
    n_val = min(n_val, len(x) // 10)
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(x), generator=g).to(x.device)
    val, tr = perm[:n_val], perm[n_val:]
    return x[tr], y[tr], x[val], y[val]


def kfold_indices(n, k, seed=0):
    """Splits indices 0..n-1 into k folds and returns a list of (train_idx, val_idx)."""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g)
    folds = perm.chunk(k)
    splits = []
    for i in range(k):
        val = folds[i]
        tr = torch.cat([folds[j] for j in range(k) if j != i])
        splits.append((tr, val))
    return splits


def batches(x, y, batch_size, shuffle):
    if shuffle:
        idx = torch.randperm(len(x), device=x.device)
    else:
        idx = torch.arange(len(x), device=x.device)
    for i in range(0, len(x), batch_size):
        b = idx[i:i + batch_size]
        yield x[b], y[b]


# ---------------------------------------------------------------- training

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def weight_norm(model):
    """L2 norm of all weight matrices and kernels (biases and BatchNorm parameters excluded)."""
    total = 0.0
    for name, p in model.named_parameters():
        if p.dim() > 1:
            total += p.detach().pow(2).sum().item()
    return math.sqrt(total)


@torch.no_grad()
def evaluate(model, x, y, batch_size=1000, return_preds=False):
    model.eval()
    total_loss, correct, preds = 0.0, 0, []
    for xb, yb in batches(x, y, batch_size, shuffle=False):
        out = model(xb)
        total_loss += F.cross_entropy(out, yb, reduction="sum").item()
        p = out.argmax(1)
        correct += (p == yb).sum().item()
        if return_preds:
            preds.append(p.cpu())
    loss, acc = total_loss / len(x), correct / len(x)
    if return_preds:
        return loss, acc, torch.cat(preds).numpy()
    return loss, acc


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def fit(model, x_tr, y_tr, x_val, y_val, epochs, optimizer, scheduler=None, augment=None,
        batch_size=128, train_eval_size=None, verbose=True, tag=""):
    """Trains the model and returns (history, best_state).

    history holds per-epoch train/val loss and accuracy, epoch time, weight norm and peak GPU memory.
    best_state is a copy of the weights from the epoch with the highest validation accuracy.
    train_eval_size: if set, the train loss/accuracy are re-measured in eval mode on a fixed subset of
    the training data. This matters with dropout, because the running training loss is measured with
    dropout switched on and would look worse than it really is.
    """
    device = x_tr.device
    hist = {k: [] for k in ["train_loss", "train_acc", "train_loss_running", "val_loss", "val_acc",
                            "epoch_time", "weight_norm"]}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        mem_before = torch.cuda.memory_allocated()
    best_acc, best_state = -1, None
    if train_eval_size:
        sub = torch.randperm(len(x_tr), device=device)[:train_eval_size]
    for epoch in range(epochs):
        model.train()
        sync(device)
        t0 = time.time()
        total_loss, correct = 0.0, 0
        for xb, yb in batches(x_tr, y_tr, batch_size, shuffle=True):
            if augment is not None:
                xb = augment(xb)
            out = model(xb)
            loss = F.cross_entropy(out, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(xb)
            correct += (out.argmax(1) == yb).sum().item()
        sync(device)
        hist["epoch_time"].append(time.time() - t0)
        if scheduler is not None:
            scheduler.step()
        run_loss, run_acc = total_loss / len(x_tr), correct / len(x_tr)
        hist["train_loss_running"].append(run_loss)
        if train_eval_size:
            run_loss, run_acc = evaluate(model, x_tr[sub], y_tr[sub])
        hist["train_loss"].append(run_loss)
        hist["train_acc"].append(run_acc)
        val_loss, val_acc = evaluate(model, x_val, y_val)
        hist["val_loss"].append(val_loss)
        hist["val_acc"].append(val_acc)
        hist["weight_norm"].append(weight_norm(model))
        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if verbose:
            print(f"{tag} epoch {epoch + 1:3d}/{epochs} | train loss {run_loss:.3f} acc {run_acc:.3f} | "
                  f"val loss {val_loss:.3f} acc {val_acc:.3f} | {hist['epoch_time'][-1]:.1f}s")
    if device.type == "cuda":
        hist["peak_train_mem_mb"] = (torch.cuda.max_memory_allocated() - mem_before) / 2**20
    else:
        hist["peak_train_mem_mb"] = float("nan")
    return hist, best_state


@torch.no_grad()
def inference_ms_per_image(model, x, batch_size=1000):
    model.eval()
    model(x[:batch_size])  # warm-up
    sync(x.device)
    t0 = time.time()
    for xb, _ in batches(x, x, batch_size, shuffle=False):
        model(xb)
    sync(x.device)
    return 1000 * (time.time() - t0) / len(x)


# ---------------------------------------------------------------- overfitting

def overfit_epoch_loss(val_loss, patience=3, delta=0.02):
    """Overfitting starts at the epoch with the minimum validation loss, if after it the validation loss
    stays more than `delta` (relative) above that minimum for `patience` consecutive epochs.
    Returns a 1-indexed epoch, or None if this never happens."""
    best, best_ep, count = float("inf"), 0, 0
    for e, v in enumerate(val_loss):
        if v < best:
            best, best_ep, count = v, e, 0
        elif v > best * (1 + delta):
            count += 1
            if count >= patience:
                return best_ep + 1
        else:
            count = 0
    return None


def overfit_epoch_gap(train_acc, val_acc, threshold=0.10):
    """First epoch (1-indexed) where train accuracy exceeds validation accuracy by more than threshold."""
    for e, (a, b) in enumerate(zip(train_acc, val_acc)):
        if a - b > threshold:
            return e + 1
    return None


# ---------------------------------------------------------------- plots and saving

def plot_history(histories, path, title="", vlines=None):
    """histories: dict name -> history. vlines: optional dict name -> epoch to mark with a dashed line."""
    keys = [("train_loss", "Train loss"), ("val_loss", "Validation loss"),
            ("train_acc", "Train accuracy"), ("val_acc", "Validation accuracy")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, (key, label) in zip(axes.flat, keys):
        for name, h in histories.items():
            line, = ax.plot(range(1, len(h[key]) + 1), h[key], label=name)
            if vlines and vlines.get(name):
                ax.axvline(vlines[name], color=line.get_color(), linestyle="--")
        ax.set_title(label)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
    axes[0, 0].legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusions(y_true, preds_dict, path):
    """Plots one row-normalized confusion matrix per model."""
    n = len(preds_dict)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5.5))
    axes = np.atleast_1d(axes)
    for ax, (name, pred) in zip(axes, preds_dict.items()):
        cm = confusion_matrix(y_true, pred, labels=range(10), normalize="true")
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        for i in range(10):
            for j in range(10):
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > 0.5 else "black")
        ax.set_xticks(range(10), CLASSES, rotation=45, ha="right")
        ax.set_yticks(range(10), CLASSES)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(name)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def save_table(rows, path):
    """Saves a list of dicts as a CSV file and a Markdown table (easy to paste into the report)."""
    cols = list(rows[0].keys())

    def fmt(v):
        return f"{v:.4f}" if isinstance(v, float) else str(v)

    with open(path + ".csv", "w") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(fmt(r[c]).replace(",", ";") for c in cols) + "\n")
    with open(path + ".md", "w") as f:
        f.write("| " + " | ".join(cols) + " |\n")
        f.write("|" + "---|" * len(cols) + "\n")
        for r in rows:
            f.write("| " + " | ".join(fmt(r[c]) for c in cols) + " |\n")
    print(open(path + ".md").read())
