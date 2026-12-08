# HW3 - shared stuff for all 4 tasks (data, training loop, plots, models)
# task1..task4 scripts do "from common import *"

import json, math, os, random, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

matplotlib.use("Agg")   # scripts only save figures to files, they never open windows

CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)
# one color per model, the same in every figure (matplotlib's default first 4 colors,
# so they also match the learning curves)
MODEL_COLORS = {"MLP": "#1f77b4", "CNN": "#ff7f0e",
                "Hybrid (CNN stem only)": "#2ca02c", "Hybrid CNN + Mixer": "#d62728"}
FIG_DIR = "figures"
RES_DIR = "results"


def setup():
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(RES_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print("device:", torch.cuda.get_device_name(0))
    else:
        print("device: CPU  (no GPU! this will be very slow)")
    return device


def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def device_name(device):
    return torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"


def nice_time(sec):
    sec = int(sec)
    if sec < 60:
        return f"{sec}s"
    if sec < 3600:
        return f"{sec // 60}m{sec % 60:02d}s"
    return f"{sec // 3600}h{sec % 3600 // 60:02d}m"


# ---------------- data

def find_cifar_folder():
    # on kaggle you can add cifar-10 as an input dataset, then no download is needed.
    # we look for the folder "cifar-10-batches-py" anywhere in /kaggle/input
    for root, dirs, files in os.walk("/kaggle/input"):
        if "cifar-10-batches-py" in dirs:
            return root
    return None


def load_cifar10(device, root="./data", fake=False):
    if fake:
        # tiny random "dataset", just to check that the code runs
        g = torch.Generator().manual_seed(0)
        x_train = torch.rand(2000, 3, 32, 32, generator=g)
        y_train = torch.randint(0, 10, (2000,), generator=g)
        x_test = torch.rand(500, 3, 32, 32, generator=g)
        y_test = torch.randint(0, 10, (500,), generator=g)
    else:
        from torchvision.datasets import CIFAR10
        kaggle_root = find_cifar_folder()
        if kaggle_root:
            print("using cifar-10 from", kaggle_root)
            train = CIFAR10(kaggle_root, train=True, download=False)
            test = CIFAR10(kaggle_root, train=False, download=False)
        else:
            train = CIFAR10(root, train=True, download=True)
            test = CIFAR10(root, train=False, download=True)
        x_train = torch.tensor(train.data).permute(0, 3, 1, 2).float() / 255
        y_train = torch.tensor(train.targets)
        x_test = torch.tensor(test.data).permute(0, 3, 1, 2).float() / 255
        y_test = torch.tensor(test.targets)
    x_train = (x_train - MEAN) / STD
    x_test = (x_test - MEAN) / STD
    print(f"data: {len(x_train)} train, {len(x_test)} test images")
    # whole dataset lives on the gpu (~600MB), much faster than a DataLoader
    return x_train.to(device), y_train.to(device), x_test.to(device), y_test.to(device)


def denormalize(x):
    return (x.cpu() * STD + MEAN).clamp(0, 1)


def train_val_split(x, y, n_val=5000, seed=0):
    # 5000 train images are kept aside for validation, the test set is never used for choosing anything
    n_val = min(n_val, len(x) // 10)
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(x), generator=g).to(x.device)
    return x[perm[n_val:]], y[perm[n_val:]], x[perm[:n_val]], y[perm[:n_val]]


def kfold_indices(n, k, seed=0):
    g = torch.Generator().manual_seed(seed)
    folds = torch.randperm(n, generator=g).chunk(k)
    splits = []
    for i in range(k):
        tr = torch.cat([folds[j] for j in range(k) if j != i])
        splits.append((tr, folds[i]))
    return splits


def batches(x, y, batch_size, shuffle):
    idx = torch.randperm(len(x), device=x.device) if shuffle else torch.arange(len(x), device=x.device)
    for i in range(0, len(x), batch_size):
        b = idx[i:i + batch_size]
        yield x[b], y[b]


# ---------------- training

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def weight_norm(model):
    # L2 norm of all weight matrices / kernels (no biases, no batchnorm)
    total = 0.0
    for p in model.parameters():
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
    if return_preds:
        return total_loss / len(x), correct / len(x), torch.cat(preds).numpy()
    return total_loss / len(x), correct / len(x)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def fit(model, x_tr, y_tr, x_val, y_val, epochs, optimizer, scheduler=None, augment=None,
        batch_size=128, train_eval_size=None, verbose=True, tag=""):
    # trains the model, returns (history, weights from the epoch with the best val accuracy)
    # train_eval_size: measure train loss/acc again in eval mode on a fixed subset of the train data.
    # needed for dropout, otherwise the train loss is measured with dropout on and looks too bad
    device = x_tr.device
    hist = {k: [] for k in ["train_loss", "train_acc", "train_loss_running", "val_loss", "val_acc",
                            "epoch_time", "weight_norm"]}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        mem_before = torch.cuda.memory_allocated()
    best_acc, best_state = -1, None
    if train_eval_size:
        sub = torch.randperm(len(x_tr), device=device)[:train_eval_size]
    start = time.time()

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

        tr_loss, tr_acc = total_loss / len(x_tr), correct / len(x_tr)
        hist["train_loss_running"].append(tr_loss)
        if train_eval_size:
            tr_loss, tr_acc = evaluate(model, x_tr[sub], y_tr[sub])
        val_loss, val_acc = evaluate(model, x_val, y_val)
        hist["train_loss"].append(tr_loss)
        hist["train_acc"].append(tr_acc)
        hist["val_loss"].append(val_loss)
        hist["val_acc"].append(val_acc)
        hist["weight_norm"].append(weight_norm(model))
        star = ""
        if val_acc > best_acc:
            best_acc, star = val_acc, " *"
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        if verbose:
            spent = time.time() - start
            left = spent / (epoch + 1) * (epochs - epoch - 1)
            print(f"  {tag} | ep {epoch + 1:2d}/{epochs} | train loss {tr_loss:.3f} acc {tr_acc:.3f} | "
                  f"val loss {val_loss:.3f} acc {val_acc:.3f}{star} | {hist['epoch_time'][-1]:.1f}s/ep, "
                  f"~{nice_time(left)} left", flush=True)

    if device.type == "cuda":
        hist["peak_train_mem_mb"] = (torch.cuda.max_memory_allocated() - mem_before) / 2**20
    else:
        hist["peak_train_mem_mb"] = float("nan")
    if verbose:
        print(f"  {tag} done in {nice_time(time.time() - start)}, best val acc {best_acc:.4f}  (* = new best)",
              flush=True)
    return hist, best_state


@torch.no_grad()
def inference_ms_per_image(model, x, batch_size=1000):
    model.eval()
    model(x[:batch_size])  # warm up
    sync(x.device)
    t0 = time.time()
    for xb, _ in batches(x, x, batch_size, shuffle=False):
        model(xb)
    sync(x.device)
    return 1000 * (time.time() - t0) / len(x)


def banner(text):
    print("\n" + "=" * 70 + f"\n{text}\n" + "=" * 70, flush=True)


# ---------------- when does overfitting start?

def overfit_epoch_loss(val_loss, patience=3, delta=0.02):
    # rule 1: the epoch with the lowest val loss, but only if after it the val loss stays
    # more than 2% above that minimum for 3 epochs in a row. returns epoch number (from 1) or None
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
    # rule 2: first epoch where train acc is more than 10 points above val acc
    for e, (a, b) in enumerate(zip(train_acc, val_acc)):
        if a - b > threshold:
            return e + 1
    return None


# ---------------- plots and saving

def plot_history(histories, path, title="", vlines=None, colors=None):
    # vlines: {run name: epoch} -> dashed line at that epoch
    # colors: {run name: color}, so the same run has the same color in every figure
    keys = [("train_loss", "Train loss"), ("val_loss", "Validation loss"),
            ("train_acc", "Train accuracy"), ("val_acc", "Validation accuracy")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, (key, label) in zip(axes.flat, keys):
        for name, h in histories.items():
            c = colors.get(name) if colors else None
            line, = ax.plot(range(1, len(h[key]) + 1), h[key], label=name, color=c)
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


def plot_comparison(summary, path, colors=None):
    # one panel per metric, one colored bar per model, one legend for all panels (no text under the bars)
    # peak gpu memory only exists on a gpu, on cpu we show the memory of the parameters instead
    names = list(summary.keys())
    colors = colors or MODEL_COLORS
    cols = [colors.get(n, f"C{i}") for i, n in enumerate(names)]
    on_gpu = not any(math.isnan(summary[n]["peak_train_mem_mb"]) for n in names)
    metrics = [("test_acc", "Test accuracy", lambda v: f"{v:.3f}"),
               ("params", "Parameters (millions)", lambda v: f"{v:.2f}M"),
               ("sec_per_epoch", "Seconds per training epoch", lambda v: f"{v:.1f}"),
               ("inference_ms_per_image", "Inference time (ms per image)", lambda v: f"{v:.3f}")]
    if on_gpu:
        metrics.append(("peak_train_mem_mb", "Peak training GPU memory (MB)", lambda v: f"{v:,.0f}"))
    else:
        metrics.append(("param_memory_mb", "Parameter memory (MB, float32)", lambda v: f"{v:.1f}"))
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.6 * len(metrics), 3.6))
    for ax, (key, label, fmt) in zip(axes, metrics):
        vals = [summary[n][key] / (1e6 if key == "params" else 1) for n in names]
        bars = ax.bar(range(len(names)), vals, color=cols)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, fmt(v), ha="center", va="bottom", fontsize=8)
        ax.set_ylim(0, max(vals) * 1.15)
        ax.set_xticks([])
        ax.set_title(label, fontsize=10)
        ax.grid(alpha=0.3, axis="y")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in cols]
    fig.legend(handles, names, loc="lower center", ncol=len(names), frameon=False)
    fig.suptitle(f"Model comparison (timings measured on {'GPU' if on_gpu else 'CPU'})")
    fig.tight_layout(rect=[0, 0.08, 1, 1])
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
    # list of dicts -> csv + markdown table (easy to paste into the report)
    cols = list(rows[0].keys())
    fmt = lambda v: f"{v:.4f}" if isinstance(v, float) else str(v)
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


def get_args(**defaults):
    # every script: python taskX.py --epochs 20 --fake ...
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--fake", action="store_true", help="random tiny data, only to test the code")
    for name, value in defaults.items():
        if isinstance(value, bool):
            p.add_argument("--" + name, action="store_true")
        else:
            p.add_argument("--" + name, type=type(value), default=value)
    return p.parse_args()


# ---------------- models

class MLP(nn.Module):
    # image 32x32x3 -> flat vector of 3072 numbers -> hidden layers -> 10 classes
    def __init__(self, hidden=(1024, 512), dropout=0.0, n_classes=10):
        super().__init__()
        layers = [nn.Flatten()]
        d = 3 * 32 * 32
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

    def first_layer_weights(self):
        return self.net[1].weight   # (hidden_1, 3072)


def conv_bn(c_in, c_out, k=3):
    return nn.Sequential(nn.Conv2d(c_in, c_out, k, padding=k // 2, bias=False), nn.BatchNorm2d(c_out), nn.ReLU())


class CNN(nn.Module):
    # 4 conv layers + 2 fully connected = 6 layers. first conv is 5x5 (nicer to look at), the rest 3x3
    # image size: 32 -> 16 -> 8 -> 4
    def __init__(self, c=32, fc=256, dropout=0.0, n_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            conv_bn(3, c, 5), conv_bn(c, c), nn.MaxPool2d(2),
            conv_bn(c, 2 * c), nn.MaxPool2d(2),
            conv_bn(2 * c, 4 * c), nn.MaxPool2d(2))
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout), nn.Linear(4 * c * 4 * 4, fc), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(fc, n_classes))

    def forward(self, x):
        return self.classifier(self.features(x))

    def conv_layers(self):
        return [self.features[0], self.features[1], self.features[3], self.features[5]]


class LargeCNN(nn.Module):
    # bigger VGG-like CNN for task 2: 3 blocks of 2 convs + 3 fully connected layers (~5.9M params)
    # dropout p before the hidden FC layers and p/2 after each conv block
    def __init__(self, c=64, fc=1024, dropout=0.0, n_classes=10):
        super().__init__()

        def block(c_in, c_out):
            return [conv_bn(c_in, c_out), conv_bn(c_out, c_out), nn.MaxPool2d(2), nn.Dropout(dropout / 2)]

        self.features = nn.Sequential(*block(3, c), *block(c, 2 * c), *block(2 * c, 4 * c))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(4 * c * 4 * 4, fc), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(fc, fc // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(fc // 2, n_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


class MixerBlock(nn.Module):
    # MLP-Mixer block: token mixing = MLP across the positions (sees the whole image at once),
    # channel mixing = MLP across the features at each position
    def __init__(self, n_tokens, dim, token_hidden, channel_hidden, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.token_mlp = nn.Sequential(nn.Linear(n_tokens, token_hidden), nn.GELU(), nn.Dropout(dropout),
                                       nn.Linear(token_hidden, n_tokens))
        self.norm2 = nn.LayerNorm(dim)
        self.channel_mlp = nn.Sequential(nn.Linear(dim, channel_hidden), nn.GELU(), nn.Dropout(dropout),
                                         nn.Linear(channel_hidden, dim))

    def forward(self, x):                              # x: (batch, tokens, dim)
        y = self.norm1(x).transpose(1, 2)              # (batch, dim, tokens)
        x = x + self.token_mlp(y).transpose(1, 2)      # mix positions
        x = x + self.channel_mlp(self.norm2(x))        # mix channels
        return x


class HybridCNNMixer(nn.Module):
    # task 4: small CNN -> 8x8 grid of local features -> 64 "patch tokens" -> Mixer blocks -> avg -> 10 classes
    # n_blocks=0 = only the CNN part (ablation)
    def __init__(self, c=64, n_blocks=4, dropout=0.1, n_classes=10):
        super().__init__()
        dim = 2 * c
        self.stem = nn.Sequential(conv_bn(3, c, 5), conv_bn(c, c), nn.MaxPool2d(2),
                                  conv_bn(c, dim), nn.MaxPool2d(2))
        self.blocks = nn.Sequential(*[MixerBlock(64, dim, 128, 2 * dim, dropout) for _ in range(n_blocks)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, n_classes)

    def forward(self, x):
        f = self.stem(x)                       # (batch, dim, 8, 8)
        t = f.flatten(2).transpose(1, 2)       # (batch, 64, dim)
        t = self.blocks(t)
        return self.head(self.norm(t).mean(1))
