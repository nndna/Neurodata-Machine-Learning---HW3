"""Task 1: MLP vs CNN on CIFAR-10.

Steps
1. Hyperparameter search for each model with K-fold cross-validation on the 50,000 training images.
2. Retrain the best configuration of each model on 45,000 images (5,000 held out for validation).
3. Evaluate on the 10,000 test images and compare accuracy, parameters, training speed and memory.
4. Visualize the learned weights (MLP first-layer weights, CNN first-layer filters and feature maps).
"""
import argparse
import time

import numpy as np
import torch
import matplotlib.pyplot as plt

from common import (CLASSES, FIG_DIR, RES_DIR, setup, set_seed, load_cifar10, train_val_split, kfold_indices,
                    fit, evaluate, count_params, inference_ms_per_image, plot_history, plot_confusions,
                    save_json, save_table, denormalize)
from models import MLP, CNN

MLP_GRID = [dict(hidden=h, lr=lr, dropout=d)
            for h in [(512, 256), (1024, 512, 256)] for lr in [1e-3, 3e-4] for d in [0.0, 0.3]]
CNN_GRID = [dict(c=c, lr=lr) for c in [32, 64] for lr in [1e-3, 3e-4]]


def build(kind, cfg):
    if kind == "MLP":
        return MLP(hidden=tuple(cfg["hidden"]), dropout=cfg["dropout"])
    return CNN(c=cfg["c"])


def train_model(kind, cfg, x_tr, y_tr, x_val, y_val, epochs, batch_size, verbose, tag=""):
    model = build(kind, cfg).to(x_tr.device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    hist, best_state = fit(model, x_tr, y_tr, x_val, y_val, epochs, opt, sched,
                           batch_size=batch_size, verbose=verbose, tag=tag)
    return model, hist, best_state


def cross_validate(kind, grid, x, y, folds, epochs, batch_size):
    rows = []
    splits = kfold_indices(len(x), folds)
    for i, cfg in enumerate(grid):
        accs = []
        t0 = time.time()
        for k, (tr, va) in enumerate(splits):
            set_seed(k)
            tr, va = tr.to(x.device), va.to(x.device)
            _, hist, _ = train_model(kind, cfg, x[tr], y[tr], x[va], y[va], epochs, batch_size, verbose=False)
            accs.append(hist["val_acc"][-1])
        row = {"model": kind, "config_id": f"cfg {i + 1}", "config": str(cfg), "cv_mean_acc": float(np.mean(accs)),
               "cv_std_acc": float(np.std(accs)), "search_time_s": time.time() - t0}
        print(f"[{kind} {i + 1}/{len(grid)}] {cfg} -> CV acc {row['cv_mean_acc']:.4f} +- {row['cv_std_acc']:.4f}")
        rows.append(row)
    best = grid[int(np.argmax([r["cv_mean_acc"] for r in rows]))]
    return rows, best


def plot_cv(rows_mlp, rows_cnn, path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, rows, name in [(axes[0], rows_mlp, "MLP"), (axes[1], rows_cnn, "CNN")]:
        means = [r["cv_mean_acc"] for r in rows]
        stds = [r["cv_std_acc"] for r in rows]
        ax.bar(range(len(rows)), means, yerr=stds, capsize=3)
        ax.set_xticks(range(len(rows)), [f"cfg {i + 1}" for i in range(len(rows))])
        ax.set_ylabel("Cross-validation accuracy")
        ax.set_title(f"{name} hyperparameter search (spread = {max(means) - min(means):.3f})")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def show_mlp_weights(model, path, n=32):
    """Each first-layer neuron has one weight per input pixel and color, so its 3072 weights can be
    reshaped back into a 32x32x3 image that shows the 'template' the neuron responds to."""
    W = model.first_layer_weights().detach().cpu()
    idx = W.norm(dim=1).argsort(descending=True)[:n]   # neurons with the strongest weights
    fig, axes = plt.subplots(4, n // 4, figsize=(n // 4 * 1.3, 4 * 1.4))
    for ax, i in zip(axes.flat, idx):
        w = W[i].view(3, 32, 32)
        w = (w - w.min()) / (w.max() - w.min())
        ax.imshow(w.permute(1, 2, 0).numpy())
        ax.axis("off")
    fig.suptitle("MLP: first hidden layer weights reshaped to 32x32x3")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def show_cnn_filters(model, path):
    W = model.features[0][0].weight.detach().cpu()     # (c, 3, 5, 5)
    n = W.shape[0]
    cols = 8
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.1, rows * 1.1))
    for ax in axes.flat:
        ax.axis("off")
    for ax, w in zip(axes.flat, W):
        w = (w - w.min()) / (w.max() - w.min())
        ax.imshow(w.permute(1, 2, 0).numpy(), interpolation="nearest")
    fig.suptitle("CNN: first convolutional layer filters (5x5x3)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def show_cnn_feature_maps(model, image, path, n_maps=8):
    """Shows the activations of the four conv layers for one test image."""
    model.eval()
    acts = []
    hooks = [layer.register_forward_hook(lambda m, i, o: acts.append(o[0].cpu())) for layer in model.conv_layers()]
    model(image.unsqueeze(0))
    for h in hooks:
        h.remove()
    fig, axes = plt.subplots(len(acts), n_maps + 1, figsize=((n_maps + 1) * 1.2, len(acts) * 1.3))
    for r, a in enumerate(acts):
        axes[r, 0].imshow(denormalize(image.unsqueeze(0))[0].permute(1, 2, 0).numpy())
        axes[r, 0].set_title("input" if r == 0 else "", fontsize=8)
        strongest = a.mean(dim=(1, 2)).argsort(descending=True)[:n_maps]
        for c, ch in enumerate(strongest):
            axes[r, c + 1].imshow(a[ch].numpy(), cmap="viridis")
        axes[r, 1].set_title(f"conv{r + 1}: {a.shape[1]}x{a.shape[2]}", fontsize=8, loc="left")
        for ax in axes[r]:
            ax.axis("off")
    fig.suptitle("CNN feature maps (most active channels of each conv layer)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_comparison(summary, path):
    names = list(summary.keys())
    metrics = [("test_acc", "Test accuracy"), ("params", "Parameters"),
               ("sec_per_epoch", "Seconds per epoch"), ("peak_train_mem_mb", "Peak training GPU memory (MB)")]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
    for ax, (key, label) in zip(axes, metrics):
        vals = [summary[n][key] for n in names]
        ax.bar(names, vals)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:,.3f}" if v < 100 else f"{v:,.0f}", ha="center", va="bottom", fontsize=8)
        ax.set_title(label)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--folds", type=int, default=3)
    p.add_argument("--epochs-cv", type=int, default=10)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--fake", action="store_true", help="random data, only to test that the code runs")
    args = p.parse_args()

    device = setup()
    set_seed(0)
    x_train, y_train, x_test, y_test = load_cifar10(device, fake=args.fake)

    # 1. Hyperparameter search with K-fold cross-validation
    rows_mlp, best_mlp = cross_validate("MLP", MLP_GRID, x_train, y_train, args.folds, args.epochs_cv, args.batch_size)
    rows_cnn, best_cnn = cross_validate("CNN", CNN_GRID, x_train, y_train, args.folds, args.epochs_cv, args.batch_size)
    save_table(rows_mlp + rows_cnn, f"{RES_DIR}/task1_cv_search")
    plot_cv(rows_mlp, rows_cnn, f"{FIG_DIR}/task1_cv_search.png")

    # 2-3. Retrain the best configuration of each model and evaluate on the test set
    x_tr, y_tr, x_val, y_val = train_val_split(x_train, y_train)
    summary, histories, models, preds = {}, {}, {}, {}
    for kind, cfg in [("MLP", best_mlp), ("CNN", best_cnn)]:
        set_seed(0)
        model, hist, best_state = train_model(kind, cfg, x_tr, y_tr, x_val, y_val, args.epochs,
                                              args.batch_size, verbose=True, tag=kind)
        model.load_state_dict(best_state)
        test_loss, test_acc, pred = evaluate(model, x_test, y_test, return_preds=True)
        n_params = count_params(model)
        cv_rows = rows_mlp if kind == "MLP" else rows_cnn
        summary[kind] = {
            "best_config": cfg,
            "test_acc": test_acc,
            "test_loss": test_loss,
            "params": n_params,
            "param_memory_mb": n_params * 4 / 2**20,
            "peak_train_mem_mb": hist["peak_train_mem_mb"],
            "sec_per_epoch": float(np.mean(hist["epoch_time"])),
            "inference_ms_per_image": inference_ms_per_image(model, x_test),
            "best_val_epoch": int(np.argmax(hist["val_acc"]) + 1),
            "n_configs_searched": len(cv_rows),
            "total_search_time_s": sum(r["search_time_s"] for r in cv_rows),
        }
        histories[kind], models[kind], preds[kind] = hist, model, pred
        print(kind, summary[kind])

    save_json(summary, f"{RES_DIR}/task1_summary.json")
    save_json(histories, f"{RES_DIR}/task1_histories.json")
    plot_history(histories, f"{FIG_DIR}/task1_curves.png", "MLP vs CNN (best configurations)")
    plot_comparison(summary, f"{FIG_DIR}/task1_comparison.png")
    plot_confusions(y_test.cpu().numpy(), {f"MLP (test acc {summary['MLP']['test_acc']:.3f})": preds["MLP"],
                                           f"CNN (test acc {summary['CNN']['test_acc']:.3f})": preds["CNN"]},
                    f"{FIG_DIR}/task1_confusion.png")

    # 4. Interpretability: visualize the optimized weights
    show_mlp_weights(models["MLP"], f"{FIG_DIR}/task1_mlp_weights.png")
    show_cnn_filters(models["CNN"], f"{FIG_DIR}/task1_cnn_filters.png")
    show_cnn_feature_maps(models["CNN"], x_test[0], f"{FIG_DIR}/task1_cnn_feature_maps.png")
    print("Done. Figures are in", FIG_DIR, "and tables in", RES_DIR)


if __name__ == "__main__":
    main()
