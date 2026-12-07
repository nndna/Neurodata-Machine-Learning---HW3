"""Task 2: Overfitting analysis.

1. Train the Task 1 CNN (about 0.6M parameters) and a larger CNN (about 5.9M parameters) with the same
   settings and no regularization, and compare their learning curves.
2. Detect when overfitting begins with two computational rules (see common.py):
   - loss rule: epoch of minimum validation loss, confirmed when the validation loss then stays
     more than 2% above that minimum for 3 consecutive epochs;
   - gap rule: first epoch where train accuracy - validation accuracy > 10 percentage points.
3. Reduce overfitting of the large CNN with dropout and with weight decay, and compare.

All runs use SGD with momentum and a constant learning rate, so the only difference between runs is
the model size or the regularizer. With SGD, weight decay is exactly L2 regularization.
"""
import argparse

import numpy as np
import torch
import matplotlib.pyplot as plt

from common import (FIG_DIR, RES_DIR, setup, set_seed, load_cifar10, train_val_split, fit, evaluate, count_params,
                    overfit_epoch_loss, overfit_epoch_gap, plot_history, save_json, save_table)
from models import CNN, LargeCNN

RUNS = {
    # name: (model constructor, weight decay)
    "Small CNN (Task 1)": (lambda: CNN(c=32), 0.0),
    "Large CNN": (lambda: LargeCNN(), 0.0),
    "Large + dropout 0.3": (lambda: LargeCNN(dropout=0.3), 0.0),
    "Large + dropout 0.5": (lambda: LargeCNN(dropout=0.5), 0.0),
    "Large + weight decay 5e-4": (lambda: LargeCNN(), 5e-4),
    "Large + weight decay 2e-3": (lambda: LargeCNN(), 2e-3),
}


def plot_gap_and_norm(histories, path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for name, h in histories.items():
        ep = range(1, len(h["val_loss"]) + 1)
        axes[0].plot(ep, np.array(h["val_loss"]) - np.array(h["train_loss"]), label=name)
        axes[1].plot(ep, h["weight_norm"], label=name)
    axes[0].set_title("Generalization gap: validation loss - train loss")
    axes[1].set_title("L2 norm of all weights")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_weight_hist(models, path):
    """Distribution of the weights of the first fully connected layer of the large CNN."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, m in models.items():
        w = m.classifier[1].weight.detach().cpu().flatten().numpy()
        ax.hist(w, bins=200, histtype="step", density=True, label=f"{name} (std {w.std():.4f})")
    ax.set_xlim(-0.05, 0.05)
    ax.set_xlabel("Weight value")
    ax.set_title("Weights of the first fully connected layer")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--fake", action="store_true")
    args = p.parse_args()

    device = setup()
    x_train, y_train, x_test, y_test = load_cifar10(device, fake=args.fake)
    x_tr, y_tr, x_val, y_val = train_val_split(x_train, y_train)

    histories, rows, large_models = {}, [], {}
    for name, (make, wd) in RUNS.items():
        set_seed(0)
        model = make().to(device)
        opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=wd)
        # train_eval_size: train metrics are measured in eval mode (dropout off) so the gap is fair
        hist, best_state = fit(model, x_tr, y_tr, x_val, y_val, args.epochs, opt, batch_size=args.batch_size,
                               train_eval_size=10000, tag=name)
        _, test_acc_final = evaluate(model, x_test, y_test)
        if name in ["Large CNN", "Large + dropout 0.5", "Large + weight decay 2e-3"]:
            large_models[name] = model
        model_best = make().to(device)
        model_best.load_state_dict(best_state)
        _, test_acc_best = evaluate(model_best, x_test, y_test)
        e_loss = overfit_epoch_loss(hist["val_loss"])
        e_gap = overfit_epoch_gap(hist["train_acc"], hist["val_acc"])
        histories[name] = hist
        rows.append({
            "run": name,
            "params": count_params(model),
            "overfit_epoch_loss_rule": e_loss,
            "overfit_epoch_gap_rule": e_gap,
            "min_val_loss": min(hist["val_loss"]),
            "final_val_loss": hist["val_loss"][-1],
            "final_train_acc": hist["train_acc"][-1],
            "final_val_acc": hist["val_acc"][-1],
            "final_gap_acc": hist["train_acc"][-1] - hist["val_acc"][-1],
            "test_acc_final_epoch": test_acc_final,
            "test_acc_best_val_epoch": test_acc_best,
            "sec_per_epoch": float(np.mean(hist["epoch_time"])),
        })

    save_table(rows, f"{RES_DIR}/task2_summary")
    save_json(histories, f"{RES_DIR}/task2_histories.json")
    vlines = {r["run"]: r["overfit_epoch_loss_rule"] for r in rows}

    size_runs = ["Small CNN (Task 1)", "Large CNN"]
    plot_history({k: histories[k] for k in size_runs}, f"{FIG_DIR}/task2_size_effect.png",
                 "Effect of model size (dashed line = overfitting onset, loss rule)",
                 {k: vlines[k] for k in size_runs})
    reg_runs = [k for k in RUNS if k.startswith("Large")]
    plot_history({k: histories[k] for k in reg_runs}, f"{FIG_DIR}/task2_regularization.png",
                 "Large CNN: dropout vs weight decay (dashed line = overfitting onset, loss rule)",
                 {k: vlines[k] for k in reg_runs})
    plot_gap_and_norm(histories, f"{FIG_DIR}/task2_gap_and_weight_norm.png")
    plot_weight_hist(large_models, f"{FIG_DIR}/task2_weight_hist.png")
    print("Done.")


if __name__ == "__main__":
    main()
