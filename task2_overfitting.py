# Task 2 - overfitting
#
# 1. train the task 1 CNN and a bigger CNN (~5.9M params) with the same settings and no regularization
# 2. find when overfitting starts with 2 rules (functions in common.py):
#    - loss rule: epoch with the lowest val loss, counted only if after it the val loss stays >2% higher
#      for 3 epochs in a row
#    - gap rule: first epoch where train acc - val acc > 10 points
# 3. try to fix the big CNN with dropout and with weight decay
#
# all runs use plain SGD + momentum with a constant lr, so the only thing that changes between runs is
# the model size or the regularization. with SGD, weight decay = L2 regularization exactly.
# run task 1 first (the small CNN takes its width from there)

import time
import numpy as np
import torch
import matplotlib.pyplot as plt
from common import *

t1 = load_json(f"{RES_DIR}/task1_summary.json")
SMALL_C = t1["CNN"]["best_config"]["c"] if t1 else 32
SMALL = f"Small CNN (Task 1, c={SMALL_C})"

# name: (how to build the model, weight decay)
RUNS = {
    SMALL: (lambda: CNN(c=SMALL_C), 0.0),
    "Large CNN": (lambda: LargeCNN(), 0.0),
    "Large + dropout 0.3": (lambda: LargeCNN(dropout=0.3), 0.0),
    "Large + dropout 0.5": (lambda: LargeCNN(dropout=0.5), 0.0),
    "Large + weight decay 5e-4": (lambda: LargeCNN(), 5e-4),
    "Large + weight decay 2e-3": (lambda: LargeCNN(), 2e-3),
}

# one color per run, the same in all task 2 figures
RUN_COLORS = {name: f"C{i}" for i, name in enumerate(RUNS)}


def plot_gap_and_norm(histories, path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for name, h in histories.items():
        ep = range(1, len(h["val_loss"]) + 1)
        c = RUN_COLORS.get(name)
        axes[0].plot(ep, np.array(h["val_loss"]) - np.array(h["train_loss"]), label=name, color=c)
        axes[1].plot(ep, h["weight_norm"], label=name, color=c)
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
    # weights of the first fully connected layer of the big CNN
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, m in models.items():
        w = m.classifier[1].weight.detach().cpu().flatten().numpy()
        ax.hist(w, bins=200, histtype="step", density=True, label=f"{name} (std {w.std():.4f})",
                color=RUN_COLORS.get(name))
    ax.set_xlim(-0.05, 0.05)
    ax.set_xlabel("Weight value")
    ax.set_title("Weights of the first fully connected layer")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(args):
    t_start = time.time()
    device = setup()
    x_train, y_train, x_test, y_test = load_cifar10(device, fake=args.fake)
    x_tr, y_tr, x_val, y_val = train_val_split(x_train, y_train)

    histories, rows, large_models = {}, [], {}
    for i, (name, (make, wd)) in enumerate(RUNS.items()):
        banner(f"run {i + 1}/{len(RUNS)}: {name}, {args.epochs} epochs")
        set_seed(0)
        model = make().to(device)
        print(f"{count_params(model):,} parameters")
        opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=wd)
        # train acc/loss measured with dropout off (eval mode), otherwise the comparison is unfair
        hist, best_state = fit(model, x_tr, y_tr, x_val, y_val, args.epochs, opt, batch_size=args.batch_size,
                               train_eval_size=10000, tag=name)
        _, test_acc_final = evaluate(model, x_test, y_test)
        if name in ["Large CNN", "Large + dropout 0.5", "Large + weight decay 2e-3"]:
            large_models[name] = model
        best_model = make().to(device)
        best_model.load_state_dict(best_state)
        _, test_acc_best = evaluate(best_model, x_test, y_test)
        e_loss = overfit_epoch_loss(hist["val_loss"])
        e_gap = overfit_epoch_gap(hist["train_acc"], hist["val_acc"])
        print(f"overfitting starts at epoch {e_loss} (loss rule) / {e_gap} (gap rule), "
              f"test acc {test_acc_final:.4f} (last epoch), {test_acc_best:.4f} (best val epoch)")
        histories[name] = hist
        rows.append({"run": name, "params": count_params(model),
                     "overfit_epoch_loss_rule": e_loss, "overfit_epoch_gap_rule": e_gap,
                     "min_val_loss": min(hist["val_loss"]), "final_val_loss": hist["val_loss"][-1],
                     "final_train_acc": hist["train_acc"][-1], "final_val_acc": hist["val_acc"][-1],
                     "final_gap_acc": hist["train_acc"][-1] - hist["val_acc"][-1],
                     "test_acc_final_epoch": test_acc_final, "test_acc_best_val_epoch": test_acc_best,
                     "sec_per_epoch": float(np.mean(hist["epoch_time"]))})

    banner("saving tables and figures")
    save_table(rows, f"{RES_DIR}/task2_summary")
    save_json(histories, f"{RES_DIR}/task2_histories.json")
    vlines = {r["run"]: r["overfit_epoch_loss_rule"] for r in rows}
    size_runs = [SMALL, "Large CNN"]
    plot_history({k: histories[k] for k in size_runs}, f"{FIG_DIR}/task2_size_effect.png",
                 "Effect of model size (dashed line = overfitting onset, loss rule)", {k: vlines[k] for k in size_runs},
                 colors=RUN_COLORS)
    reg_runs = [k for k in RUNS if k.startswith("Large")]
    plot_history({k: histories[k] for k in reg_runs}, f"{FIG_DIR}/task2_regularization.png",
                 "Large CNN: dropout vs weight decay (dashed line = overfitting onset, loss rule)",
                 {k: vlines[k] for k in reg_runs}, colors=RUN_COLORS)
    plot_gap_and_norm(histories, f"{FIG_DIR}/task2_gap_and_weight_norm.png")
    plot_weight_hist(large_models, f"{FIG_DIR}/task2_weight_hist.png")
    print(f"task 2 done in {nice_time(time.time() - t_start)}")


if __name__ == "__main__":
    main(get_args(epochs=40, lr=0.01, batch_size=128))
