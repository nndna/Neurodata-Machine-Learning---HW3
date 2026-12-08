# redraws the bar charts and the task 2 figures from the saved results, no training needed
# (colored bars + one legend instead of text under the bars, same colors for the same run everywhere)
#
# needs the results/ folder from the runs: task1_summary.json, task2_histories.json,
# task3_summary.csv, task4_summary.csv (or .json). overwrites the png files in figures/.
#
# python replot_figures.py    (or paste the whole file into a notebook cell)

import csv, json, math, os
import numpy as np
import matplotlib.pyplot as plt

RES, FIG = "results", "figures"
MODEL_COLORS = {"MLP": "#1f77b4", "CNN": "#ff7f0e",
                "Hybrid (CNN stem only)": "#2ca02c", "Hybrid CNN + Mixer": "#d62728"}


def read_csv(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            for k, v in r.items():
                try:
                    r[k] = float(v)
                except (TypeError, ValueError):
                    pass
            rows.append(r)
    return rows


def plot_comparison(summary, path, colors=MODEL_COLORS):
    names = list(summary.keys())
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


def plot_history(histories, path, title="", vlines=None, colors=None):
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


def overfit_epoch_loss(val_loss, patience=3, delta=0.02):
    # same rule as in common.py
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


# ---- task 1 and task 4: comparison bar charts
t1 = json.load(open(f"{RES}/task1_summary.json"))
plot_comparison(t1, f"{FIG}/task1_comparison.png")

if os.path.exists(f"{RES}/task4_summary.json"):
    t4 = json.load(open(f"{RES}/task4_summary.json"))
else:
    t4 = {r["model"]: r for r in read_csv(f"{RES}/task4_summary.csv")}
plot_comparison(t4, f"{FIG}/task4_comparison.png")

# ---- task 3: test accuracy of every run, colored by group
rows = read_csv(f"{RES}/task3_summary.csv")
WITH_AUG = "Augmented (crop+rot+zoom+hflip)"


def run_group(name):
    if name == "No augmentation":
        return "baseline (no augmentation)", "C0"
    if name == WITH_AUG:
        return "main combination", "C1"
    if "vertical" in name:
        return "with vertical flip", "C3"
    return "one augmentation alone", "C2"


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
fig.savefig(f"{FIG}/task3_test_accuracy.png", dpi=150)
plt.close(fig)

# ---- task 2: same color for the same run in every figure
h2 = json.load(open(f"{RES}/task2_histories.json"))
names = list(h2.keys())
run_colors = {n: f"C{i}" for i, n in enumerate(names)}
vlines = {n: overfit_epoch_loss(h["val_loss"]) for n, h in h2.items()}
size_runs = [names[0], "Large CNN"]
plot_history({k: h2[k] for k in size_runs}, f"{FIG}/task2_size_effect.png",
             "Effect of model size (dashed line = overfitting onset, loss rule)",
             {k: vlines[k] for k in size_runs}, colors=run_colors)
reg_runs = [n for n in names if n.startswith("Large")]
plot_history({k: h2[k] for k in reg_runs}, f"{FIG}/task2_regularization.png",
             "Large CNN: dropout vs weight decay (dashed line = overfitting onset, loss rule)",
             {k: vlines[k] for k in reg_runs}, colors=run_colors)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for name, h in h2.items():
    ep = range(1, len(h["val_loss"]) + 1)
    axes[0].plot(ep, np.array(h["val_loss"]) - np.array(h["train_loss"]), label=name, color=run_colors[name])
    axes[1].plot(ep, h["weight_norm"], label=name, color=run_colors[name])
axes[0].set_title("Generalization gap: validation loss - train loss")
axes[1].set_title("L2 norm of all weights")
for ax in axes:
    ax.set_xlabel("Epoch")
    ax.grid(alpha=0.3)
axes[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(f"{FIG}/task2_gap_and_weight_norm.png", dpi=150)
plt.close(fig)

print("redrawn: task1_comparison, task4_comparison, task3_test_accuracy,",
      "task2_size_effect, task2_regularization, task2_gap_and_weight_norm")
