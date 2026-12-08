# Task 1 - MLP vs CNN on CIFAR-10
#
# 1. hyperparameter search for both models with k-fold cross validation (on the 50k train images)
# 2. retrain the best config of each model on 45k images (5k kept for validation)
# 3. test on the 10k test images: accuracy, number of params, speed, memory
# 4. look at the learned weights (MLP first layer, CNN filters and feature maps)
#
# python task1_mlp_vs_cnn.py              full run (needs a GPU)
# python task1_mlp_vs_cnn.py --skip_cv    reuse the CV results saved before, only retrain the 2 final models
# python task1_mlp_vs_cnn.py --fake       quick test on random data

import time
import numpy as np
import torch
import matplotlib.pyplot as plt
from common import *

# 8 configs for each model
MLP_GRID = [dict(hidden=h, lr=lr, dropout=d)
            for h in [(512, 256), (1024, 512, 256)] for lr in [1e-3, 3e-4] for d in [0.0, 0.3]]
CNN_GRID = [dict(c=c, lr=lr, dropout=d)
            for c in [32, 64] for lr in [1e-3, 3e-4] for d in [0.0, 0.3]]


def build(kind, cfg):
    if kind == "MLP":
        return MLP(hidden=tuple(cfg["hidden"]), dropout=cfg["dropout"])
    return CNN(c=cfg["c"], dropout=cfg.get("dropout", 0.0))


def train_model(kind, cfg, x_tr, y_tr, x_val, y_val, epochs, batch_size, tag="", weight_decay=0.0, verbose=True):
    model = build(kind, cfg).to(x_tr.device)
    # keep a copy of the first layer before training, to see later what changed
    if kind == "CNN":
        model.init_first_layer = model.features[0][0].weight.detach().cpu().clone()
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    hist, best_state = fit(model, x_tr, y_tr, x_val, y_val, epochs, opt, sched,
                           batch_size=batch_size, verbose=verbose, tag=tag)
    return model, hist, best_state


def cross_validate(kind, grid, x, y, folds, epochs, batch_size):
    rows = []
    splits = kfold_indices(len(x), folds)
    for i, cfg in enumerate(grid):
        print(f"\n[{kind} config {i + 1}/{len(grid)}] {cfg}", flush=True)
        accs = []
        t0 = time.time()
        for k, (tr, va) in enumerate(splits):
            set_seed(k)
            tr, va = tr.to(x.device), va.to(x.device)
            tag = f"{kind} cfg {i + 1}/{len(grid)} fold {k + 1}/{folds}"
            _, hist, _ = train_model(kind, cfg, x[tr], y[tr], x[va], y[va], epochs, batch_size, tag=tag)
            accs.append(hist["val_acc"][-1])
        rows.append({"model": kind, "config_id": f"cfg {i + 1}", "config": str(cfg),
                     "cv_mean_acc": float(np.mean(accs)), "cv_std_acc": float(np.std(accs)),
                     "search_time_s": time.time() - t0})
        print(f"-> {kind} config {i + 1}: CV acc {np.mean(accs):.4f} +- {np.std(accs):.4f} "
              f"({nice_time(time.time() - t0)})", flush=True)
    best = grid[int(np.argmax([r["cv_mean_acc"] for r in rows]))]
    print(f"\nbest {kind} config: {best}")
    return rows, best


def config_label(kind, cfg):
    if kind == "MLP":
        return f"{'-'.join(map(str, cfg['hidden']))}\nlr {cfg['lr']:g}\ndrop {cfg['dropout']}"
    return f"c={cfg['c']}\nlr {cfg['lr']:g}\ndrop {cfg.get('dropout', 0.0)}"


def plot_cv(rows_mlp, rows_cnn, path):
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
    for ax, rows, name, grid in [(axes[0], rows_mlp, "MLP", MLP_GRID), (axes[1], rows_cnn, "CNN", CNN_GRID)]:
        means = np.array([r["cv_mean_acc"] for r in rows])
        stds = np.array([r["cv_std_acc"] for r in rows])
        colors = ["C1" if i == means.argmax() else "C0" for i in range(len(rows))]
        ax.bar(range(len(rows)), means, yerr=stds, capsize=3, color=colors)
        ax.set_xticks(range(len(rows)), [config_label(name, c) for c in grid], fontsize=7)
        ax.set_ylim(means.min() - 0.03, means.max() + 0.02)   # zoom in, otherwise all bars look the same
        ax.set_ylabel("CV accuracy (mean +- SD over folds)")
        ax.set_title(f"{name} hyperparameter search (orange = chosen, spread = {means.max() - means.min():.3f})")
        ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def show_mlp_weights(model, path, n=32):
    # every neuron of the first layer has one weight per pixel and color -> 3072 weights,
    # so we can reshape them back into a 32x32x3 picture of what the neuron "looks for"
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


def draw_filters(axes, W):
    for ax in axes.flat:
        ax.axis("off")
    for ax, w in zip(axes.flat, W):
        w = (w - w.min()) / (w.max() - w.min() + 1e-12)
        ax.imshow(w.permute(1, 2, 0).numpy(), interpolation="nearest")


def show_cnn_filters(model, path):
    # left: trained 5x5 filters of the first conv layer
    # right: trained minus initial weights. the random init can hide what was learned, the difference shows it
    W = model.features[0][0].weight.detach().cpu()
    change = W - model.init_first_layer
    idx = change.flatten(1).norm(dim=1).argsort(descending=True)[:32]   # filters that changed the most
    fig = plt.figure(figsize=(17.4, 5.2))
    left, right = fig.subfigures(1, 2)
    draw_filters(left.subplots(4, 8), W[idx])
    left.suptitle("trained filters (5x5x3)", fontsize=10)
    draw_filters(right.subplots(4, 8), change[idx])
    right.suptitle("change during training (trained - initial)", fontsize=10)
    fig.savefig(path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def show_cnn_feature_maps(model, image, path, n_maps=8):
    # what the 4 conv layers output for one test image (8 most active channels per layer)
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


def main(args):
    t_start = time.time()
    device = setup()
    set_seed(0)
    x_train, y_train, x_test, y_test = load_cifar10(device, fake=args.fake)

    # step 1: cross validation
    saved = load_json(f"{RES_DIR}/task1_cv_rows.json") if args.skip_cv else None
    if saved:
        print("using the saved CV results from", f"{RES_DIR}/task1_cv_rows.json")
        rows_mlp, rows_cnn = saved["MLP"], saved["CNN"]
        best_mlp = MLP_GRID[int(np.argmax([r["cv_mean_acc"] for r in rows_mlp]))]
        best_cnn = CNN_GRID[int(np.argmax([r["cv_mean_acc"] for r in rows_cnn]))]
    else:
        banner(f"STEP 1: MLP cross validation ({len(MLP_GRID)} configs x {args.folds} folds x {args.epochs_cv} epochs)")
        rows_mlp, best_mlp = cross_validate("MLP", MLP_GRID, x_train, y_train, args.folds, args.epochs_cv, args.batch_size)
        banner(f"STEP 1: CNN cross validation ({len(CNN_GRID)} configs x {args.folds} folds x {args.epochs_cv} epochs)")
        rows_cnn, best_cnn = cross_validate("CNN", CNN_GRID, x_train, y_train, args.folds, args.epochs_cv, args.batch_size)
        save_json({"MLP": rows_mlp, "CNN": rows_cnn}, f"{RES_DIR}/task1_cv_rows.json")
    save_table(rows_mlp + rows_cnn, f"{RES_DIR}/task1_cv_search")
    plot_cv(rows_mlp, rows_cnn, f"{FIG_DIR}/task1_cv_search.png")

    # steps 2-3: final training + test
    x_tr, y_tr, x_val, y_val = train_val_split(x_train, y_train)
    summary, histories, models, preds = {}, {}, {}, {}
    for kind, cfg in [("MLP", best_mlp), ("CNN", best_cnn)]:
        banner(f"STEP 2: final training of the {kind}, {cfg}, {args.epochs} epochs")
        set_seed(0)
        wd = args.cnn_weight_decay if kind == "CNN" else 0.0
        model, hist, best_state = train_model(kind, cfg, x_tr, y_tr, x_val, y_val, args.epochs,
                                              args.batch_size, tag=kind, weight_decay=wd)
        model.load_state_dict(best_state)
        test_loss, test_acc, pred = evaluate(model, x_test, y_test, return_preds=True)
        n = count_params(model)
        cv_rows = rows_mlp if kind == "MLP" else rows_cnn
        summary[kind] = {"best_config": cfg, "weight_decay_final_training": wd, "device": device_name(device),
                         "test_acc": test_acc, "test_loss": test_loss, "params": n, "param_memory_mb": n * 4 / 2**20,
                         "peak_train_mem_mb": hist["peak_train_mem_mb"],
                         "sec_per_epoch": float(np.mean(hist["epoch_time"])),
                         "inference_ms_per_image": inference_ms_per_image(model, x_test),
                         "best_val_epoch": int(np.argmax(hist["val_acc"]) + 1),
                         "n_configs_searched": len(cv_rows),
                         "total_search_time_s": sum(r["search_time_s"] for r in cv_rows)}
        histories[kind], models[kind], preds[kind] = hist, model, pred
        print(f"{kind}: TEST ACCURACY {test_acc:.4f}, {n:,} params")

    banner("STEP 3-4: saving tables and figures")
    save_json(summary, f"{RES_DIR}/task1_summary.json")
    save_json(histories, f"{RES_DIR}/task1_histories.json")
    table = []
    for k, v in summary.items():
        row = {"model": k}
        row.update({a: b for a, b in v.items() if a != "best_config"})
        row["best_config"] = str(v["best_config"])
        table.append(row)
    save_table(table, f"{RES_DIR}/task1_summary")
    plot_history(histories, f"{FIG_DIR}/task1_curves.png", "MLP vs CNN (best configurations)", colors=MODEL_COLORS)
    plot_comparison(summary, f"{FIG_DIR}/task1_comparison.png")
    plot_confusions(y_test.cpu().numpy(), {f"MLP (test acc {summary['MLP']['test_acc']:.3f})": preds["MLP"],
                                           f"CNN (test acc {summary['CNN']['test_acc']:.3f})": preds["CNN"]},
                    f"{FIG_DIR}/task1_confusion.png")
    show_mlp_weights(models["MLP"], f"{FIG_DIR}/task1_mlp_weights.png")
    show_cnn_filters(models["CNN"], f"{FIG_DIR}/task1_cnn_filters.png")
    show_cnn_feature_maps(models["CNN"], x_test[0], f"{FIG_DIR}/task1_cnn_feature_maps.png")
    print(f"task 1 done in {nice_time(time.time() - t_start)}. figures -> {FIG_DIR}/, tables -> {RES_DIR}/")


if __name__ == "__main__":
    main(get_args(folds=3, epochs_cv=10, epochs=30, batch_size=128, cnn_weight_decay=0.0, skip_cv=False))
