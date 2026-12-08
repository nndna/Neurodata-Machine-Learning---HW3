# Task 4 (creativity) - hybrid network: CNN + patch-based MLP (Mixer)
#
# our idea: convolutions are good at local stuff (edges, textures) because they share weights and look at
# small windows, but they need many layers until one neuron "sees" the whole image. an MLP connects every
# input to every output, so it sees everything at once, but it has no idea which pixels are neighbours.
# so: a short CNN turns the image into an 8x8 grid of local features ("patch tokens"), then Mixer blocks
# (MLPs) mix information between all 64 positions (global) and between channels.
# we also train the CNN part alone ("CNN stem only") to see what the MLP part adds.
# (Mixer blocks are from the MLP-Mixer paper, Tolstikhin et al. 2021)
# run task 1 first (MLP and CNN configs come from there)

import time
import numpy as np
import torch
import matplotlib.pyplot as plt
from common import *


def draw_architecture(path):
    boxes = [
        ("Input image  (32 x 32 x 3)", "white"),
        ("Conv 5x5, 64 filters + BatchNorm + ReLU  ->  32 x 32 x 64", "#cfe2f3"),
        ("Conv 3x3, 64 filters + BatchNorm + ReLU, MaxPool  ->  16 x 16 x 64", "#cfe2f3"),
        ("Conv 3x3, 128 filters + BatchNorm + ReLU, MaxPool  ->  8 x 8 x 128", "#cfe2f3"),
        ("Reshape: 8 x 8 grid  ->  64 patch tokens, each a 128-dim vector", "white"),
        ("Mixer block x 4\n"
         "Token-mixing MLP (64 -> 128 -> 64): mixes the 64 positions (global view)\n"
         "Channel-mixing MLP (128 -> 256 -> 128): mixes features at each position\n"
         "LayerNorm before each MLP, skip connections around each MLP", "#d9ead3"),
        ("Global average pooling over the 64 tokens  ->  128", "white"),
        ("Linear layer  ->  10 class scores", "white"),
    ]
    fig, ax = plt.subplots(figsize=(10, 9))
    ys = [9.2, 8.1, 7.0, 5.9, 4.8, 3.3, 1.8, 0.8]
    for (text, color), y in zip(boxes, ys):
        ax.text(0.5, y, text, ha="center", va="center", fontsize=10,
                bbox=dict(boxstyle="round,pad=0.5", facecolor=color, edgecolor="black"))
    for y0, y1 in zip(ys[:-1], ys[1:]):
        top = y0 - (0.3 if y0 != 3.3 else 0.75)
        bottom = y1 + (0.3 if y1 != 3.3 else 0.75)
        ax.annotate("", xy=(0.5, bottom), xytext=(0.5, top), arrowprops=dict(arrowstyle="->"))
    ax.text(0.02, 7.0, "CNN feature\nextractor\n(local patterns)", ha="left", va="center", fontsize=10)
    ax.text(0.02, 3.3, "Patch-based\nMLP\n(global mixing)", ha="left", va="center", fontsize=10)
    ax.set_xlim(0, 1)
    ax.set_ylim(0.2, 9.8)
    ax.axis("off")
    ax.set_title("Hybrid CNN + Mixer architecture")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def show_token_mixing(model, path, n=16):
    # every hidden unit of the first token-mixing MLP has one weight per grid position (64),
    # so we can draw them as an 8x8 map = which parts of the image this unit combines
    W = model.blocks[0].token_mlp[0].weight.detach().cpu()   # (128, 64)
    fig, axes = plt.subplots(2, n // 2, figsize=(n // 2 * 1.4, 3.2))
    for ax, w in zip(axes.flat, W[:n]):
        m = w.abs().max()
        ax.imshow(w.view(8, 8).numpy(), cmap="RdBu", vmin=-m, vmax=m)
        ax.axis("off")
    fig.suptitle("Token-mixing weights of the first Mixer block (8x8 grid of positions)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(args):
    t_start = time.time()
    device = setup()
    draw_architecture(f"{FIG_DIR}/task4_architecture.png")
    x_train, y_train, x_test, y_test = load_cifar10(device, fake=args.fake)
    x_tr, y_tr, x_val, y_val = train_val_split(x_train, y_train)

    t1 = load_json(f"{RES_DIR}/task1_summary.json")
    mlp_cfg = t1["MLP"]["best_config"] if t1 else {"hidden": [1024, 512, 256], "dropout": 0.3, "lr": 3e-4}
    cnn_cfg = t1["CNN"]["best_config"] if t1 else {"c": 32, "lr": 1e-3}
    # name: (how to build, learning rate)
    runs = {
        "MLP": (lambda: MLP(hidden=tuple(mlp_cfg["hidden"]), dropout=mlp_cfg["dropout"]), mlp_cfg["lr"]),
        "CNN": (lambda: CNN(c=cnn_cfg["c"], dropout=cnn_cfg.get("dropout", 0.0)), cnn_cfg["lr"]),
        "Hybrid (CNN stem only)": (lambda: HybridCNNMixer(n_blocks=0), 1e-3),
        "Hybrid CNN + Mixer": (lambda: HybridCNNMixer(n_blocks=4), 1e-3),
    }

    summary, histories, preds, rows = {}, {}, {}, []
    for i, (name, (make, lr)) in enumerate(runs.items()):
        banner(f"run {i + 1}/{len(runs)}: {name}, {args.epochs} epochs")
        set_seed(0)
        model = make().to(device)
        print(f"{count_params(model):,} parameters")
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
        hist, best_state = fit(model, x_tr, y_tr, x_val, y_val, args.epochs, opt, sched,
                               batch_size=args.batch_size, tag=name)
        model.load_state_dict(best_state)
        _, test_acc, pred = evaluate(model, x_test, y_test, return_preds=True)
        print(f"{name}: TEST ACCURACY {test_acc:.4f}")
        n = count_params(model)
        summary[name] = {"test_acc": test_acc, "params": n, "param_memory_mb": n * 4 / 2**20,
                         "sec_per_epoch": float(np.mean(hist["epoch_time"])),
                         "peak_train_mem_mb": hist["peak_train_mem_mb"],
                         "inference_ms_per_image": inference_ms_per_image(model, x_test)}
        rows.append({"model": name, **summary[name]})
        histories[name], preds[name] = hist, pred
        if name == "Hybrid CNN + Mixer":
            show_token_mixing(model, f"{FIG_DIR}/task4_token_mixing_weights.png")

    banner("saving tables and figures")
    save_table(rows, f"{RES_DIR}/task4_summary")
    save_json(histories, f"{RES_DIR}/task4_histories.json")
    save_json(summary, f"{RES_DIR}/task4_summary.json")
    plot_history(histories, f"{FIG_DIR}/task4_curves.png", "Hybrid vs CNN vs MLP", colors=MODEL_COLORS)
    plot_comparison(summary, f"{FIG_DIR}/task4_comparison.png")
    plot_confusions(y_test.cpu().numpy(), {f"{k} (test acc {summary[k]['test_acc']:.3f})": preds[k]
                                           for k in ["CNN", "Hybrid CNN + Mixer"]}, f"{FIG_DIR}/task4_confusion.png")
    print(f"task 4 done in {nice_time(time.time() - t_start)}")


if __name__ == "__main__":
    main(get_args(epochs=30, batch_size=128))
