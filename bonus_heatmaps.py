# Bonus - where do the models look? + gallery of CNN mistakes
#
# 1. heatmaps: for a few test images, which parts of the image made each model give its answer
#    - CNN and hybrid: Grad-CAM on the last 8x8 feature map (how much each region pushed the predicted class)
#    - MLP: SmoothGrad saliency (gradient of the predicted class score w.r.t. every pixel, averaged over
#      a few noisy copies of the image so it is less noisy). MLP has no feature maps, so no Grad-CAM there.
# 2. gallery: the test images where the CNN was wrong and most confident about it
#
# the models are trained once with the same settings as task 1 / task 4 and saved to models/,
# so a second run only draws the figures. run task 1 first (configs come from there).
#
# python bonus_heatmaps.py            train (or load) the 3 models, then draw
# python bonus_heatmaps.py --retrain  train again even if models/ exists

import os, time
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from common import *

MODEL_DIR = "models"


def build_models(t1):
    mlp_cfg = t1["MLP"]["best_config"] if t1 else {"hidden": [1024, 512, 256], "dropout": 0.0, "lr": 3e-4}
    cnn_cfg = t1["CNN"]["best_config"] if t1 else {"c": 64, "lr": 1e-3}
    return {
        "MLP": (lambda: MLP(hidden=tuple(mlp_cfg["hidden"]), dropout=mlp_cfg["dropout"]), mlp_cfg["lr"]),
        "CNN": (lambda: CNN(c=cnn_cfg["c"], dropout=cnn_cfg.get("dropout", 0.0)), cnn_cfg["lr"]),
        "Hybrid CNN + Mixer": (lambda: HybridCNNMixer(n_blocks=4), 1e-3),
    }


def get_models(args, device, x_train, y_train, x_test, y_test):
    os.makedirs(MODEL_DIR, exist_ok=True)
    x_tr, y_tr, x_val, y_val = train_val_split(x_train, y_train)
    models = {}
    for i, (name, (make, lr)) in enumerate(build_models(load_json(f"{RES_DIR}/task1_summary.json")).items()):
        path = f"{MODEL_DIR}/{name.replace(' ', '_').replace('+', 'plus')}.pt"
        model = make().to(device)
        if os.path.exists(path) and not args.retrain:
            model.load_state_dict(torch.load(path, map_location=device))
            print(f"loaded {name} from {path}")
        else:
            banner(f"training {i + 1}/3: {name}, {args.epochs} epochs")
            set_seed(0)
            opt = torch.optim.Adam(model.parameters(), lr=lr)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
            _, best_state = fit(model, x_tr, y_tr, x_val, y_val, args.epochs, opt, sched,
                                batch_size=args.batch_size, tag=name)
            model.load_state_dict(best_state)
            torch.save(model.state_dict(), path)
        model.eval()
        _, acc = evaluate(model, x_test, y_test)
        print(f"{name}: test accuracy {acc:.4f}")
        models[name] = model
    return models


def last_feature_map(model, name):
    # the layer whose 8x8 output we use for Grad-CAM
    return model.features[5] if name == "CNN" else model.stem


def grad_cam(model, name, x):
    # x: one image (3, 32, 32). returns (32x32 heatmap in [0, 1], predicted class, its probability)
    store = {}
    layer = last_feature_map(model, name)

    def keep(m, inp, out):
        store["act"] = out
        out.register_hook(lambda g: store.update(grad=g))   # gradient that flows back into this map

    h = layer.register_forward_hook(keep)
    model.zero_grad()
    out = model(x.unsqueeze(0))
    pred = out.argmax(1).item()
    out[0, pred].backward()
    h.remove()
    w = store["grad"].mean(dim=(2, 3), keepdim=True)              # how important each channel is
    cam = F.relu((w * store["act"]).sum(1, keepdim=True))          # weighted sum of the feature maps
    cam = F.interpolate(cam, size=(32, 32), mode="bilinear", align_corners=False)[0, 0]
    cam = cam / (cam.max() + 1e-12)
    prob = out.softmax(1)[0, pred].item()
    return cam.detach().cpu().numpy(), pred, prob


def smooth_grad(model, x, n=16, noise=0.15):
    # gradient of the predicted class w.r.t. the input pixels, averaged over n noisy copies
    with torch.no_grad():
        out = model(x.unsqueeze(0))
        pred = out.argmax(1).item()
        prob = out.softmax(1)[0, pred].item()
    xs = x.unsqueeze(0).repeat(n, 1, 1, 1)
    xs = (xs + noise * torch.randn_like(xs)).requires_grad_(True)
    model(xs)[:, pred].sum().backward()
    sal = xs.grad.abs().amax(dim=1).mean(0)                        # max over colors, mean over copies
    sal = sal / (sal.max() + 1e-12)
    return sal.cpu().numpy(), pred, prob


def pick_images(cnn, x_test, y_test):
    # 6 images the CNN gets right (one per class) and 3 it gets wrong (cat<->dog first)
    with torch.no_grad():
        pred = torch.cat([cnn(xb).argmax(1) for xb, _ in batches(x_test, y_test, 1000, shuffle=False)])
    y = y_test
    right = []
    for c in [0, 1, 2, 6, 7, 8]:       # airplane, automobile, bird, frog, horse, ship
        idx = ((y == c) & (pred == c)).nonzero()
        if len(idx):
            right.append(int(idx[0]))
    wrong = []
    for true_c, pred_c in [(3, 5), (5, 3)]:   # cat -> dog, dog -> cat
        idx = ((y == true_c) & (pred == pred_c)).nonzero()
        if len(idx):
            wrong.append(int(idx[0]))
    others = ((pred != y) & (y != 3) & (y != 5)).nonzero()
    if len(others):
        wrong.append(int(others[0]))
    return right, wrong


def draw_heatmaps(models, x_test, y_test, ids, path, title):
    names = list(models.keys())
    fig, axes = plt.subplots(len(ids), len(names) + 1, figsize=(2.3 * (len(names) + 1), 2.45 * len(ids)))
    axes = np.atleast_2d(axes)
    for r, i in enumerate(ids):
        x, true = x_test[i], int(y_test[i])
        img = denormalize(x.unsqueeze(0))[0].permute(1, 2, 0).numpy()
        axes[r, 0].imshow(img)
        axes[r, 0].set_title(f"true: {CLASSES[true]}", fontsize=9)
        for c, name in enumerate(names):
            m = models[name]
            heat, pred, prob = smooth_grad(m, x) if name == "MLP" else grad_cam(m, name, x)
            ax = axes[r, c + 1]
            ax.imshow(img)
            ax.imshow(heat, cmap="jet", alpha=0.45, vmin=0, vmax=1)
            color = "green" if pred == true else "red"
            ax.set_title(f"{name}\n{CLASSES[pred]} ({prob:.2f})", fontsize=8, color=color)
        for ax in axes[r]:
            ax.axis("off")
    fig.suptitle(title + "\n(red = more important; title = prediction and its probability, green = correct)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def draw_mistakes(cnn, x_test, y_test, path, n=16):
    probs = torch.cat([cnn(xb).softmax(1) for xb, _ in batches(x_test, y_test, 1000, shuffle=False)])
    conf, pred = probs.max(1)
    wrong = (pred != y_test).nonzero().flatten()
    wrong = wrong[conf[wrong].argsort(descending=True)][:n]       # most confident mistakes first
    cols = 4
    rows = int(np.ceil(len(wrong) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.4, rows * 2.6))
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, wrong.tolist()):
        ax.imshow(denormalize(x_test[i:i + 1])[0].permute(1, 2, 0).numpy())
        ax.set_title(f"true: {CLASSES[int(y_test[i])]}\nCNN: {CLASSES[int(pred[i])]} ({conf[i]:.2f})", fontsize=9)
    fig.suptitle(f"CNN: the {len(wrong)} most confident mistakes on the test set", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(args):
    t_start = time.time()
    device = setup()
    x_train, y_train, x_test, y_test = load_cifar10(device, fake=args.fake)
    models = get_models(args, device, x_train, y_train, x_test, y_test)

    banner("drawing heatmaps and the gallery of mistakes")
    torch.manual_seed(0)
    right, wrong = pick_images(models["CNN"], x_test, y_test)
    if right:
        draw_heatmaps(models, x_test, y_test, right, f"{FIG_DIR}/bonus_heatmaps_correct.png",
                      "Where the models look: images the CNN gets right")
    if wrong:
        draw_heatmaps(models, x_test, y_test, wrong, f"{FIG_DIR}/bonus_heatmaps_mistakes.png",
                      "Where the models look: images the CNN gets wrong")
    draw_mistakes(models["CNN"], x_test, y_test, f"{FIG_DIR}/bonus_cnn_mistakes.png")
    print(f"bonus done in {nice_time(time.time() - t_start)}. figures: bonus_heatmaps_correct.png, "
          f"bonus_heatmaps_mistakes.png, bonus_cnn_mistakes.png")


if __name__ == "__main__":
    main(get_args(epochs=30, batch_size=128, retrain=False))
