"""
Evaluate every trained colorization model the same way 

For each model, runs its best checkpoint on the full test set (center crops,
no randomness) and measures how its colors compare with the real photos.

Metrics:
    PSNR  (higher = better): pixel-level accuracy vs. the real photo, in decibels.
    SSIM  (higher = better, max 1): similarity of local structure, brightness and contrast.
    Colorfulness (Hasler & Susstrunk, 2003): how vivid the colors are.
        Reported with the ratio to the real photos' colorfulness: 1.0 = as colorful
        as reality, below 1 = duller (the L2 averaging problem).
    Note: PSNR/SSIM reward "safe" dull colors, so they can rank vivid-but-plausible
    results lower. That's why colorfulness and the gallery are reported alongside them.
"""

import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")          # save figures to files without opening windows
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from torch.utils.data import DataLoader

from models.unet import UNet
from utils.dataset import ColorizationDataset, lab_to_rgb

DEFAULT_MODELS = ["cnn_l2", "cnn_cls", "hybrid_cls", "hybrid_l2"]
EXCLUDE_PREFIXES = ("overfit", "debug")     # test runs, not real results
PRETTY_NAMES = {
    "cnn_l2": "CNN + L2",
    "cnn_cls": "CNN + Class.",
    "hybrid_cls": "Hybrid + Class.",
    "hybrid_l2": "Hybrid + L2",
}


def parse_args():
    """Read evaluation settings from the command line."""
    p = argparse.ArgumentParser(description="Evaluate colorization models on the test set.")
    p.add_argument("--models", nargs="*", default=None,
                   help="Run names to evaluate (default: every run in checkpoints/ with a best.pth)")
    p.add_argument("--test-dir", default="data/test")
    p.add_argument("--zhang-dir", default="outputs/zhang/images",
                   help="Folder of Zhang et al. predicted PNGs (skipped if missing)")
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-images", type=int, default=None, help="Evaluate only the first N test images (quick check)")
    p.add_argument("--gallery", type=int, nargs="*", default=[0, 1, 2, 3, 4, 5],
                   help="Test image indices to show in the gallery")
    p.add_argument("--temperature", type=float, nargs="+", default=[0.38],
                   help="Annealed-mean temperature(s) for classification models. "
                        "Lower = more vivid (toward the single most likely color), "
                        "higher = smoother/duller (1.0 = plain average). Several values "
                        "evaluate each classification model once per temperature.")
    p.add_argument("--out-dir", default="outputs/eval")
    return p.parse_args()



# Metrics
def colorfulness(rgb):
    """
    Colorfulness metric from Hasler & Susstrunk (2003), "Measuring colourfulness
    in natural images". Higher = more vivid; 0 = completely gray.

    Uses two opponent-color channels:
        rg = R - G               (red vs. green)
        yb = (R + G) / 2 - B     (yellow vs. blue)
    and combines how spread out they are (std) with how far their average is from gray (mean):
        C = sqrt(std_rg^2 + std_yb^2) + 0.3 * sqrt(mean_rg^2 + mean_yb^2)

    Args:
        rgb (np.ndarray): (H, W, 3) with values in [0, 1]
    """
    rgb = rgb * 255.0
    rg = rgb[..., 0] - rgb[..., 1]
    yb = 0.5 * (rgb[..., 0] + rgb[..., 1]) - rgb[..., 2]
    std = np.sqrt(rg.std() ** 2 + yb.std() ** 2)
    mean = np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
    return std + 0.3 * mean


def image_metrics(pred_rgb, true_rgb):
    """
    Compare one predicted image with the real one.

    Args:
        pred_rgb, true_rgb (np.ndarray): (H, W, 3), values in [0, 1]

    Returns:
        dict with psnr, ssim, colorfulness (of the prediction)
    """
    return {
        "psnr": peak_signal_noise_ratio(true_rgb, pred_rgb, data_range=1.0),
        "ssim": structural_similarity(true_rgb, pred_rgb, channel_axis=2, data_range=1.0),
        "colorfulness": colorfulness(pred_rgb),
    }



# Models
def find_models(requested):
    """
    Decide which runs to evaluate: the requested names, or every folder in
    checkpoints/ that has a best.pth 
    """
    if requested:
        names = requested
    elif os.path.isdir("checkpoints"):
        names = [n for n in os.listdir("checkpoints")
                 if os.path.exists(os.path.join("checkpoints", n, "best.pth"))
                 and not n.startswith(EXCLUDE_PREFIXES)]
    else:
        names = []
    order = {n: i for i, n in enumerate(DEFAULT_MODELS)}
    return sorted(names, key=lambda n: (order.get(n, len(order)), n))


def load_model(name, device):
    """
    Rebuild a trained model from checkpoints/<name>/best.pth.
    The checkpoint stores the settings it was trained with (loss, bottleneck),
    so the right architecture is rebuilt automatically.
    """
    ckpt = torch.load(os.path.join("checkpoints", name, "best.pth"), map_location=device)
    train_args = ckpt["args"]
    loss_type = train_args["loss"]

    if loss_type == "l2":
        out_channels = 2
    else:
        from utils.color_bins import NUM_BINS
        out_channels = NUM_BINS

    bottleneck = None
    if train_args["bottleneck"] == "transformer":
        from models.transformer import TransformerBottleneck
        bottleneck = TransformerBottleneck(in_channels=512, out_channels=1024)

    model = UNet(in_channels=1, out_channels=out_channels, bottleneck=bottleneck)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()      # eval mode: BatchNorm/dropout behave as at test time
    return model, loss_type, ckpt["epoch"]


@torch.no_grad()
def predict_rgb(model, loss_type, L, device, temperature=0.38):
    """
    Colorize a batch of L channels and return RGB images.
    """
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        preds = model(L.to(device))
    preds = preds.float()
    if loss_type == "l2":
        pred_ab = preds
    else:
        from utils.color_bins import decode_ab
        pred_ab = decode_ab(preds, temperature=temperature)   # annealed mean of the 313 bin probabilities
    return lab_to_rgb(L, pred_ab.cpu())



# Main evaluation
def evaluate_all(args, device):
    """
    Run every method over the test set and collect metrics and gallery images.
    """
    dataset = ColorizationDataset(args.test_dir, size=args.size, train=False, max_images=args.max_images)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    gallery_ids = [i for i in args.gallery if i < len(dataset)]
    print(f"Test images: {len(dataset)}")


    methods = {}                                   # display name -> (kind, payload)
    temps = {}                                     # display name -> (run name, temperature)
    methods["Grayscale (no color)"] = ("gray", None)
    for name in find_models(args.models):
        model, loss_type, epoch = load_model(name, device)
        print(f"Loaded {name} (best epoch {epoch}, {loss_type} loss)")
        pretty = PRETTY_NAMES.get(name, name)
        if loss_type == "l2":
            methods[pretty] = ("model", (model, loss_type, None))
        else:
            # One entry per decoding temperature (label only shows T when testing several).
            for t in args.temperature:
                label = f"{pretty} T={t}" if len(args.temperature) > 1 else pretty
                methods[label] = ("model", (model, loss_type, t))
                temps[label] = (name, t)
    if os.path.isdir(args.zhang_dir) and os.listdir(args.zhang_dir):
        methods["Zhang et al. (pretrained)"] = ("zhang", args.zhang_dir)
    else:
        print(f"(No Zhang et al. predictions found in {args.zhang_dir}, skipping)")

    sums = {m: {"psnr": 0.0, "ssim": 0.0, "colorfulness": 0.0, "n": 0} for m in methods}
    true_colorfulness = 0.0
    gallery = {m: [] for m in methods}
    gray_imgs, true_imgs = [], []

    index = 0
    for batch_num, (L, ab) in enumerate(loader):
        true_rgb = lab_to_rgb(L, ab)                         # the real photos (B, H, W, 3)
        batch_ids = range(index, index + len(L))

        for method, (kind, payload) in methods.items():
            if kind == "gray":
                pred_rgb = lab_to_rgb(L, torch.zeros_like(ab))
            elif kind == "model":
                model, loss_type, t = payload
                pred_rgb = predict_rgb(model, loss_type, L, device, temperature=t)
            else:   # zhang: load saved PNGs with the same file names as the test images
                pred_rgb = np.stack([
                    np.asarray(Image.open(os.path.join(payload, os.path.splitext(
                        os.path.basename(dataset.paths[i]))[0] + ".png")).convert("RGB"),
                        dtype=np.float64) / 255.0
                    for i in batch_ids])

            for k, i in enumerate(batch_ids):
                m = image_metrics(pred_rgb[k], true_rgb[k])
                for key in ("psnr", "ssim", "colorfulness"):
                    sums[method][key] += m[key]
                sums[method]["n"] += 1
                if i in gallery_ids:
                    gallery[method].append(pred_rgb[k])

        for k, i in enumerate(batch_ids):
            true_colorfulness += colorfulness(true_rgb[k])
            if i in gallery_ids:
                true_imgs.append(true_rgb[k])
                gray_imgs.append(lab_to_rgb(L[k], torch.zeros_like(ab[k])))

        index += len(L)
        if batch_num % 20 == 0:
            print(f"  {index}/{len(dataset)} images")

    true_colorfulness /= len(dataset)
    results = {}
    for method, s in sums.items():
        n = s["n"]
        results[method] = {
            "psnr": s["psnr"] / n,
            "ssim": s["ssim"] / n,
            "colorfulness": s["colorfulness"] / n,
            "colorfulness_ratio": (s["colorfulness"] / n) / true_colorfulness,
        }
    results["Ground truth"] = {"psnr": float("nan"), "ssim": 1.0,
                               "colorfulness": true_colorfulness, "colorfulness_ratio": 1.0}
    return results, temps, gallery, (gray_imgs, true_imgs)



# Outputs
def save_results(results, path):
    """Write the results table to CSV and print it."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "psnr", "ssim", "colorfulness", "colorfulness_ratio"])
        for m, r in results.items():
            w.writerow([m, f"{r['psnr']:.3f}", f"{r['ssim']:.4f}",
                        f"{r['colorfulness']:.2f}", f"{r['colorfulness_ratio']:.3f}"])

    print(f"\n{'Method':<28}{'PSNR':>8}{'SSIM':>9}{'Colorful.':>11}{'vs. real':>10}")
    for m, r in results.items():
        print(f"{m:<28}{r['psnr']:>8.2f}{r['ssim']:>9.4f}{r['colorfulness']:>11.2f}{r['colorfulness_ratio']:>10.3f}")
    print(f"\nSaved {path}")


def save_gallery(gallery, gray_imgs, true_imgs, path):
    """
    Save a comparison grid: one row per test image,
    columns = grayscale input | each method | ground truth.
    """
    columns = [("Input (L)", gray_imgs)]
    columns += [(m, imgs) for m, imgs in gallery.items() if not m.startswith("Grayscale")]
    columns += [("Ground truth", true_imgs)]

    rows, cols = len(true_imgs), len(columns)
    fig, axes = plt.subplots(rows, cols, figsize=(2.2 * cols, 2.2 * rows), squeeze=False)
    for c, (title, imgs) in enumerate(columns):
        for r in range(rows):
            ax = axes[r][c]
            ax.imshow(np.clip(imgs[r], 0, 1))
            ax.axis("off")
            if r == 0:
                ax.set_title(title, fontsize=9)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def save_loss_curves(names, path):
    """
    Plot training and validation loss per epoch for each run, from outputs/<name>/loss_history.csv.
    One subplot per run, because L2 (MSE) and classification (cross-entropy)
    losses are on completely different scales and can't share an axis.
    """
    runs = [n for n in names if os.path.exists(os.path.join("outputs", n, "loss_history.csv"))]
    if not runs:
        return
    fig, axes = plt.subplots(1, len(runs), figsize=(4.5 * len(runs), 3.5), squeeze=False)
    for ax, name in zip(axes[0], runs):
        with open(os.path.join("outputs", name, "loss_history.csv")) as f:
            rows = list(csv.DictReader(f))
        epochs = [int(r["epoch"]) for r in rows]
        ax.plot(epochs, [float(r["train_loss"]) for r in rows], label="train")
        ax.plot(epochs, [float(r["val_loss"]) for r in rows], label="validation")
        ax.set_title(PRETTY_NAMES.get(name, name))
        ax.set_xlabel("epoch")
        ax.set_ylabel("MSE loss" if name.endswith("l2") else "rebalanced cross-entropy")
        ax.grid(alpha=0.3)
        ax.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def save_temperature_plot(results, temps, path):
    """
    For each classification model, plot PSNR and colorfulness (vs. real photos)
    against the decoding temperature: the vividness vs. accuracy trade-off.
    Only drawn when several temperatures were evaluated.
    """
    runs = sorted({run for run, _ in temps.values()})
    if not runs or len({t for _, t in temps.values()}) < 2:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
    for run in runs:
        pts = sorted((t, results[label]) for label, (r, t) in temps.items() if r == run)
        ts = [t for t, _ in pts]
        name = PRETTY_NAMES.get(run, run)
        ax1.plot(ts, [r["psnr"] for _, r in pts], marker="o", label=name)
        ax2.plot(ts, [r["colorfulness_ratio"] for _, r in pts], marker="o", label=name)
    ax2.axhline(1.0, color="gray", linestyle="--", linewidth=1, label="real photos")
    ax1.set(xlabel="temperature T", ylabel="PSNR (dB)", title="Accuracy")
    ax2.set(xlabel="temperature T", ylabel="colorfulness / real", title="Vividness")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        ax.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)

    results, temps, gallery, (gray_imgs, true_imgs) = evaluate_all(args, device)
    save_results(results, os.path.join(args.out_dir, "results.csv"))
    save_gallery(gallery, gray_imgs, true_imgs, os.path.join(args.out_dir, "gallery.png"))
    save_loss_curves(find_models(args.models), os.path.join(args.out_dir, "loss_curves.png"))
    save_temperature_plot(results, temps, os.path.join(args.out_dir, "temperature_tradeoff.png"))


if __name__ == "__main__":
    main()
