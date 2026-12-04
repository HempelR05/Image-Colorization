"""
make_dataset_figure.py
----------------------
Makes the dataset figure for the report: a grid of example training images,
each shown as
    color photo | L channel (model input) | a channel (green-red) | b channel (blue-yellow)

Uses the same ColorizationDataset as training (center crop, no augmentation),
so the figure shows exactly what the model sees and predicts.

    python make_dataset_figure.py                     # 5 random training images
    python make_dataset_figure.py --seed 7            # a different random pick
    python make_dataset_figure.py --ids 12 340 5021   # specific image indices

Output: outputs/figures/dataset_examples.png
"""

import argparse
import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage.color import lab2rgb

from utils.dataset import ColorizationDataset, AB_SCALE, L_CENTER, L_SCALE


def channel_view(ab_channel, which):
    """
    Visualize one color channel as an image.

    Lightness is held constant (L = 65) and the other color channel is set to 0,
    so the picture shows only that channel: for 'a', green (negative) to red
    (positive); for 'b', blue (negative) to yellow (positive). Gray means 0.
    """
    h, w = ab_channel.shape
    lab = np.zeros((h, w, 3))
    lab[..., 0] = 65.0
    lab[..., 1 if which == "a" else 2] = ab_channel * AB_SCALE * 1.5   # x1.5 so weak colors are visible
    return np.clip(lab2rgb(lab), 0, 1)


def main():
    p = argparse.ArgumentParser(description="Make the dataset example figure.")
    p.add_argument("--data-dir", default="data/train")
    p.add_argument("--n", type=int, default=5, help="Number of example images")
    p.add_argument("--ids", type=int, nargs="*", help="Specific image indices (overrides --n/--seed)")
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--size", type=int, default=256, help="Display size in pixels")
    p.add_argument("--out", default="outputs/figures/dataset_examples.png")
    args = p.parse_args()

    dataset = ColorizationDataset(args.data_dir, size=args.size, train=False)
    ids = args.ids or random.Random(args.seed).sample(range(len(dataset)), args.n)

    titles = ["Color photo", "L channel (input)", "a channel (green–red)", "b channel (blue–yellow)"]
    fig, axes = plt.subplots(len(ids), 4, figsize=(7.0, 1.8 * len(ids)), squeeze=False)

    for row, idx in enumerate(ids):
        L, ab = dataset[idx]                    # normalized tensors, as the model sees them
        L, ab = L.numpy()[0], ab.numpy()

        lab = np.stack([L * L_SCALE + L_CENTER, ab[0] * AB_SCALE, ab[1] * AB_SCALE], axis=-1)
        color = np.clip(lab2rgb(lab), 0, 1)
        gray = (L * L_SCALE + L_CENTER) / 100.0

        panels = [color, gray, channel_view(ab[0], "a"), channel_view(ab[1], "b")]
        for col, img in enumerate(panels):
            ax = axes[row][col]
            ax.imshow(img, cmap="gray" if col == 1 else None, vmin=0, vmax=1)
            ax.axis("off")
            if row == 0:
                ax.set_title(titles[col], fontsize=8.5)
        print(f"row {row + 1}: image #{idx} ({os.path.basename(dataset.paths[idx])})")

    plt.tight_layout(pad=0.3)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    plt.savefig(args.out, dpi=300, bbox_inches="tight")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
