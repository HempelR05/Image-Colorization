"""
dataset.py
----------
Data pipeline for the image colorization project (CAP 5415 course project).

Turns ordinary color photos into training pairs for the colorization model:

    input  L  : the lightness channel        -> tensor (1, size, size), range ~[-1, 1]
    target ab : the two color channels      -> tensor (2, size, size), range ~[-1, 1]

No labels are needed: every color photo is its own answer key
(self-supervised learning). We strip the color out to make the input,
and keep the original color as the target.

Also provides `lab_to_rgb`, which turns (L, ab) back into a normal RGB image.
It is used to check this pipeline, to save sample outputs during training,
and to compute metrics during evaluation.

Run this file directly (`python utils/dataset.py`) for a sanity check.
"""

import os
import glob
import random

import numpy as np
import torch
from PIL import Image
from skimage.color import rgb2lab, lab2rgb
from torch.utils.data import Dataset


# ---------------------------------------------------------------------------
# Normalization constants
# ---------------------------------------------------------------------------
# Lab value ranges (for normal RGB photos):
#   L  :    0 .. 100    (black .. white)
#   a  : ~-86 .. 98     (green .. red)
#   b  : ~-108 .. 95    (blue .. yellow)
# Neural networks train best when inputs and targets are roughly in [-1, 1],
# so we rescale with these constants. The SAME constants must be used to undo
# the scaling in lab_to_rgb(), otherwise colors come back wrong.
L_CENTER = 50.0    # L: subtract 50, divide by 50  -> [0, 100] becomes [-1, 1]
L_SCALE = 50.0
AB_SCALE = 110.0   # ab: divide by 110             -> roughly [-1, 1]


def normalize_lab(lab):
    """
    Split a Lab image into normalized L and ab arrays.

    Args:
        lab (np.ndarray): Lab image, shape (H, W, 3), as returned by rgb2lab

    Returns:
        L  (np.ndarray): shape (H, W),    range ~[-1, 1]
        ab (np.ndarray): shape (H, W, 2), range ~[-1, 1]
    """
    L = (lab[..., 0] - L_CENTER) / L_SCALE
    ab = lab[..., 1:] / AB_SCALE
    return L, ab


def lab_to_rgb(L, ab):
    """
    Convert normalized L and ab back into an RGB image (the reverse of the
    dataset's preprocessing).

    Works on a single image or a whole batch, and accepts either torch tensors
    (e.g. straight out of the model) or numpy arrays.

    Args:
        L  : (1, H, W) or (B, 1, H, W), normalized to ~[-1, 1]
        ab : (2, H, W) or (B, 2, H, W), normalized to ~[-1, 1]

    Returns:
        np.ndarray: RGB image(s) with values in [0, 1],
                    shape (H, W, 3) or (B, H, W, 3)
    """
    # Move to CPU numpy if we were given tensors (e.g. from the GPU).
    # .detach() drops the gradient-tracking info the model attaches.
    if isinstance(L, torch.Tensor):
        L = L.detach().cpu().numpy()
    if isinstance(ab, torch.Tensor):
        ab = ab.detach().cpu().numpy()

    # Treat a single image as a batch of one, so the code below handles both.
    single = (L.ndim == 3)
    if single:
        L, ab = L[None], ab[None]

    # Undo the normalization -> real Lab values.
    L = L * L_SCALE + L_CENTER          # (B, 1, H, W) back to [0, 100]
    ab = ab * AB_SCALE                  # (B, 2, H, W) back to ~[-110, 110]

    # Stack into (B, 3, H, W) and reorder to (B, H, W, 3), the layout skimage expects.
    lab = np.concatenate([L, ab], axis=1).transpose(0, 2, 3, 1)

    # Convert each image back to RGB. lab2rgb clips out-of-range colors to [0, 1].
    rgb = np.stack([lab2rgb(img.astype(np.float64)) for img in lab])

    return rgb[0] if single else rgb


def find_color_images(folder, cache_name="rgb_files.txt"):
    """
    List every color (RGB) .jpg in a folder, skipping grayscale images.

    About 1% of COCO images are grayscale. Their "true color" would be no
    color at all, which would teach the model to output gray, so we drop them.

    Checking 40k images takes a little while, so the result is saved to a
    text file in the folder and reused next time.

    Args:
        folder     (str): folder containing the .jpg images
        cache_name (str): name of the cache file saved inside that folder

    Returns:
        list[str]: sorted full paths of the color images
    """
    cache_path = os.path.join(folder, cache_name)

    # Reuse the saved list if we already scanned this folder.
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            return [os.path.join(folder, line.strip()) for line in f if line.strip()]

    all_paths = sorted(glob.glob(os.path.join(folder, "*.jpg")))
    rgb_paths = []
    for path in all_paths:
        # Image.open only reads the file header here (fast); the pixels aren't decoded.
        with Image.open(path) as img:
            if img.mode == "RGB":
                rgb_paths.append(path)

    print(f"[dataset] {folder}: {len(rgb_paths)} color images "
          f"(skipped {len(all_paths) - len(rgb_paths)} non-RGB)")

    # Save just the file names, so the cache still works if the project folder moves.
    with open(cache_path, "w") as f:
        f.write("\n".join(os.path.basename(p) for p in rgb_paths))

    return rgb_paths


class ColorizationDataset(Dataset):
    """
    PyTorch Dataset that yields (L, ab) training pairs from a folder of photos.

    Each item is produced on the fly:
        load image -> resize + crop to size x size -> (train only) random flip
        -> RGB to Lab -> normalize -> split into L (input) and ab (target)

    Args:
        folder     (str):  folder of .jpg images (e.g. "data/train")
        size       (int):  output height and width in pixels (must be divisible by 16 for the U-Net)
        train      (bool): True  -> random crop + random horizontal flip (data augmentation)
                           False -> center crop, no randomness (for fair, repeatable testing)
        max_images (int or None): use only the first N images. Handy for a quick
                           debug subset, e.g. size=64, max_images=1000.

    Example:
        train_set = ColorizationDataset("data/train", size=128, train=True)
        L, ab = train_set[0]        # L: (1, 128, 128), ab: (2, 128, 128)
    """

    def __init__(self, folder, size=128, train=True, max_images=None):
        self.size = size
        self.train = train
        self.paths = find_color_images(folder)
        if max_images is not None:
            self.paths = self.paths[:max_images]
        if len(self.paths) == 0:
            raise RuntimeError(f"No color .jpg images found in {folder}")

    def __len__(self):
        """Number of images in the dataset (PyTorch's DataLoader needs this)."""
        return len(self.paths)

    def _resize_and_crop(self, img):
        """
        Resize so the SHORTER side equals self.size, then crop a size x size square.

        This keeps the image's proportions (no squashing or stretching).
        Training uses a random crop, so the model sees slightly different
        framings each epoch; testing uses the center crop so results are repeatable.
        """
        w, h = img.size
        scale = self.size / min(w, h)
        new_w, new_h = max(self.size, round(w * scale)), max(self.size, round(h * scale))
        img = img.resize((new_w, new_h), Image.BICUBIC)

        if self.train:
            left = random.randint(0, new_w - self.size)
            top = random.randint(0, new_h - self.size)
        else:
            left = (new_w - self.size) // 2
            top = (new_h - self.size) // 2
        return img.crop((left, top, left + self.size, top + self.size))

    def __getitem__(self, idx):
        """
        Load image number `idx` and return its (L, ab) pair.

        Returns:
            L  (torch.FloatTensor): shape (1, size, size), range ~[-1, 1]   <- model input
            ab (torch.FloatTensor): shape (2, size, size), range ~[-1, 1]   <- target colors
        """
        # 1. Load (convert("RGB") is a safety net; grayscale files were already filtered out).
        with Image.open(self.paths[idx]) as f:
            img = f.convert("RGB")

        # 2. Resize + crop to a square of size x size.
        img = self._resize_and_crop(img)

        # 3. Data augmentation (training only): mirror half the images left-right.
        #    A flipped photo is still a valid photo, so this is free extra variety.
        if self.train and random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)

        # 4. RGB -> Lab. skimage expects floats in [0, 1], so divide the 0-255 pixel values by 255.
        rgb = np.asarray(img, dtype=np.float64) / 255.0     # (H, W, 3)
        lab = rgb2lab(rgb)                                  # (H, W, 3)

        # 5. Normalize and split into input (L) and target (ab).
        L, ab = normalize_lab(lab)                          # (H, W), (H, W, 2)

        # 6. Convert to PyTorch tensors in (channels, height, width) order.
        L = torch.from_numpy(L).float().unsqueeze(0)        # (1, H, W)
        ab = torch.from_numpy(ab).float().permute(2, 0, 1)  # (2, H, W)

        return L, ab


if __name__ == "__main__":
    # ------------------------------------------------------------------
    # Sanity check: run `python utils/dataset.py` from the project folder.
    # Makes sure the preprocessing is reversible BEFORE we train on it.
    # ------------------------------------------------------------------
    import matplotlib.pyplot as plt

    test_set = ColorizationDataset("data/test", size=128, train=False)
    print(f"Test images: {len(test_set)}")

    L, ab = test_set[0]
    print(f"L  shape {tuple(L.shape)},  range [{L.min():.2f}, {L.max():.2f}]")    # expect (1, 128, 128), ~[-1, 1]
    print(f"ab shape {tuple(ab.shape)}, range [{ab.min():.2f}, {ab.max():.2f}]")  # expect (2, 128, 128), inside [-1, 1]

    # Load the same image directly, cropped the same way, to compare against.
    with Image.open(test_set.paths[0]) as f:
        original = np.asarray(test_set._resize_and_crop(f.convert("RGB")), dtype=np.float64) / 255.0

    rebuilt = lab_to_rgb(L, ab)                         # should look identical to the original
    gray = lab_to_rgb(L, torch.zeros_like(ab))          # ab = 0 means "no color": what the model sees

    # Numerical check: average per-pixel difference should be tiny (rounding only).
    print(f"Mean |original - rebuilt| = {np.abs(original - rebuilt).mean():.5f}  (should be < 0.01)")

    # Visual check.
    fig, axes = plt.subplots(1, 3, figsize=(10, 4))
    for ax, im, title in zip(axes, [original, rebuilt, gray],
                             ["Original", "Rebuilt from L + ab", "L only (model input)"]):
        ax.imshow(im)
        ax.set_title(title)
        ax.axis("off")
    plt.tight_layout()
    plt.show()
