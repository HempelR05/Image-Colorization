"""
color_bins.py
-------------
Classification approach to colorization (CAP 5415 course project).

Instead of predicting one exact a/b color per pixel (L2 regression, which
averages uncertain colors into dull brown), the model predicts a probability
for each of 313 "color bins" covering the a/b color plane. This follows:

    Zhang, Isola, Efros. "Colorful Image Colorization." ECCV 2016.

The 313 bin centers (utils/pts_in_hull.npy) come from the authors' official
repository: https://github.com/richzhang/colorization (resources/pts_in_hull.npy).
Everything else in this file is our own implementation.

Contents:
    1. Bins        - the 313 bin centers and a fast lookup grid
    2. encode_ab   - true a/b color  -> bin number (the classification label)
    3. compute_prior / rebalancing weights - give rare, vivid colors more weight
    4. ClassificationLoss - weighted cross-entropy used by train.py
    5. decode_ab   - 313 predicted scores -> one a/b color (annealed mean)

Run `python utils/color_bins.py` for a self-test.
"""

import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

AB_SCALE = 110.0   # must match utils/dataset.py: ab is stored divided by 110
GRID_STEP = 10     # bin spacing in a/b units (each bin is a 10x10 square)
GRID_MIN = -110    # the lookup grid covers a and b from -110 to +110
GRID_SIZE = 23     # (110 - (-110)) / 10 + 1 grid points per axis

# ===========================================================================
# 1. Bins
# ===========================================================================
# 313 bin centers in real a/b units, shape (313, 2). Each center is a point on
# a 10-unit grid whose square contains colors that real RGB images can have
# ("in gamut"). Squares no real color falls into are left out.
_BINS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pts_in_hull.npy")
BIN_CENTERS = np.load(_BINS_PATH).astype(np.float32)      # (313, 2)
NUM_BINS = len(BIN_CENTERS)                                # 313


def _build_lookup_grid():
    """
    Precompute, for every point on a 23x23 grid covering a,b in [-110, 110],
    the index of the nearest bin center.

    Encoding a pixel then becomes: round its a/b to the nearest grid point,
    and read the bin number from this table. That's much faster and lighter
    on GPU memory than measuring the distance to all 313 bins for every pixel.

    Returns:
        np.ndarray: shape (23, 23), entry [i, j] = bin index for
                    a = -110 + 10*i, b = -110 + 10*j
    """
    coords = GRID_MIN + GRID_STEP * np.arange(GRID_SIZE)                 # -110, -100, ..., 110
    grid_a, grid_b = np.meshgrid(coords, coords, indexing="ij")          # (23, 23) each
    grid_points = np.stack([grid_a.ravel(), grid_b.ravel()], axis=1)     # (529, 2)

    # Distance from every grid point to every bin center -> nearest bin.
    dists = ((grid_points[:, None, :] - BIN_CENTERS[None, :, :]) ** 2).sum(axis=2)  # (529, 313)
    return dists.argmin(axis=1).reshape(GRID_SIZE, GRID_SIZE)


LOOKUP_GRID = _build_lookup_grid()


# ===========================================================================
# 2. Encoding: a/b color -> bin number
# ===========================================================================
def encode_ab(ab):
    """
    Turn true a/b colors into bin numbers (the classification labels).

    Args:
        ab (torch.Tensor): (B, 2, H, W), normalized a/b as produced by the
                           dataset (real a/b divided by 110)

    Returns:
        torch.LongTensor: (B, H, W), each entry a bin index in [0, 312]
    """
    grid = torch.as_tensor(LOOKUP_GRID, device=ab.device)

    real_ab = ab * AB_SCALE                                              # back to real a/b units
    # Position on the 10-unit grid, rounded to the nearest grid point, kept inside the table.
    idx = torch.round((real_ab - GRID_MIN) / GRID_STEP).long().clamp(0, GRID_SIZE - 1)
    return grid[idx[:, 0], idx[:, 1]]                                    # look up bin per pixel


# ===========================================================================
# 3. Class rebalancing
# ===========================================================================
def compute_prior(train_dir, n_images=3000, size=64, seed=0):
    """
    Measure how often each color bin appears in the training images.

    Real photos are dominated by dull colors (sky, walls, ground), so a
    handful of bins near gray cover most pixels while vivid bins are rare.

    A random sample of images is enough to estimate this; 64x64 is used for
    speed (shrinking an image barely changes its color distribution).

    Returns:
        np.ndarray: (313,) probability of each bin, sums to 1
    """
    from torch.utils.data import DataLoader, Subset
    from utils.dataset import ColorizationDataset

    dataset = ColorizationDataset(train_dir, size=size, train=False)
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(dataset), size=min(n_images, len(dataset)), replace=False)
    loader = DataLoader(Subset(dataset, indices.tolist()), batch_size=64, num_workers=0)

    counts = torch.zeros(NUM_BINS, dtype=torch.float64)
    for i, (_, ab) in enumerate(loader):
        labels = encode_ab(ab)
        counts += torch.bincount(labels.flatten(), minlength=NUM_BINS).double()
        if i % 10 == 0:
            print(f"  [prior] {i * 64}/{len(indices)} images")

    return (counts / counts.sum()).numpy()


def rebalancing_weights(prior, lam=0.5, sigma=5.0):
    """
    Turn the bin frequencies into per-bin loss weights (Zhang et al., Eq. 4).

    1. Smooth the prior with a Gaussian (sigma = 5 a/b units), so bins that
       happened to get few samples don't get extreme weights.
    2. Mix with a uniform distribution:  w = 1 / ((1 - lam) * p + lam / Q)
       - lam = 0   -> weights fully inverse to frequency (rare colors dominate)
       - lam = 1   -> all weights equal (no rebalancing)
       - lam = 0.5 -> the paper's middle ground
    3. Normalize so the average weight over real pixels is 1, which keeps the
       loss on the same overall scale as unweighted cross-entropy.

    Returns:
        np.ndarray: (313,) weight for each bin
    """
    # Gaussian smoothing over neighboring bins (distance measured in a/b units).
    dists_sq = ((BIN_CENTERS[:, None, :] - BIN_CENTERS[None, :, :]) ** 2).sum(axis=2)
    kernel = np.exp(-dists_sq / (2 * sigma ** 2))
    smoothed = kernel @ prior
    smoothed /= smoothed.sum()

    weights = 1.0 / ((1 - lam) * smoothed + lam / NUM_BINS)
    weights /= (smoothed * weights).sum()       # expected weight over the data = 1
    return weights.astype(np.float32)


# ===========================================================================
# 4. The loss used by train.py
# ===========================================================================
class ClassificationLoss(nn.Module):
    """
    Class-rebalanced cross-entropy over the 313 color bins.

    For every pixel:
        label = encode_ab(true ab)                      (which bin is correct)
        loss  = weight[label] * -log(softmax(scores)[label])

    then averaged over all pixels in the batch.

    Called like the MSE loss:  loss = loss_fn(preds, ab)
        preds: (B, 313, H, W) raw scores (logits) from the U-Net
        ab   : (B, 2, H, W)   true normalized a/b from the dataset

    Args:
        train_dir  (str): training images, used to measure color frequencies
        prior_path (str): where the measured frequencies are cached; measured
                          once (about a minute), then reused for every run
        lam      (float): rebalancing strength (see rebalancing_weights)
    """

    def __init__(self, train_dir="data/train", prior_path="data/ab_prior.npy", lam=0.5):
        super().__init__()
        if os.path.exists(prior_path):
            prior = np.load(prior_path)
        else:
            print(f"[color_bins] Measuring color frequencies in {train_dir} (one time only)...")
            prior = compute_prior(train_dir)
            np.save(prior_path, prior)
            print(f"[color_bins] Saved to {prior_path}")

        weights = rebalancing_weights(prior, lam=lam)
        print(f"[color_bins] Rebalancing weights: min {weights.min():.2f}, max {weights.max():.2f}")

        # A buffer moves with .to(device) and is saved with the module, but is not trained.
        self.register_buffer("weights", torch.from_numpy(weights))

    def forward(self, preds, ab):
        """Return the average rebalanced cross-entropy over all pixels."""
        if self.weights.device != preds.device:     # train.py doesn't move the loss to the GPU
            self.weights = self.weights.to(preds.device)

        labels = encode_ab(ab)                                          # (B, H, W)
        pixel_loss = F.cross_entropy(preds, labels, reduction="none")   # (B, H, W)
        return (pixel_loss * self.weights[labels]).mean()


# ===========================================================================
# 5. Decoding: 313 scores -> one a/b color (annealed mean)
# ===========================================================================
def decode_ab(preds, temperature=0.38):
    """
    Convert the model's 313 scores per pixel into one a/b color.

    Two simple options both fail:
      - most likely bin only (the "mode"): vivid but blotchy, colors jump at edges
      - probability-weighted average (the "mean"): smooth but dull, the same
        averaging problem as L2
    The annealed mean sits between them: divide the scores by a temperature
    T < 1 before the softmax, which sharpens the distribution toward its peak,
    THEN take the weighted average. T = 0.38 is the value from the paper.
      T = 1 -> plain mean,  T -> 0 -> mode.

    Args:
        preds (torch.Tensor): (B, 313, H, W) raw scores from the model
        temperature (float):  annealing temperature

    Returns:
        torch.Tensor: (B, 2, H, W) normalized a/b (divided by 110), same
                      format as the dataset, ready for lab_to_rgb
    """
    centers = torch.as_tensor(BIN_CENTERS, device=preds.device)            # (313, 2)
    probs = F.softmax(preds.float() / temperature, dim=1)                   # (B, 313, H, W)
    ab = torch.einsum("bqhw,qc->bchw", probs, centers)                      # weighted average color
    return ab / AB_SCALE


# ===========================================================================
# Self-test
# ===========================================================================
if __name__ == "__main__":
    # Run from the project folder: python utils/color_bins.py
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    print(f"Bins: {NUM_BINS}, a range [{BIN_CENTERS[:, 0].min():.0f}, {BIN_CENTERS[:, 0].max():.0f}], "
          f"b range [{BIN_CENTERS[:, 1].min():.0f}, {BIN_CENTERS[:, 1].max():.0f}]")

    # 1. Encoding a bin's own center must give back that bin.
    ab = torch.from_numpy(BIN_CENTERS / AB_SCALE).T.reshape(1, 2, NUM_BINS, 1)
    assert (encode_ab(ab).flatten() == torch.arange(NUM_BINS)).all()
    print("encode_ab: every bin center maps to itself  OK")

    # 2. A very confident prediction must decode back to that bin's color.
    labels = encode_ab(ab)
    confident = F.one_hot(labels, NUM_BINS).permute(0, 3, 1, 2).float() * 20.0
    err = (decode_ab(confident) * AB_SCALE - ab * AB_SCALE).abs().max().item()
    print(f"decode_ab: confident prediction -> max error {err:.4f} a/b units (should be ~0)  OK")

    # 3. Loss on real data: perfect predictions score low, uninformed ones high.
    from utils.dataset import ColorizationDataset
    loss_fn = ClassificationLoss()
    L, ab = ColorizationDataset("data/test", size=64, train=False, max_images=4)[0]
    ab = ab[None]
    perfect = F.one_hot(encode_ab(ab), NUM_BINS).permute(0, 3, 1, 2).float() * 20.0
    uniform = torch.zeros(1, NUM_BINS, 64, 64)
    print(f"Loss, near-perfect prediction: {loss_fn(perfect, ab).item():.4f} (should be ~0)")
    print(f"Loss, uniform guess:           {loss_fn(uniform, ab).item():.4f} (should be about ln(313) = 5.75)")
