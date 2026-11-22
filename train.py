"""
train.py
--------
Training script for the image colorization models (CAP 5415 course project).

One script trains every model in the project; command-line arguments choose
which experiment to run, so the code never has to be edited between runs:

    # quick bug checks
    python train.py --name overfit_test --overfit
    python train.py --name debug_l2 --debug

    # the real experiments
    python train.py --name cnn_l2      --loss l2  --bottleneck cnn
    python train.py --name cnn_cls     --loss cls --bottleneck cnn
    python train.py --name hybrid_cls  --loss cls --bottleneck transformer

    # continue a run that stopped early
    python train.py --name cnn_l2 --resume

Results go to:
    checkpoints/<name>/   last.pth (latest, for resuming), best.pth (lowest validation loss)
    outputs/<name>/       loss_history.csv, samples/epoch_XXX.png
"""

import argparse
import csv
import os
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset

from models.unet import UNet
from utils.dataset import ColorizationDataset, lab_to_rgb


# Args---------------------------------------------
def parse_args():
    """
    Read the experiment settings from the command line.

    Every option has a default, so `python train.py --name test` works on its own.
    Run `python train.py --help` to see them all.
    """
    p = argparse.ArgumentParser(description="Train a U-Net colorization model.")

    # --- which experiment ---
    p.add_argument("--name", required=True,
                   help="Run name; used for the checkpoints/<name> and outputs/<name> folders")
    p.add_argument("--loss", choices=["l2", "cls"], default="l2",
                   help="l2 = regress a/b values (MSE); cls = classify into 313 color bins")
    p.add_argument("--bottleneck", choices=["cnn", "transformer"], default="cnn",
                   help="Bottleneck type in the U-Net (transformer = hybrid model)")

    # --- training settings ---
    p.add_argument("--epochs", type=int, default=20, help="Passes over the training set")
    p.add_argument("--batch-size", type=int, default=32, help="Images per training step")
    p.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate")
    p.add_argument("--size", type=int, default=128, help="Image size in pixels (divisible by 16)")
    p.add_argument("--val-images", type=int, default=500,
                   help="Test images used to check progress after each epoch (full test set is for evaluate.py)")
    p.add_argument("--workers", type=int, default=4, help="Background processes that load images")
    p.add_argument("--seed", type=int, default=42, help="Random seed, for repeatable runs")
    p.add_argument("--print-every", type=int, default=100, help="Print the training loss every N batches")
    p.add_argument("--resume", action="store_true",
                   help="Continue from checkpoints/<name>/last.pth instead of starting over")

    # --- data folders ---
    p.add_argument("--train-dir", default="data/train")
    p.add_argument("--test-dir", default="data/test")

    # --- quick test modes ---
    p.add_argument("--debug", action="store_true",
                   help="Small fast run: 1000 train images at 64x64, 2 epochs")
    p.add_argument("--overfit", action="store_true",
                   help="Bug check: train on 50 images until the model memorizes them")

    args = p.parse_args()

    # Quick-test modes override a few settings.
    if args.debug:
        args.size, args.epochs, args.val_images = 64, 2, 100
    if args.overfit:
        args.size, args.epochs, args.batch_size, args.print_every = 64, 200, 10, 1000

    return args


# Setup---------------------------------------------
def set_seed(seed):
    """
    Fix every random number generator, so running the same command twice
    gives nearly the same result. Differences between models should come
    from the models, not from luck.
    """
    random.seed(seed)                 # Python's random (used for crops/flips in the dataset)
    np.random.seed(seed)              # NumPy
    torch.manual_seed(seed)           # PyTorch on the CPU (e.g. initial weights)
    torch.cuda.manual_seed_all(seed)  # PyTorch on the GPU


def setup(args):
    """
    Prepare the GPU, random seeds, and output folders for the experiment.

    Returns:
        device   (torch.device): "cuda" if a GPU is available, else "cpu"
        ckpt_dir (str): where model weights are saved
        out_dir  (str): where the loss log and sample images are saved
    """
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        # Let cuDNN pick the fastest convolution algorithms for our fixed image size
        torch.backends.cudnn.benchmark = True
    else:
        print("WARNING: no GPU found, training on CPU will be very slow.")

    ckpt_dir = os.path.join("checkpoints", args.name)
    out_dir = os.path.join("outputs", args.name)
    os.makedirs(ckpt_dir, exist_ok=True)   # exist_ok: no error if the folder is already there
    os.makedirs(os.path.join(out_dir, "samples"), exist_ok=True)

    return device, ckpt_dir, out_dir


def autocast(device):
    """
    Mixed-precision context: runs most of the model in bfloat16 on the GPU
    (about 2x faster, half the memory) while keeping full precision where it matters.

    bfloat16 has the same number range as normal float32, so unlike float16 it
    doesn't need a GradScaler to stop small gradients from rounding to zero.
    Turned off automatically on the CPU.
    """
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                          enabled=(device.type == "cuda"))


# Data---------------------------------------------
def build_dataloaders(args, device):
    """Create the PyTorch DataLoader objects for training and validation."""

    if args.overfit:
        # Overfit test: the same 50 images for training and validation, with no augmentation,
        # so the model can memorize them perfectly.
        train_set = ColorizationDataset(args.train_dir, size=args.size, train=False, max_images=50)
        val_set = train_set
    else:
        max_train = 1000 if args.debug else None
        train_set = ColorizationDataset(args.train_dir, size=args.size, train=True, max_images=max_train)

        # Validation: a fixed slice of the test set, center-cropped so the score is comparable
        # from epoch to epoch.
        full_test = ColorizationDataset(args.test_dir, size=args.size, train=False)
        val_set = Subset(full_test, range(min(args.val_images, len(full_test))))

    print(f"Train images: {len(train_set)} | Validation images: {len(val_set)} | Size: {args.size}x{args.size}")

    # pin_memory speeds up copying batches to the GPU.
    # persistent_workers keeps the loader processes alive between epochs (faster on Windows).
    loader_kwargs = dict(
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.workers > 0),
    )

    train_loader = DataLoader(
        train_set,
        shuffle=True,     # different order every epoch, so the model can't learn the sequence
        drop_last=True,   # skip a smaller final batch to keep BatchNorm statistics stable
        **loader_kwargs,
    )
    val_loader = DataLoader(val_set, shuffle=False, **loader_kwargs)

    return train_loader, val_loader


# Model---------------------------------------------
def build_model(args, device):
    """Create the U-Net with the right number of output channels and bottleneck type."""

    out_channels = 2 if args.loss == "l2" else 313
    if args.bottleneck == "cnn":
        bottleneck = None                       # None -> UNet uses its default CNN bottleneck
    elif args.bottleneck == "transformer":
        from models.transformer import TransformerBottleneck
        bottleneck = TransformerBottleneck(in_channels=512, out_channels=1024)
    else:
        raise ValueError(f"Unknown bottleneck type: {args.bottleneck}")

    model = UNet(in_channels=1, out_channels=out_channels, bottleneck=bottleneck)
    model.to(device)

    # Print the parameter count (needed in the report to compare model sizes)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {args.bottleneck} bottleneck, {out_channels} outputs, {n_params:,} parameters")

    return model


# Loss---------------------------------------------
def build_loss(args):
    """Return the loss function for the experiment."""
    if args.loss == "l2":
        return torch.nn.MSELoss()   # average squared difference between predicted and true ab
    elif args.loss == "cls":
        from utils.color_bins import ClassificationLoss
        return ClassificationLoss()
    else:
        raise ValueError(f"Unknown loss type: {args.loss}")


def predict_ab(args, preds):
    """
    Turn the model's raw output into a/b color values.
    """
    if args.loss == "l2":
        return preds
    from utils.color_bins import decode_ab
    return decode_ab(preds)


# Optimizer---------------------------------------------
def build_optimizer(args, model):
    """Return the optimizer for the experiment."""
    return torch.optim.Adam(model.parameters(), lr=args.lr)


# Train Loop---------------------------------------------
def train_one_epoch(args, model, loss_fn, optimizer, train_loader, device):
    """
    Run one epoch of training and return the average loss per image.
    """
    model.train()  # training mode: BatchNorm uses the current batch's statistics
    total_loss = 0.0

    for batch_idx, (L, ab) in enumerate(train_loader):
        # non_blocking lets the copy to the GPU overlap with computation (works with pin_memory)
        L, ab = L.to(device, non_blocking=True), ab.to(device, non_blocking=True)

        optimizer.zero_grad()  # reset gradients from the previous step

        with autocast(device):
            preds = model(L)                    # forward pass
        loss = loss_fn(preds.float(), ab)       # compute the loss in full precision

        loss.backward()   # backpropagation: how should each weight change?
        optimizer.step()  # update the weights

        total_loss += loss.item()
        if batch_idx % args.print_every == 0:
            print(f"  Batch {batch_idx}/{len(train_loader)}: loss = {loss.item():.4f}")

    return total_loss / len(train_loader)


# Validation---------------------------------------------
def validate(args, model, loss_fn, val_loader, device):
    """
    Run the model on the validation set and return the average loss.

    Returns:
        float: average loss per image on the validation set
    """
    model.eval()  # evaluation mode: BatchNorm uses the statistics learned during training
    total_loss = 0.0

    with torch.no_grad():  # no gradients needed: faster and uses less memory
        for L, ab in val_loader:
            L, ab = L.to(device, non_blocking=True), ab.to(device, non_blocking=True)
            with autocast(device):
                preds = model(L)
            loss = loss_fn(preds.float(), ab)
            total_loss += loss.item() * L.size(0)  # loss is a batch average, so weight by batch size

    return total_loss / len(val_loader.dataset)


# Saving---------------------------------------------
def save_checkpoint(path, model, optimizer, epoch, best_val, args):
    """
    Save everything needed to evaluate the model or resume training.

    Stores the model weights, the optimizer state (Adam keeps running averages
    that matter when resuming), the epoch, the best validation loss so far,
    and the settings used, so you can always tell how a checkpoint was trained.
    """
    torch.save({
        "epoch": epoch,
        "best_val": best_val,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "args": vars(args),
    }, path)


def load_checkpoint(path, model, optimizer, device):
    """
    Restore a checkpoint saved by save_checkpoint.

    Returns:
        (int, float): the epoch it was saved at, and the best validation loss so far
    """
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    return ckpt["epoch"], ckpt["best_val"]


def log_losses(csv_path, epoch, train_loss, val_loss):
    """
    Append one row (epoch, train_loss, val_loss) to the loss history CSV.
    Used later to plot the loss curves for the report.
    """
    new_file = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["epoch", "train_loss", "val_loss"])
        writer.writerow([epoch, f"{train_loss:.6f}", f"{val_loss:.6f}"])


def save_samples(args, model, sample_batch, device, path):
    """
    Save a picture grid showing how the model is doing on a few fixed images.

    One row per image:   grayscale input | model prediction | ground truth

    The same images are used every epoch, so you can flip through
    outputs/<name>/samples/ and watch the colors improve.
    """
    L, ab = sample_batch
    model.eval()
    with torch.no_grad(), autocast(device):
        preds = model(L.to(device))
    pred_ab = predict_ab(args, preds.float()).cpu()

    gray = lab_to_rgb(L, torch.zeros_like(ab))    # (N, H, W, 3), values in [0, 1]
    pred = lab_to_rgb(L, pred_ab)
    true = lab_to_rgb(L, ab)

    rows = [np.concatenate([g, p, t], axis=1) for g, p, t in zip(gray, pred, true)]
    grid = np.concatenate(rows, axis=0)            # stack the rows vertically
    Image.fromarray((grid * 255).round().astype(np.uint8)).save(path)


# Main---------------------------------------------
def main():
    """Entry point: run each stage of training in order."""
    args = parse_args()
    device, ckpt_dir, out_dir = setup(args)
    train_loader, val_loader = build_dataloaders(args, device)
    model = build_model(args, device)
    loss_fn = build_loss(args)
    optimizer = build_optimizer(args, model)

    last_path = os.path.join(ckpt_dir, "last.pth")
    best_path = os.path.join(ckpt_dir, "best.pth")
    csv_path = os.path.join(out_dir, "loss_history.csv")

    # Resume from the latest checkpoint if asked to; otherwise start fresh.
    start_epoch, best_val = 1, float("inf")
    if args.resume and os.path.exists(last_path):
        last_epoch, best_val = load_checkpoint(last_path, model, optimizer, device)
        start_epoch = last_epoch + 1
        print(f"Resumed from epoch {last_epoch} (best val loss so far {best_val:.4f})")
    elif os.path.exists(csv_path):
        os.remove(csv_path)   # fresh run with a reused name: start a new loss history

    # A fixed set of up to 4 validation images for the sample grids (same every epoch).
    sample_batch = next(iter(DataLoader(val_loader.dataset, batch_size=4, shuffle=False)))

    for epoch in range(start_epoch, args.epochs + 1):
        print(f"\n=== Epoch {epoch}/{args.epochs} ===")
        train_loss = train_one_epoch(args, model, loss_fn, optimizer, train_loader, device)
        val_loss = validate(args, model, loss_fn, val_loader, device)
        print(f"Epoch {epoch}: train loss {train_loss:.4f} | val loss {val_loss:.4f}")

        log_losses(csv_path, epoch, train_loss, val_loss)

        # In overfit mode (200 short epochs), only save pictures every 20 epochs.
        if not args.overfit or epoch % 20 == 0 or epoch == args.epochs:
            save_samples(args, model, sample_batch, device,
                         os.path.join(out_dir, "samples", f"epoch_{epoch:03d}.png"))

        # Keep the best model separately: this is the one evaluate.py will use.
        if val_loss < best_val:
            best_val = val_loss
            save_checkpoint(best_path, model, optimizer, epoch, best_val, args)
            print(f"  New best model (val loss {best_val:.4f}) -> {best_path}")

        # Always overwrite last.pth with the latest state, so a crash can be resumed.
        save_checkpoint(last_path, model, optimizer, epoch, best_val, args)

    print(f"\nDone. Best val loss: {best_val:.4f}. Results in {out_dir}/ and {ckpt_dir}/")


# On Windows, DataLoader workers start fresh Python processes that re-import
# this file. This guard stops them from re-running the training themselves.
if __name__ == "__main__":
    main()
