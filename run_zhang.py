"""
run_zhang.py
------------
Run the pretrained reference model from Zhang et al., "Colorful Image
Colorization" (ECCV 2016), on our test set, so it can be compared with our
own models in evaluate.py (CAP 5415 course project).

The model and weights are the authors' official release, used unmodified:
    https://github.com/richzhang/colorization
This script only feeds it our test images and saves its outputs.

Setup (once):
    git clone https://github.com/richzhang/colorization external/colorization

Run:
    python run_zhang.py
    -> outputs/zhang/images/<test image name>.png   (picked up automatically by evaluate.py)

Fairness: every image goes through exactly the same 128x128 center crop as in
our own evaluation (utils/dataset.py, train=False). The pretrained model was
trained on ImageNet at 256x256, so (as in the authors' demo) the L channel is
resized to 256x256 for the model, and the predicted colors are resized back
to 128x128 and combined with the original L channel.
"""

import argparse
import os
import sys
import types

import numpy as np
import torch
from PIL import Image

from utils.dataset import ColorizationDataset


def parse_args():
    p = argparse.ArgumentParser(description="Run Zhang et al. (ECCV 2016) on the test set.")
    p.add_argument("--repo", default="external/colorization", help="Where the authors' repo was cloned")
    p.add_argument("--test-dir", default="data/test")
    p.add_argument("--size", type=int, default=128, help="Must match the size used in evaluate.py")
    p.add_argument("--out-dir", default="outputs/zhang/images")
    p.add_argument("--max-images", type=int, default=None, help="Only the first N images (quick check)")
    return p.parse_args()


def import_colorizers(repo):
    """
    Import the authors' `colorizers` package from the cloned repo.

    Their util.py imports IPython (only used for debugging). If IPython isn't
    installed, a tiny stand-in is registered so the import still works.
    """
    if not os.path.isdir(os.path.join(repo, "colorizers")):
        sys.exit(f"Can't find {repo}/colorizers. Clone it first:\n"
                 f"  git clone https://github.com/richzhang/colorization {repo}")
    try:
        import IPython  # noqa: F401
    except ImportError:
        sys.modules["IPython"] = types.SimpleNamespace(embed=lambda *a, **k: None)
    sys.path.insert(0, repo)
    import colorizers
    return colorizers


def main():
    args = parse_args()
    colorizers = import_colorizers(args.repo)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Pretrained ECCV 2016 model (weights download automatically the first time, ~130 MB).
    model = colorizers.eccv16(pretrained=True).eval().to(device)

    # Same test images and same center crops as our own evaluation.
    dataset = ColorizationDataset(args.test_dir, size=args.size, train=False, max_images=args.max_images)
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"Colorizing {len(dataset)} test images -> {args.out_dir}")

    with torch.no_grad():
        for i, path in enumerate(dataset.paths):
            # 1. Load and crop exactly like ColorizationDataset does for testing.
            with Image.open(path) as f:
                img = np.asarray(dataset._resize_and_crop(f.convert("RGB")))     # (128, 128, 3) uint8

            # 2. Authors' preprocessing: L at original size (128) and resized to 256 for the model.
            tens_l_orig, tens_l_rs = colorizers.preprocess_img(img, HW=(256, 256))

            # 3. Predict a/b at 256x256, then resize back and combine with the original L.
            out_ab = model(tens_l_rs.to(device)).cpu()
            rgb = colorizers.postprocess_tens(tens_l_orig, out_ab)              # (128, 128, 3), [0, 1]

            # 4. Save with the same name as the test image, so evaluate.py can match them up.
            name = os.path.splitext(os.path.basename(path))[0] + ".png"
            Image.fromarray((np.clip(rgb, 0, 1) * 255).round().astype(np.uint8)).save(
                os.path.join(args.out_dir, name))

            if i % 500 == 0:
                print(f"  {i}/{len(dataset)}")

    print("Done. Run `python evaluate.py` to include Zhang et al. in the results.")


if __name__ == "__main__":
    main()
