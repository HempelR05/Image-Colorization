# U-Net Image Colorization: Classification vs. L2 Loss, CNN vs. Transformer Bottleneck

CAP 5415 Computer Vision course project (UCF, Fall 2026) by Robert Hempel.

This project trains a U-Net to colorize grayscale images. It predicts the a/b color channels of CIE Lab from the L (lightness) channel. Two design choices are compared on the same U-Net, data and training setup:

- **Loss:** L2 regression on a/b vs. classification over Zhang et al.'s 313 quantized a/b bins (with class rebalancing and annealed-mean decoding)
- **Bottleneck:** a CNN bottleneck (DoubleConv 512→1024) vs. a TransUNet-style transformer bottleneck (64 tokens, 4 transformer encoder layers)

Results are compared with a grayscale baseline and the pretrained model of Zhang et al. (ECCV 2016), using PSNR, SSIM and colorfulness.

## Project structure

```
train.py                  Train one model (L2 or classification, CNN or transformer bottleneck)
evaluate.py               Evaluate trained models: results.csv, gallery, loss curves, temperature plots
run_zhang.py              Run Zhang et al.'s pretrained ECCV16 model on the same test crops (reference only)
make_dataset_figure.py    Figure of training images split into L, a and b channels
models/
  unet.py                 U-Net with a swappable bottleneck
  transformer.py          Transformer bottleneck (hybrid CNN-transformer model)
utils/
  dataset.py              COCO loader, RGB↔Lab conversion and normalization
  color_bins.py           313 ab bins, class rebalancing weights, classification loss, decoding
  pts_in_hull.npy         The 313 bin centers from Zhang et al.
```

## Setup

Tested with Python 3.14 and PyTorch 2.11 (CUDA 12.8) on an RTX 5060 Ti 8 GB, on Windows.

```
pip install -r requirements.txt
```

Install the PyTorch build that matches your GPU from https://pytorch.org if the default one does not work.

## Data

The project uses COCO 2017 (https://cocodataset.org):

- `test2017` (unlabeled) is used as the **training** set → put the images in `data/train/`
- `val2017` is used as the **test** set → put the images in `data/test/`

Grayscale images are found and skipped automatically (40,640 training and 4,990 test images remain). The class rebalancing prior is computed on the first classification run and cached in `data/ab_prior.npy`.

## Training

Each run saves checkpoints to `checkpoints/<name>/` (`best.pth`, `last.pth`) and loss history and sample images to `outputs/<name>/`. Training can be continued with `--resume`.

The main models in the report:

```
python train.py --name cnn_l2     --loss l2  --bottleneck cnn         --lr 2e-4
python train.py --name cnn_cls    --loss cls --bottleneck cnn         --lr 2e-4
python train.py --name hybrid_cls --loss cls --bottleneck transformer --lr 2e-4
```

The additional experiments:

```
python train.py --name cnn_cls_40        --loss cls --bottleneck cnn         --lr 2e-4 --epochs 40
python train.py --name hybrid_cls_40     --loss cls --bottleneck transformer --lr 2e-4 --epochs 40
python train.py --name cnn_cls_lr1e4     --loss cls --bottleneck cnn         --lr 1e-4
python train.py --name hybrid_cls_lr1e4  --loss cls --bottleneck transformer --lr 1e-4
python train.py --name cnn_cls_256       --loss cls --bottleneck cnn         --lr 1e-4 --size 256 --batch-size 8 --epochs 10
python train.py --name hybrid_cls_256    --loss cls --bottleneck transformer --lr 1e-4 --size 256 --batch-size 8 --epochs 10
```

Quick checks: `--overfit` trains on 50 images to make sure the model can learn, and `--debug` runs a short training on 1,000 images.

Defaults: 20 epochs, batch size 32, 128×128 images, Adam, bfloat16 mixed precision.

## Reference model (Zhang et al.)

Zhang et al.'s code is not included. To reproduce the comparison, clone their repository into `external/`:

```
git clone https://github.com/richzhang/colorization external/colorization
python run_zhang.py
python run_zhang.py --size 256 --out-dir outputs/zhang_256/images
```

## Evaluation

```
python evaluate.py --models cnn_l2 cnn_cls hybrid_cls
python evaluate.py --models cnn_cls hybrid_cls --temperature 0.38 0.5 0.7 1.0 --out-dir outputs/eval_temperature
python evaluate.py --models cnn_cls_256 hybrid_cls_256 --size 256 --batch-size 8 --zhang-dir outputs/zhang_256/images --out-dir outputs/eval_256
```

Each run writes `results.csv` (PSNR, SSIM, colorfulness and colorfulness ratio vs. real images), `gallery.png` and `loss_curves.png` to the output folder. With several temperatures it also writes `temperature_tradeoff.png`.

## Main results (4,990 COCO val2017 images, 128×128)

| Method | PSNR | SSIM | Colorfulness vs. real |
|---|---|---|---|
| Grayscale (no color) | 24.58 | 0.915 | 0.00 |
| CNN + L2 | 24.01 | 0.922 | 0.52 |
| CNN + Classification | 20.52 | 0.866 | 1.25 |
| Hybrid + Classification | 19.84 | 0.848 | 1.33 |
| Zhang et al. (pretrained) | 22.22 | 0.905 | 0.92 |

## Credits

- The U-Net is based on the YouTube tutorial "UNET Implementation From Scratch Using Pytorch" by KNOWLEDGE DOCTOR.
- The 313 bin centers (`utils/pts_in_hull.npy`) and the pretrained reference model are from Zhang, Isola and Efros, "Colorful Image Colorization," ECCV 2016 (https://github.com/richzhang/colorization).
- The transformer bottleneck design follows TransUNet (Chen et al., 2021).
