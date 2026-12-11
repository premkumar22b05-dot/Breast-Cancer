# BreastCancerAI

An explainable deep learning framework for early detection of lobular breast cancer
from histopathological images, combining **EfficientNet-B3**, **CBAM**, **ASPP**, and a
**Vision Transformer (ViT)** classification head, with **Grad-CAM** explainability and a
Flask-based clinical dashboard.

> ⚠️ **Implementation note**: the pipeline is built entirely in **PyTorch** (using `timm`
> for the EfficientNet-B3 and ViT backbones) rather than mixing TensorFlow/Keras and
> PyTorch, since combining custom attention/ASPP modules across two frameworks in one
> forward pass isn't practical. Everything else in the spec (CBAM, ASPP, ViT, Grad-CAM,
> Flask dashboard, PDF reports) is implemented as described.

## Features

- Automatic dataset loading from a BreaKHis-style folder structure (`benign/` /
  `malignant/`, optionally split further by magnification `40X/100X/200X/400X`)
- Preprocessing (resize to 224×224, RGB conversion, normalization, corrupt-image removal)
- Albumentations-based augmentation (rotation, flips, brightness/contrast, zoom, crop, shift)
- EfficientNet-B3 backbone (ImageNet pretrained, freeze/fine-tune support)
- CBAM (channel + spatial attention)
- ASPP (atrous rates 1, 6, 12, 18) for multi-scale feature learning
- Vision Transformer classification head
- Grad-CAM explainability with heatmap overlay
- Full metric suite: accuracy, precision, recall, specificity, sensitivity, F1, ROC/AUC,
  confusion matrix, classification report
- Ablation comparison: EfficientNet vs +CBAM vs +CBAM+ASPP vs +CBAM+ASPP+ViT
- Flask dashboard (Home / About / Upload / Predict / Reports / Contact)
- Automatic hospital-style PDF report generation (ReportLab)
- CPU / CUDA / Apple MPS auto-detection
- Early stopping, LR scheduling, checkpointing, resume-from-checkpoint, mixed precision

## Architecture

```
Input Image (224x224x3)
        │
   EfficientNet-B3  (ImageNet pretrained backbone)
        │
       CBAM          (channel attention -> spatial attention)
        │
       ASPP          (dilation rates 1, 6, 12, 18, merged)
        │
  Vision Transformer  (patch-embeds the fused feature map, classifies)
        │
   Benign / Malignant + confidence
        │
     Grad-CAM         (explainability heatmap)
```

## Project Structure

```
BreastCancerAI/
├── dataset/                 # put BreaKHis-style images here (benign/, malignant/)
├── models/                  # architecture definitions live in the repo root; this
│                             #   folder is used for exported/quantized model artifacts
├── saved_models/             # best.pt, last.pt, history.json
├── gradcam/                  # generated Grad-CAM overlays
├── reports/                  # generated PDF reports
├── static/                  # CSS / JS for the Flask dashboard
├── templates/                # Jinja2 HTML templates
├── uploads/                  # user-uploaded images (Flask)
├── utils/                    # seeding, logging helpers
├── dataset_loader.py
├── preprocessing.py
├── augmentation.py
├── cbam.py
├── aspp.py
├── efficientnet.py
├── vit.py
├── model.py                  # wires EfficientNet -> CBAM -> ASPP -> ViT together
├── gradcam.py
├── evaluation.py
├── report.py
├── train.py
├── predict.py
├── app.py
├── requirements.txt
└── README.md
```

## Dataset

Download **BreaKHis** from Kaggle:
https://www.kaggle.com/datasets/ambarish/breakhis

Arrange it as:

```
dataset/
    benign/
        img1.png
        ...
    malignant/
        img1.png
        ...
```

If your download is organized by magnification (40X/100X/200X/400X), `dataset_loader.py`
will automatically flatten and merge those folders while preserving the benign/malignant
label — just point `DATASET_DIR` at the top-level folder.

## Installation

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Training

```bash
python train.py --data-dir dataset --epochs 50 --batch-size 16 --resume auto
```

Key flags:
- `--freeze-backbone` (default true) — freeze EfficientNet-B3 initially
- `--unfreeze-at EPOCH` — unfreeze backbone for fine-tuning at a given epoch
- `--resume auto|path/to.pt` — resume from the last checkpoint
- `--amp` — enable mixed-precision training (auto-enabled on CUDA if available)

Training produces, under `saved_models/`:
- `best.pt`, `last.pt`
- `history.json` (per-epoch loss/accuracy)
- accuracy/loss curves, ROC curve, and confusion matrix PNGs under `reports/figures/`

## Evaluation / Ablation

```bash
python evaluation.py --data-dir dataset --checkpoint saved_models/best.pt --ablation
```

Prints an ablation comparison table:

| Configuration                        | Accuracy | F1   | AUC  |
|---------------------------------------|----------|------|------|
| EfficientNet-B3                       | ...      | ...  | ...  |
| EfficientNet-B3 + CBAM                | ...      | ...  | ...  |
| EfficientNet-B3 + CBAM + ASPP         | ...      | ...  | ...  |
| EfficientNet-B3 + CBAM + ASPP + ViT   | ...      | ...  | ...  |

## Prediction (CLI)

```bash
python predict.py --image path/to/image.png --checkpoint saved_models/best.pt --gradcam --pdf
```

## Web Application

```bash
python app.py
```

Then open http://localhost:5000 — upload a histopathology image, get a prediction,
confidence score, Grad-CAM overlay, and a downloadable PDF report.

## Results

Populate this section with your own numbers after training on BreaKHis — accuracy,
F1, AUC, and confusion matrix for the final EfficientNet-B3+CBAM+ASPP+ViT model, plus
the ablation table above.

## Future Scope

- Multi-class subtype classification (ductal vs lobular carcinoma subtypes)
- Semi-supervised learning to leverage unlabeled histopathology slides
- Model distillation for edge/mobile deployment
- Integration with whole-slide image (WSI) viewers

## License

MIT License — for academic/research use. Not a certified diagnostic device; not for
clinical use without regulatory validation.
