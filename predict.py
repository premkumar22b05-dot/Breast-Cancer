"""Prediction on single images or a batch of images, with optional Grad-CAM
visualization and PDF report generation."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import torch
import torch.nn.functional as F

from augmentation import get_eval_transforms
from gradcam import generate_gradcam_overlay
from model import BreastCancerClassifier
from report import generate_pdf_report
from utils import get_device, get_logger

logger = get_logger(__name__)
CLASS_NAMES = ["Benign", "Malignant"]

GRADCAM_DIR = Path("gradcam")
GRADCAM_DIR.mkdir(exist_ok=True)


def load_model(checkpoint_path: str, variant: str, device) -> BreastCancerClassifier:
    model = BreastCancerClassifier(variant=variant, pretrained=False).to(device)
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state["model_state_dict"] if "model_state_dict" in state else state)
    model.eval()
    return model


def preprocess_for_inference(image_path: str, device) -> torch.Tensor:
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    transform = get_eval_transforms()
    tensor = transform(image=image)["image"].unsqueeze(0).to(device)
    return tensor


def predict_single(
    model, image_path: str, device, run_gradcam: bool = False, make_pdf: bool = False
) -> dict:
    """Runs inference (and optionally Grad-CAM + PDF report) for one image."""
    input_tensor = preprocess_for_inference(image_path, device)

    with torch.no_grad():
        logits = model(input_tensor)
        probs = F.softmax(logits, dim=1).squeeze(0)
        class_idx = int(torch.argmax(probs).item())
        confidence = float(probs[class_idx].item()) * 100

    result = {
        "image": image_path,
        "prediction": CLASS_NAMES[class_idx],
        "confidence": confidence,
        "probabilities": {CLASS_NAMES[i]: float(probs[i]) * 100 for i in range(len(CLASS_NAMES))},
    }
    logger.info("%s -> %s (%.2f%%)", image_path, result["prediction"], confidence)

    if run_gradcam or make_pdf:
        # Target the last conv layer feeding the classification head.
        if model.aspp is not None:
            target_layer = model.aspp.project[0]
        elif model.cbam is not None:
            target_layer = model.cbam.spatial_attention.conv
        else:
            target_layer = model.backbone.backbone.blocks[-1]

        original_bgr, overlay_bgr, _ = generate_gradcam_overlay(
            model, target_layer, image_path, input_tensor
        )
        stem = Path(image_path).stem
        original_out = GRADCAM_DIR / f"{stem}_original.png"
        overlay_out = GRADCAM_DIR / f"{stem}_gradcam.png"
        cv2.imwrite(str(original_out), original_bgr)
        cv2.imwrite(str(overlay_out), overlay_bgr)
        result["gradcam_original"] = str(original_out)
        result["gradcam_overlay"] = str(overlay_out)

        if make_pdf:
            pdf_path = generate_pdf_report(
                original_image_path=str(original_out),
                gradcam_image_path=str(overlay_out),
                prediction=result["prediction"],
                confidence=confidence,
            )
            result["pdf_report"] = pdf_path
            logger.info("PDF report saved to %s", pdf_path)

    return result


def predict_batch(model, image_paths: list[str], device, run_gradcam: bool = False) -> list[dict]:
    return [predict_single(model, p, device, run_gradcam=run_gradcam) for p in image_paths]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict on histopathology image(s).")
    parser.add_argument("--image", help="Path to a single image.")
    parser.add_argument("--images-dir", help="Path to a folder of images for batch prediction.")
    parser.add_argument("--checkpoint", default="saved_models/full_best.pt")
    parser.add_argument("--variant", default="full",
                         choices=["efficientnet", "efficientnet_cbam", "efficientnet_cbam_aspp", "full"])
    parser.add_argument("--gradcam", action="store_true")
    parser.add_argument("--pdf", action="store_true")
    args = parser.parse_args()

    device = get_device()
    model = load_model(args.checkpoint, args.variant, device)

    if args.image:
        predict_single(model, args.image, device, run_gradcam=args.gradcam, make_pdf=args.pdf)
    elif args.images_dir:
        paths = [str(p) for p in Path(args.images_dir).glob("*") if p.suffix.lower() in
                 {".png", ".jpg", ".jpeg"}]
        results = predict_batch(model, paths, device, run_gradcam=args.gradcam)
        for r in results:
            print(f"{r['image']}: {r['prediction']} ({r['confidence']:.2f}%)")
    else:
        parser.error("Provide either --image or --images-dir")
