"""
Measures parameter count and inference latency of your CAVE-Net model.

Run from E:\\BreastCancer\\BreastCancerAI:
    python measure_params_latency.py
    python measure_params_latency.py --ckpt saved_models\\full_best.pt --runs 100
"""
import argparse, platform, time
import numpy as np
import torch
from model import BreastCancerClassifier        # class found in your model.py

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default=r"saved_models\full_best.pt")
ap.add_argument("--runs", type=int, default=100)
a = ap.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load checkpoint and build the model with the same variant it was trained with
ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
variant = ck.get("variant", "full")
model = BreastCancerClassifier(num_classes=2, variant=variant, pretrained=False)
model.load_state_dict(ck["model_state_dict"])
model.to(device).eval()

# ---- Parameter count ----
total = sum(p.numel() for p in model.parameters())
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\nCheckpoint : {a.ckpt}")
print(f"Variant    : {variant} | epoch {ck.get('epoch')} | best_val_loss {ck.get('best_val_loss')}")
print(f"\nTotal parameters     : {total:,} ({total / 1e6:.2f} M)")
print(f"Trainable (as loaded): {trainable:,}")
print(f"Model size (fp32)    : {total * 4 / 1024**2:.1f} MB")
print("\nPer component:")
for name, child in model.named_children():
    n = sum(p.numel() for p in child.parameters())
    if n:
        print(f"  {name:<20} {n:>12,}  ({100 * n / total:.1f}%)")

# ---- Inference latency (batch size 1, 224x224) ----
x = torch.randn(1, 3, 224, 224, device=device)
with torch.no_grad():
    for _ in range(10):                      # warm-up, not counted
        model(x)
    times = []
    for _ in range(a.runs):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)

times = np.array(times)
print(f"\nLatency (batch 1, {a.runs} runs, model forward only)")
print(f"  Device   : {device} | torch {torch.__version__} | threads {torch.get_num_threads()}")
print(f"  CPU      : {platform.processor()}")
print(f"  Mean     : {times.mean():.1f} ms")
print(f"  Median   : {np.median(times):.1f} ms")
print(f"  P95      : {np.percentile(times, 95):.1f} ms")
print(f"  Min/Max  : {times.min():.1f} / {times.max():.1f} ms")