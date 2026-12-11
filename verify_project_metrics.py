"""
verify_project_metrics.py
Checks which of the 8 report items are really available from your code/data.

Run:
  python verify_project_metrics.py --data_dir path/to/BreaKHis --ckpt best_model.pth
Optional:
  --split_csv splits.csv   (columns: path,split  with split in train/val/test)
  --ablation_json ablation_results.json

ASSUMPTIONS (change if different in your project):
  * BreaKHis file names look like: SOB_M_DC-14-2523-100-001.png
  * label: B -> 0 (benign), M -> 1 (malignant)
  * model class: from model import CAVENet ; checkpoint = state_dict
"""
import argparse, glob, json, os, re, time
import numpy as np, pandas as pd, torch
from PIL import Image
from torchvision import transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)

NAME_RE = re.compile(r"SOB_([BM])_([A-Za-z]+)-(\d+-\w+?)-(\d+)-(\d+)\.", re.I)
status = {}


MAG_RE = re.compile(r"(?<!\d)(40|100|200|400)\s*[xX]?(?!\d)")


def parse_dataset(data_dir):
    if not os.path.isdir(data_dir):
        raise SystemExit(f"ERROR: data_dir does not exist: {data_dir}")
    exts = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
    files = [p for p in glob.glob(os.path.join(data_dir, "**", "*"), recursive=True)
             if p.lower().endswith(exts)]
    print(f"Image files found under data_dir: {len(files)}")
    if not files:
        raise SystemExit("ERROR: no image files found. Check --data_dir (it must be the "
                         "folder that contains the images, directly or in sub-folders).")
    print("Sample paths:")
    for p in files[:5]:
        print("  ", p)

    rows, fallback = [], 0
    for p in files:
        m = NAME_RE.search(os.path.basename(p))
        low = p.lower().replace("\\", "/")
        if m:                                           # standard BreaKHis file name
            cls, sub, slide, mag, _ = m.groups()
            rows.append(dict(path=p, label=int(cls.upper() == "M"), subtype=sub.upper(),
                             patient=slide, mag=int(mag)))
            continue
        # fallback: read label / magnification from folder or file name
        if "malignant" in low:
            label = 1
        elif "benign" in low:
            label = 0
        else:
            continue
        mm = MAG_RE.search(low)
        rows.append(dict(path=p, label=label, subtype="UNKNOWN", patient="unknown",
                         mag=int(mm.group(1)) if mm else -1))
        fallback += 1

    print(f"Usable images: {len(rows)} (standard names: {len(rows) - fallback}, "
          f"folder-name fallback: {fallback})")
    if fallback:
        print("WARNING: file names are not in BreaKHis format, so patient IDs and subtypes "
              "are unknown. Patient counts and the leakage check will NOT be valid.")
    if not rows:
        raise SystemExit("ERROR: images found, but neither the file names nor the folder "
                         "names contain benign/malignant. Send me 5 sample file paths.")
    return pd.DataFrame(rows)


def check_counts(df):
    # Items 7 and 8: patient counts and per-magnification counts
    print("\n== Dataset counts ==")
    print("Total images      :", len(df))
    print("Unique patients*  :", df.patient.nunique(), "(*slide ID used as patient ID)")
    print("Benign / Malignant:", (df.label == 0).sum(), "/", (df.label == 1).sum())
    print("\nImages per magnification and class:")
    print(pd.crosstab(df.mag, df.label.map({0: "benign", 1: "malignant"})))
    print("\nPatients per magnification:")
    print(df.groupby("mag").patient.nunique())
    status["Patient counts"] = (df.patient != "unknown").any() and df.patient.nunique() > 1
    status["40X/100X/200X/400X dataset counts"] = set(df.mag.unique()) >= {40, 100, 200, 400}


def get_split(df, args):
    if args.split_csv:
        s = pd.read_csv(args.split_csv)
        df = df.merge(s[["path", "split"]], on="path", how="inner")
        return df
    print("\nWARNING: no --split_csv given. Re-creating a 70/15/15 split with seed",
          args.seed, "- it may NOT match the split you trained on.")
    tr, tmp = train_test_split(df, test_size=0.30, stratify=df.label, random_state=args.seed)
    va, te = train_test_split(tmp, test_size=0.50, stratify=tmp.label, random_state=args.seed)
    return pd.concat([tr.assign(split="train"), va.assign(split="val"), te.assign(split="test")])


def check_leakage(df):
    sets = {s: set(df[df.split == s].patient) for s in ["train", "val", "test"]}
    print("\n== Patient leakage check ==")
    for a, b in [("train", "test"), ("train", "val"), ("val", "test")]:
        print(f"{a} & {b} shared patients:", len(sets[a] & sets[b]))


def load_model(ckpt, device):
    from model import CAVENet                      # <- your file
    model = CAVENet(num_classes=2)
    state = torch.load(ckpt, map_location=device)
    state = state.get("model_state_dict", state) if isinstance(state, dict) else state
    model.load_state_dict(state)
    return model.to(device).eval()


def check_params(model):
    # Item 5: parameter count
    total = sum(p.numel() for p in model.parameters())
    train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n== Parameters ==\nTotal: {total:,} ({total/1e6:.2f} M) | Trainable: {train:,}")
    status["Verified parameter count"] = total > 0


@torch.no_grad()
def check_latency(model, device, runs=100):
    # Item 6: inference latency (batch size 1)
    x = torch.randn(1, 3, 224, 224, device=device)
    for _ in range(10):
        model(x)
    times = []
    for _ in range(runs):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t) * 1000)
    print(f"\n== Latency ({device}, batch 1, {runs} runs) ==")
    print(f"mean {np.mean(times):.1f} ms | p95 {np.percentile(times, 95):.1f} ms")
    status["Verified inference latency"] = True


@torch.no_grad()
def evaluate(model, test_df, device):
    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                             transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    probs = []
    for p in test_df.path:
        x = tf(Image.open(p).convert("RGB")).unsqueeze(0).to(device)
        probs.append(torch.softmax(model(x), 1)[0, 1].item())
    out = test_df.copy()
    out["prob_malignant"] = probs
    out["pred"] = (out.prob_malignant >= 0.5).astype(int)
    return out


def metrics(y, pred, prob):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(n=len(y), acc=accuracy_score(y, pred),
                precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0),
                specificity=tn / (tn + fp) if (tn + fp) else float("nan"),
                f1=f1_score(y, pred, zero_division=0),
                auc=roc_auc_score(y, prob) if y.nunique() > 1 else float("nan"),
                TP=tp, TN=tn, FP=fp, FN=fn)


def check_results(res):
    # Items 1, 3, 4: test results, per-magnification results, error analysis
    print("\n== Test-set results ==")
    overall = metrics(res.label, res.pred, res.prob_malignant)
    print(pd.Series(overall).round(4).to_string())
    status["Test-set results"] = True

    print("\n== Results per magnification ==")
    per_mag = pd.DataFrame({m: metrics(g.label, g.pred, g.prob_malignant)
                            for m, g in res.groupby("mag")}).T.round(4)
    print(per_mag)
    per_mag.to_csv("results_per_magnification.csv")
    status["Magnification results"] = len(per_mag) == 4

    print("\n== Error analysis ==")
    err = res[res.label != res.pred].copy()
    err["confidence"] = np.where(err.pred == 1, err.prob_malignant, 1 - err.prob_malignant)
    err.sort_values("confidence", ascending=False).to_csv("misclassified_images.csv", index=False)
    print("Misclassified:", len(err), "of", len(res))
    print("\nError rate by subtype:")
    print(res.assign(wrong=res.label != res.pred).groupby("subtype").wrong
          .agg(["mean", "sum", "count"]).round(3))
    print("\nErrors by magnification:")
    print(err.groupby("mag").size())
    print("Saved: misclassified_images.csv, results_per_magnification.csv")
    status["Systematic error analysis"] = True


def check_ablation(path):
    # Item 2: ablation needs 4 trained variants, so only the saved results can be checked
    need = ["EfficientNet-B3", "EfficientNet-B3+CBAM", "EfficientNet-B3+CBAM+ASPP", "CAVE-Net"]
    ok = False
    if path and os.path.exists(path):
        data = json.load(open(path))
        missing = [k for k in need if k not in data]
        print("\n== Ablation ==\nFound:", list(data), "| Missing:", missing)
        ok = not missing
    else:
        print("\n== Ablation ==\nNo ablation_results.json found. Train the 4 variants with the "
              "SAME split and seed, then save their test metrics as JSON keyed by:", need)
    status["Systematic ablation results"] = ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split_csv")
    ap.add_argument("--ablation_json", default="ablation_results.json")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = parse_dataset(a.data_dir)
    check_counts(df)
    df = get_split(df, a)
    check_leakage(df)

    model = load_model(a.ckpt, device)
    check_params(model)
    check_latency(model, device)
    check_results(evaluate(model, df[df.split == "test"], device))
    check_ablation(a.ablation_json)

    print("\n================ SUMMARY ================")
    for k in ["Test-set results", "Systematic ablation results", "Magnification results",
              "Systematic error analysis", "Verified parameter count",
              "Verified inference latency", "Patient counts",
              "40X/100X/200X/400X dataset counts"]:
        print(("✅ " if status.get(k) else "❌ ") + k)