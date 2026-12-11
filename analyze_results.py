"""
analyze_results.py  -  magnification results + error analysis on YOUR real test split.

It runs your own evaluation.evaluate_checkpoint() (same split, same preprocessing),
captures the test samples and predictions, then analyses them.

Run from E:\\BreastCancer\\BreastCancerAI:
    python analyze_results.py
    python analyze_results.py --ckpt saved_models\\full_best.pt --data-dir dataset
"""
import argparse, glob, hashlib, os, pickle, re, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)

NAME_RE = re.compile(r"SOB_([BM])_([A-Za-z]+)-(\d+-\w+?)-(\d+)-(\d+)\.", re.I)
MAG_DIR_RE = re.compile(r"(?<!\d)(40|100|200|400)\s*[xX](?!\w)")
EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def build_raw_index(raw_dir, cache="raw_hash_index.pkl"):
    """md5 -> (magnification, patient, subtype) for the original BreaKHis images."""
    if os.path.exists(cache):
        return pickle.load(open(cache, "rb"))
    files = [p for p in glob.glob(os.path.join(raw_dir, "**", "*"), recursive=True)
             if p.lower().endswith(EXTS)]
    print(f"Hashing {len(files)} raw BreaKHis images (one time, cached) ...")
    idx = {}
    for i, p in enumerate(files):
        m = NAME_RE.search(os.path.basename(p))
        if m:
            idx[md5(p)] = dict(mag=int(m.group(4)), patient=m.group(3), subtype=m.group(2).upper())
        if i % 1500 == 0:
            print(f"  {i}/{len(files)}")
    pickle.dump(idx, open(cache, "wb"))
    return idx


def meta_for(path, raw_idx):
    """Find magnification / patient / subtype of one test image."""
    m = NAME_RE.search(os.path.basename(path))
    if m:
        return dict(mag=int(m.group(4)), patient=m.group(3), subtype=m.group(2).upper(), source="filename")
    if raw_idx and os.path.exists(path):
        hit = raw_idx.get(md5(path))
        if hit:
            return dict(**hit, source="hash-match")
    d = MAG_DIR_RE.search(path.replace("\\", "/"))
    if d:
        return dict(mag=int(d.group(1)), patient="unknown", subtype="UNKNOWN", source="folder")
    return dict(mag=-1, patient="unknown", subtype="UNKNOWN", source="none")


def metrics(y, pred, prob):
    y, pred, prob = map(np.asarray, (y, pred, prob))
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(n=len(y), accuracy=accuracy_score(y, pred),
                precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0),
                specificity=tn / (tn + fp) if (tn + fp) else np.nan,
                f1=f1_score(y, pred, zero_division=0),
                auc=roc_auc_score(y, prob) if len(set(y)) > 1 else np.nan,
                TP=tp, TN=tn, FP=fp, FN=fn)


def analyze(paths, y_true, y_pred, y_prob, raw_dir=None, out_dir="reports/analysis"):
    os.makedirs(out_dir, exist_ok=True)
    raw_idx = build_raw_index(raw_dir) if raw_dir and os.path.isdir(raw_dir) else None
    df = pd.DataFrame(dict(path=paths, y=y_true, pred=y_pred, prob=y_prob))
    df = pd.concat([df, pd.DataFrame([meta_for(p, raw_idx) for p in paths])], axis=1)
    pd.set_option("display.width", 200)

    print("\n=== 1. Overall test results (recomputed from predictions) ===")
    print(pd.Series(metrics(df.y, df.pred, df.prob)).round(4).to_string())

    print("\n=== 2. Where did magnification/patient info come from? ===")
    print(df.source.value_counts().to_string())
    if (df.source == "none").any():
        print("WARNING: some test images could not be traced to BreaKHis; they are listed "
              "as magnification -1. They may be non-BreaKHis images (check the dataset).")

    print("\n=== 3. Results per magnification ===")
    known = df[df.mag > 0]
    per_mag = pd.DataFrame({f"{m}X": metrics(g.y, g.pred, g.prob)
                            for m, g in known.groupby("mag")}).T
    per_mag[["n", "TP", "TN", "FP", "FN"]] = per_mag[["n", "TP", "TN", "FP", "FN"]].astype(int)
    print(per_mag.round(4).to_string())
    per_mag.to_csv(os.path.join(out_dir, "results_per_magnification.csv"))

    print("\n=== 4. Error analysis ===")
    df["conf"] = np.where(df.pred == 1, df.prob, 1 - df.prob)
    df["error_type"] = np.where(df.y == df.pred, "correct",
                                np.where(df.y == 1, "FN (malignant->benign)", "FP (benign->malignant)"))
    err = df[df.y != df.pred].sort_values("conf", ascending=False)
    print(f"Misclassified: {len(err)} of {len(df)} ({100 * len(err) / len(df):.2f}%)")
    print(df.error_type.value_counts().to_string())
    print(f"\nMean confidence  correct: {df[df.y == df.pred].conf.mean():.3f} | "
          f"wrong: {err.conf.mean():.3f}")
    print(f"Errors with confidence > 0.90: {(err.conf > 0.9).sum()} "
          f"| > 0.80: {(err.conf > 0.8).sum()}")

    print("\nError rate by magnification:")
    print(known.assign(wrong=known.y != known.pred).groupby("mag").wrong
          .agg(errors="sum", total="count", rate="mean").round(3).to_string())

    sub = df[df.subtype != "UNKNOWN"]
    if len(sub):
        print("\nError rate by subtype (A,F,PT,TA = benign | DC,LC,MC,PC = malignant):")
        print(sub.assign(wrong=sub.y != sub.pred).groupby("subtype").wrong
              .agg(errors="sum", total="count", rate="mean").round(3).to_string())

    pat = df[df.patient != "unknown"]
    if len(pat):
        pe = pat.assign(wrong=pat.y != pat.pred).groupby("patient").wrong.agg(["sum", "count"])
        pe = pe[pe["sum"] > 0].sort_values("sum", ascending=False)
        top5 = pe["sum"].head(5).sum()
        print(f"\nPatients with errors: {len(pe)} | top-5 patients cause {top5} of "
              f"{len(err)} errors ({100 * top5 / max(len(err), 1):.0f}%)")
        print(pe.head(5).rename(columns={"sum": "errors", "count": "test_images"}).to_string())

    print("\nThreshold sweep (malignant if prob >= t):")
    rows = []
    for t in [0.3, 0.4, 0.5, 0.6, 0.7]:
        pr = (df.prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(df.y, pr, labels=[0, 1]).ravel()
        rows.append(dict(threshold=t, sensitivity=tp / (tp + fn), specificity=tn / (tn + fp), FN=fn, FP=fp))
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    err.to_csv(os.path.join(out_dir, "misclassified_images.csv"), index=False)
    df.to_csv(os.path.join(out_dir, "all_test_predictions.csv"), index=False)

    # Figure: most confident errors (8 FN + 8 FP)
    picks = pd.concat([err[err.y == 1].head(8), err[err.y == 0].head(8)])
    if len(picks):
        cols = 4
        rows_n = int(np.ceil(len(picks) / cols))
        fig, axes = plt.subplots(rows_n, cols, figsize=(3.2 * cols, 3.3 * rows_n))
        for ax, (_, r) in zip(np.atleast_1d(axes).ravel(), picks.iterrows()):
            try:
                ax.imshow(Image.open(r.path).convert("RGB"))
            except Exception:
                pass
            ax.set_title(f"{r.error_type.split()[0]}  conf {r.conf:.2f}\n"
                         f"{r['mag']}X {r.subtype}", fontsize=8)
            ax.axis("off")
        for ax in np.atleast_1d(axes).ravel()[len(picks):]:
            ax.axis("off")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "top_errors.png"), dpi=130)
    print(f"\nSaved to {out_dir}: results_per_magnification.csv, misclassified_images.csv, "
          f"all_test_predictions.csv, top_errors.png")
    return df


def get_path(s):
    if isinstance(s, (tuple, list)):
        return str(s[0])
    if isinstance(s, dict):
        s = type("S", (), s)
    for a in ("path", "image_path", "filepath", "file_path", "img_path", "filename"):
        if hasattr(s, a):
            return str(getattr(s, a))
    raise SystemExit(f"Cannot find the image path inside a Sample: {s!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=r"saved_models\full_best.pt")
    ap.add_argument("--data-dir", default="dataset")
    ap.add_argument("--variant", default="full")
    ap.add_argument("--raw-dir", default=r"dataset_raw\breakhis")
    ap.add_argument("--out", default=r"reports\analysis")
    a = ap.parse_args()

    import torch
    sys.path.insert(0, os.getcwd())
    import evaluation                                   # your own file

    cap = {}
    orig_split, orig_pred = evaluation.load_and_split, evaluation.get_predictions

    def split_spy(*args, **kw):
        out = orig_split(*args, **kw)
        cap["test_samples"] = out[2]
        return out

    def pred_spy(*args, **kw):
        out = orig_pred(*args, **kw)
        cap["pred"] = out
        return out

    evaluation.load_and_split, evaluation.get_predictions = split_spy, pred_spy
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    evaluation.evaluate_checkpoint(a.ckpt, a.data_dir, a.variant, device)

    y_true, y_pred, y_prob = [np.asarray(x) for x in cap["pred"]]
    if y_prob.ndim == 2:
        y_prob = y_prob[:, 1]
    paths = [get_path(s) for s in cap["test_samples"]]
    if len(paths) != len(y_true):
        raise SystemExit(f"Length mismatch: {len(paths)} samples vs {len(y_true)} predictions")
    analyze(paths, y_true, y_pred, y_prob, a.raw_dir, a.out)


if __name__ == "__main__":
    main()