"""Removes duplicate analyses from History (same patient + same image submitted
again within a couple of minutes, e.g. from double-clicking Analyse).

Usage (run from the project folder, with the app STOPPED):
    python remove_duplicates.py

The FIRST analysis of each duplicate group is kept; the later copies are deleted
together with their uploaded image / Grad-CAM / PDF files (a file is only deleted
if no remaining analysis still uses it). A backup copy of the database is made
first (breastcancerai.db.dupbak). Patients and user accounts are never touched.
"""
import datetime
import shutil
import sqlite3
import sys
from pathlib import Path, PureWindowsPath

APP_DIR = Path(__file__).parent.resolve()
DB_FILE = Path(sys.argv[1]) if len(sys.argv) > 1 else APP_DIR / "breastcancerai.db"
WINDOW_SECONDS = 120


def fname(path):
    """File name from a stored path (works for Windows-style paths on any OS)."""
    return PureWindowsPath(path).name if path else None


def parse(ts):
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.datetime.strptime(ts, fmt)
        except (ValueError, TypeError):
            pass
    return None


def original_name(image_path):
    """'ab12cd34_sample_09.png' -> 'sample_09.png' (strip the random upload prefix)."""
    n = fname(image_path) or ""
    return n.split("_", 1)[1] if "_" in n else n


con = sqlite3.connect(DB_FILE)
rows = con.execute(
    "SELECT id, patient_id, image_path, predicted_class, confidence, analysis_date, "
    "gradcam_path, report_path FROM predictions ORDER BY patient_id, analysis_date, id"
).fetchall()

keep_last = {}   # key -> (time, id) of the most recent KEPT row in that group
to_delete = []
for (pid, patient, img, cls, conf, ts, grad, rep) in rows:
    t = parse(ts)
    key = (patient, original_name(img), cls, round(conf or 0, 3))
    prev = keep_last.get(key)
    if prev and t and prev[0] and abs((t - prev[0]).total_seconds()) <= WINDOW_SECONDS:
        to_delete.append((pid, img, grad, rep))
    else:
        keep_last[key] = (t, pid)

print(f"Total analyses: {len(rows)}   Duplicates found: {len(to_delete)}")
if not to_delete:
    print("Nothing to remove.")
    sys.exit(0)
for pid, img, *_ in to_delete:
    print(f"  will delete analysis #{pid}  ({original_name(img)})")

if input("Type DELETE to continue: ").strip() != "DELETE":
    print("Cancelled. Nothing was changed.")
    sys.exit(0)

backup = Path(str(DB_FILE) + ".dupbak")
shutil.copy(DB_FILE, backup)
print("Backup saved:", backup)

delete_ids = {d[0] for d in to_delete}
con.executemany("DELETE FROM predictions WHERE id = ?", [(i,) for i in delete_ids])
con.commit()

# Files still referenced by remaining analyses must not be deleted.
remaining = con.execute("SELECT image_path, gradcam_path, report_path FROM predictions").fetchall()
in_use = set()
for img, grad, rep in remaining:
    for p in (img, grad, rep):
        if p:
            in_use.add(fname(p))
    if grad:
        in_use.add(fname(grad).replace("_gradcam.png", "_original.png"))

removed = 0
for pid, img, grad, rep in to_delete:
    candidates = [
        (APP_DIR / "uploads", fname(img)),
        (APP_DIR / "gradcam", fname(grad)),
        (APP_DIR / "gradcam", fname(grad).replace("_gradcam.png", "_original.png") if grad else None),
        (APP_DIR / "reports", fname(rep)),
    ]
    for folder, name in candidates:
        if name and name not in in_use and (folder / name).is_file():
            (folder / name).unlink()
            removed += 1

print(f"Done. Removed {len(delete_ids)} duplicate analyses and {removed} files.")
con.close()