"""Deletes all analysis history (predictions + their uploaded/Grad-CAM/PDF files).

Usage (run from the project folder, with the app stopped):
    python clear_history.py              # delete predictions + files, KEEP patients
    python clear_history.py --patients   # also delete all patient records

User accounts are never touched. A backup copy of the SQLite database is made
first (breastcancerai.db.bak) when you are using the local SQLite file.
"""
import shutil
import sys

from app import APP_DIR, GRADCAM_DIR, REPORTS_DIR, UPLOAD_DIR, app
from models_db import Patient, Prediction, db

also_patients = "--patients" in sys.argv


def delete_files(folder, pattern="*"):
    count = 0
    for f in folder.glob(pattern):
        if f.is_file():
            f.unlink()
            count += 1
    return count


with app.app_context():
    n_pred = Prediction.query.count()
    n_pat = Patient.query.count()
    print(f"Found {n_pred} predictions and {n_pat} patients.")
    print("This will delete ALL predictions and their image/PDF files"
          + (" AND ALL patients." if also_patients else " (patients are kept)."))
    if input("Type DELETE to continue: ").strip() != "DELETE":
        print("Cancelled. Nothing was changed.")
        sys.exit(0)

    db_file = APP_DIR / "breastcancerai.db"
    if db_file.exists():
        shutil.copy(db_file, str(db_file) + ".bak")
        print(f"Backup saved: {db_file}.bak")

    Prediction.query.delete()
    if also_patients:
        Patient.query.delete()
    db.session.commit()

    files = (delete_files(UPLOAD_DIR) + delete_files(GRADCAM_DIR)
             + delete_files(REPORTS_DIR, "*.pdf"))
    print(f"Done. Removed database rows and {files} files.")