"""Phase 10+: Flask web application — the clinical dashboard.

Extends the original public routes (Home / About / Upload / Predict /
Reports / Contact) with authentication, patient management, per-user
prediction history, and database-backed report tracking. The trained
model, Grad-CAM, and PDF report generation logic are reused unchanged
from predict.py / gradcam.py / report.py.

Changes in this version:
  * The PDF report is generated even if Grad-CAM fails (report.py shows an
    "Image not available" placeholder), so every analysis gets a report.
  * Each report is a separate file; its absolute path is stored on the
    Prediction record, so "Download" always returns that analysis' report.
  * download_report returns a clean 404 if the file is missing on disk.
  * Height / weight sanity checks (catches 5.1 entered instead of 155 cm).
  * Safer ?next= redirect after login; metrics.json read errors are handled.
"""
from __future__ import annotations

import datetime
import json
import os
import uuid
from pathlib import Path

import cv2
import torch
import torch.nn.functional as F
from dotenv import load_dotenv
from flask import (
    Flask,
    abort,
    flash,
    redirect,
    render_template,
    request,
    send_from_directory,
    url_for,
)
from flask_login import (
    LoginManager,
    current_user,
    login_required,
    login_user,
    logout_user,
)
from werkzeug.utils import secure_filename

from augmentation import get_eval_transforms
from gradcam import generate_gradcam_overlay
from model import BreastCancerClassifier
from models_db import Patient, Prediction, User, db
from report import generate_pdf_report, generate_patient_id
from utils import get_device, get_logger

load_dotenv()

logger = get_logger(__name__)

APP_DIR = Path(__file__).parent.resolve()
UPLOAD_DIR = APP_DIR / "uploads"
GRADCAM_DIR = APP_DIR / "gradcam"
REPORTS_DIR = APP_DIR / "reports"
FIGURES_DIR = APP_DIR / "reports" / "figures"
for d in (UPLOAD_DIR, GRADCAM_DIR, REPORTS_DIR):
    d.mkdir(exist_ok=True)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "tif", "tiff", "bmp"}
CLASS_NAMES = ["Benign", "Malignant"]
CHECKPOINT_PATH = os.environ.get("BCAI_CHECKPOINT", "saved_models/full_best.pt")
MODEL_VARIANT = os.environ.get("BCAI_VARIANT", "full")
MODEL_DISPLAY_NAME = os.environ.get(
    "BCAI_MODEL_NAME", "EfficientNet-B3 + CBAM + ASPP + ViT (full)"
)

app = Flask(__name__)
app.secret_key = os.environ.get("BCAI_SECRET_KEY", "dev-only-change-me")
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB uploads

# --- Database config ---
database_url = os.environ.get("DATABASE_URL")
if not database_url:
    # Local/dev fallback so the app still boots without Postgres configured.
    database_url = f"sqlite:///{APP_DIR / 'breastcancerai.db'}"
    logger.warning(
        "DATABASE_URL not set — falling back to local SQLite at %s. "
        "Set DATABASE_URL in .env to use PostgreSQL in production.",
        database_url,
    )
app.config["SQLALCHEMY_DATABASE_URI"] = database_url
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db.init_app(app)

login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = "login"
login_manager.login_message = "Please log in to access this page."


@login_manager.user_loader
def load_user(user_id: str):
    return db.session.get(User, int(user_id))


device = get_device()
_model = None  # lazy-loaded so the app can still start without a trained checkpoint


def get_model() -> BreastCancerClassifier | None:
    """Lazily loads the trained model; returns None if no checkpoint exists yet."""
    global _model
    if _model is not None:
        return _model
    if not Path(CHECKPOINT_PATH).exists():
        logger.warning(
            "No checkpoint found at %s — train a model first (see train.py). "
            "The dashboard will run but predictions are disabled until then.",
            CHECKPOINT_PATH,
        )
        return None
    try:
        _model = BreastCancerClassifier(variant=MODEL_VARIANT, pretrained=False).to(device)
        state = torch.load(CHECKPOINT_PATH, map_location=device)
        _model.load_state_dict(state["model_state_dict"] if "model_state_dict" in state else state)
        _model.eval()
        logger.info("Loaded model checkpoint from %s", CHECKPOINT_PATH)
    except Exception:
        logger.exception("Failed to load model checkpoint from %s", CHECKPOINT_PATH)
        _model = None
    return _model


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def owns_patient_or_404(patient: Patient | None) -> Patient:
    """Ensures the current user owns this patient record; aborts otherwise."""
    if patient is None or patient.user_id != current_user.id:
        abort(404)
    return patient


def owns_prediction_or_404(prediction: Prediction | None) -> Prediction:
    """Ensures the current user owns this prediction record; aborts otherwise."""
    if prediction is None or prediction.user_id != current_user.id:
        abort(404)
    return prediction


def _pretty_keys(data: dict) -> dict:
    """{'f1_score': 0.9} -> {'F1 Score': 0.9} for display in the PDF."""
    return {
        str(k).replace("_", " ").title().replace("Auc", "AUC"): v
        for k, v in data.items()
    }


def _resolve_report_file(report_path: str) -> Path:
    """Absolute Path for a stored report path (older records may be relative)."""
    p = Path(report_path)
    return p if p.is_absolute() else (APP_DIR / p)


def _is_safe_next(target: str | None) -> bool:
    """Only allow same-site relative redirects after login."""
    return bool(target) and target.startswith("/") and not target.startswith("//")


# ---------------------------------------------------------------------------
# Public / informational routes (unchanged from the original app)
# ---------------------------------------------------------------------------

@app.route("/")
def home():
    # Login comes first: visitors who are not logged in are sent to the login page.
    if not current_user.is_authenticated:
        return redirect(url_for("login"))
    return render_template("index.html", active="home")


@app.route("/about")
def about():
    return render_template("about.html", active="about")


@app.route("/contact", methods=["GET", "POST"])
def contact():
    if request.method == "POST":
        logger.info(
            "Contact message from %s <%s>: %s",
            request.form.get("name"), request.form.get("email"), request.form.get("message"),
        )
        flash("Thanks — your message has been received.")
        return redirect(url_for("contact"))
    return render_template("contact.html", active="contact")


# ---------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------

@app.route("/register", methods=["GET", "POST"])
def register():
    if current_user.is_authenticated:
        return redirect(url_for("home"))

    if request.method == "POST":
        name = (request.form.get("name") or "").strip()
        email = (request.form.get("email") or "").strip().lower()
        password = request.form.get("password") or ""
        confirm_password = request.form.get("confirm_password") or ""

        if not name or not email or not password:
            flash("Please fill in all fields.")
            return render_template("register.html", active="register")
        if password != confirm_password:
            flash("Passwords do not match.")
            return render_template("register.html", active="register")
        if len(password) < 8:
            flash("Password must be at least 8 characters long.")
            return render_template("register.html", active="register")
        if User.query.filter_by(email=email).first():
            flash("An account with that email already exists.")
            return render_template("register.html", active="register")

        user = User(name=name, email=email)
        user.set_password(password)
        db.session.add(user)
        db.session.commit()

        flash("Account created. Please log in.")
        return redirect(url_for("login"))

    return render_template("register.html", active="register")


@app.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for("home"))

    if request.method == "POST":
        email = (request.form.get("email") or "").strip().lower()
        password = request.form.get("password") or ""

        user = User.query.filter_by(email=email).first()
        if user is None or not user.check_password(password):
            flash("Invalid email or password.")
            return render_template("login.html", active="login")

        login_user(user)
        next_page = request.args.get("next")
        return redirect(next_page if _is_safe_next(next_page) else url_for("home"))

    return render_template("login.html", active="login")


@app.route("/logout")
@login_required
def logout():
    logout_user()
    flash("You have been logged out.")
    return redirect(url_for("login"))


# ---------------------------------------------------------------------------
# Authenticated application routes
# ---------------------------------------------------------------------------

@app.route("/dashboard")
@login_required
def dashboard():
    predictions = (
        Prediction.query.filter_by(user_id=current_user.id)
        .order_by(Prediction.analysis_date.desc())
        .all()
    )
    total = len(predictions)
    benign_count = sum(1 for p in predictions if p.predicted_class == "Benign")
    malignant_count = sum(1 for p in predictions if p.predicted_class == "Malignant")
    recent = predictions[:5]

    return render_template(
        "dashboard.html",
        active="dashboard",
        total=total,
        benign_count=benign_count,
        malignant_count=malignant_count,
        recent=recent,
    )


@app.route("/analysis/new", methods=["GET", "POST"])
@login_required
def new_analysis():
    """Step 1: patient details form, then redirect to image upload.

    Checks for an existing patient under the same Case ID before creating a
    new record, so re-entering a known Case ID reuses that patient instead
    of silently forking a duplicate row with empty fields.
    """
    if request.method == "POST":
        patient_id_field = (request.form.get("patient_id") or "").strip()
        name = (request.form.get("name") or "").strip()
        age_raw = (request.form.get("age") or "").strip()
        gender = (request.form.get("gender") or "").strip()
        clinical_notes = (request.form.get("clinical_notes") or "").strip()

        dob_raw = (request.form.get("dob") or "").strip()
        contact_number = (request.form.get("contact_number") or "").strip()
        email = (request.form.get("email") or "").strip()
        address = (request.form.get("address") or "").strip()
        blood_group = (request.form.get("blood_group") or "").strip()
        height_raw = (request.form.get("height_cm") or "").strip()
        weight_raw = (request.form.get("weight_kg") or "").strip()
        family_history = (request.form.get("family_history") or "").strip()
        current_symptoms = (request.form.get("current_symptoms") or "").strip()
        vaccination_history = (request.form.get("vaccination_history") or "").strip()

        if not patient_id_field or not name:
            flash("Patient ID and name are required.")
            return render_template("patient_form.html", active="new_analysis")

        # --- Prevent duplicate patient records under the same Case ID ---
        existing_patient = Patient.query.filter_by(
            patient_id=patient_id_field, user_id=current_user.id
        ).first()
        if existing_patient:
            flash(
                f"Patient ID '{patient_id_field}' already exists. Go to that patient's "
                f"profile to update details, or upload a new image for them directly, "
                f"rather than creating a duplicate record."
            )
            return redirect(url_for("upload", patient_db_id=existing_patient.id))

        age = None
        if age_raw:
            try:
                age = int(age_raw)
            except ValueError:
                flash("Age must be a number.")
                return render_template("patient_form.html", active="new_analysis")

        dob = None
        if dob_raw:
            try:
                dob = datetime.datetime.strptime(dob_raw, "%Y-%m-%d").date()
            except ValueError:
                flash("Date of birth must be a valid date.")
                return render_template("patient_form.html", active="new_analysis")

        height_cm = None
        if height_raw:
            try:
                height_cm = float(height_raw)
            except ValueError:
                flash("Height must be a number.")
                return render_template("patient_form.html", active="new_analysis")
            if not 50 <= height_cm <= 260:
                flash("Height must be in centimetres (for example 155, not 5.1).")
                return render_template("patient_form.html", active="new_analysis")

        weight_kg = None
        if weight_raw:
            try:
                weight_kg = float(weight_raw)
            except ValueError:
                flash("Weight must be a number.")
                return render_template("patient_form.html", active="new_analysis")
            if not 2 <= weight_kg <= 500:
                flash("Weight must be in kilograms (for example 55).")
                return render_template("patient_form.html", active="new_analysis")

        patient = Patient(
            user_id=current_user.id,
            patient_id=patient_id_field,
            name=name,
            age=age,
            gender=gender or None,
            clinical_notes=clinical_notes or None,
            dob=dob,
            contact_number=contact_number or None,
            email=email or None,
            address=address or None,
            blood_group=blood_group or None,
            height_cm=height_cm,
            weight_kg=weight_kg,
            family_history=family_history or None,
            current_symptoms=current_symptoms or None,
            vaccination_history=vaccination_history or None,
        )
        db.session.add(patient)
        db.session.commit()

        return redirect(url_for("upload", patient_db_id=patient.id))

    return render_template("patient_form.html", active="new_analysis")


@app.route("/upload", methods=["GET"])
@login_required
def upload():
    patient_db_id = request.args.get("patient_db_id", type=int)
    patient = None
    if patient_db_id:
        patient = owns_patient_or_404(db.session.get(Patient, patient_db_id))
    return render_template("upload.html", active="new_analysis", patient=patient)


@app.route("/predict", methods=["POST"])
@login_required
def predict_route():
    model = get_model()
    if model is None:
        flash("No trained model checkpoint found yet. Train the model first (see README).")
        return redirect(url_for("upload"))

    patient_db_id = request.form.get("patient_db_id", type=int)
    patient = owns_patient_or_404(db.session.get(Patient, patient_db_id)) if patient_db_id else None
    if patient is None:
        flash("Please enter patient details before uploading an image.")
        return redirect(url_for("new_analysis"))

    file = request.files.get("image")
    if file is None or file.filename == "":
        flash("Please choose an image to upload.")
        return redirect(url_for("upload", patient_db_id=patient.id))
    if not allowed_file(file.filename):
        flash("Unsupported file type. Please upload a PNG, JPG, or TIFF image.")
        return redirect(url_for("upload", patient_db_id=patient.id))

    uid = uuid.uuid4().hex[:8]
    filename = secure_filename(file.filename) or "upload.png"
    stem = Path(filename).stem
    saved_path = UPLOAD_DIR / f"{uid}_{filename}"

    try:
        file.save(saved_path)
    except Exception:
        logger.exception("Failed to save uploaded file")
        flash("There was a problem saving your image. Please try again.")
        return redirect(url_for("upload", patient_db_id=patient.id))

    try:
        image = cv2.imread(str(saved_path))
        if image is None:
            raise ValueError("Uploaded file could not be read as an image.")
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        transform = get_eval_transforms()
        input_tensor = transform(image=image_rgb)["image"].unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(input_tensor)
            probs = F.softmax(logits, dim=1).squeeze(0)
            class_idx = int(torch.argmax(probs).item())
            confidence = float(probs[class_idx].item()) * 100
        prediction = CLASS_NAMES[class_idx]
        probabilities = {CLASS_NAMES[i]: float(probs[i]) * 100 for i in range(len(CLASS_NAMES))}
    except Exception:
        logger.exception("Prediction failed for %s", saved_path)
        flash("The uploaded image could not be processed. Please check the file and try again.")
        return redirect(url_for("upload", patient_db_id=patient.id))

    # --- Grad-CAM ---
    original_filename = None
    gradcam_filename = None
    try:
        if model.aspp is not None:
            target_layer = model.aspp.project[0]
        elif model.cbam is not None:
            target_layer = model.cbam.spatial_attention.conv
        else:
            target_layer = model.backbone.backbone.blocks[-1]

        original_bgr, overlay_bgr, _ = generate_gradcam_overlay(
            model, target_layer, str(saved_path), input_tensor
        )
        original_filename = f"{uid}_{stem}_original.png"
        gradcam_filename = f"{uid}_{stem}_gradcam.png"
        cv2.imwrite(str(GRADCAM_DIR / original_filename), original_bgr)
        cv2.imwrite(str(GRADCAM_DIR / gradcam_filename), overlay_bgr)
    except Exception:
        logger.exception("Grad-CAM generation failed for %s", saved_path)
        flash("Prediction succeeded, but the explainability visualization could not be generated.")
        original_filename = None
        gradcam_filename = None

    # --- Performance metrics (if evaluation.py has already produced them) ---
    performance_summary = None
    metrics_path = FIGURES_DIR / "metrics.json"
    if metrics_path.exists():
        try:
            with open(metrics_path) as f:
                all_metrics = json.load(f)
            performance_summary = _pretty_keys({
                k: v for k, v in all_metrics.items()
                if k in ("accuracy", "precision", "recall", "sensitivity", "specificity", "f1_score", "auc")
            })
        except Exception:
            logger.exception("Failed to read metrics.json")

    report_id = generate_patient_id()
    model_info = {
        "Model Name": MODEL_DISPLAY_NAME,
        "Framework": "PyTorch",
        "Input Size": "224x224",
        "Number of Classes": len(CLASS_NAMES),
        "Explainability Method": "Grad-CAM",
    }

    # --- PDF report (generated even if Grad-CAM failed; images become placeholders) ---
    pdf_path = None
    try:
        pdf_path = generate_pdf_report(
            original_image_path=str(GRADCAM_DIR / original_filename) if original_filename else str(saved_path),
            gradcam_image_path=str(GRADCAM_DIR / gradcam_filename) if gradcam_filename else "",
            prediction=prediction,
            confidence=confidence,
            patient_id=patient.patient_id,
            report_id=report_id,
            probabilities=probabilities,
            patient_info={
                "name": patient.name,
                "age": patient.age,
                "gender": patient.gender,
                "patient_id": patient.patient_id,
                "clinical_notes": patient.clinical_notes,
                "dob": patient.dob,
                "contact_number": patient.contact_number,
                "email": patient.email,
                "address": patient.address,
                "blood_group": patient.blood_group,
                "height_cm": patient.height_cm,
                "weight_kg": patient.weight_kg,
                "bmi": getattr(patient, "bmi", None),
                "bmi_category": getattr(patient, "bmi_category", None),
                "family_history": patient.family_history,
                "current_symptoms": patient.current_symptoms,
                "vaccination_history": patient.vaccination_history,
            },
            model_info=model_info,
            performance_summary=performance_summary,
        )
    except Exception:
        logger.exception("PDF report generation failed")
        flash("Prediction succeeded, but the PDF report could not be generated.")

    record = Prediction(
        user_id=current_user.id,
        patient_id=patient.id,
        image_path=str(saved_path),
        predicted_class=prediction,
        confidence=confidence,
        benign_probability=probabilities.get("Benign"),
        malignant_probability=probabilities.get("Malignant"),
        model_name=MODEL_DISPLAY_NAME,
        gradcam_path=str(GRADCAM_DIR / gradcam_filename) if gradcam_filename else None,
        report_path=str(Path(pdf_path).resolve()) if pdf_path else None,
        report_id=report_id,
    )
    db.session.add(record)
    db.session.commit()

    return render_template(
        "predict.html",
        active="new_analysis",
        prediction=prediction,
        confidence=confidence,
        probabilities=probabilities,
        original_filename=original_filename,
        gradcam_filename=gradcam_filename,
        pdf_filename=Path(pdf_path).name if pdf_path else None,
        patient=patient,
        record=record,
    )


@app.route("/gradcam/<path:filename>")
@login_required
def gradcam_file(filename: str):
    return send_from_directory(GRADCAM_DIR, filename)


@app.route("/history")
@login_required
def history():
    predictions = (
        Prediction.query.filter_by(user_id=current_user.id)
        .order_by(Prediction.analysis_date.desc())
        .all()
    )
    return render_template("history.html", active="history", predictions=predictions)


@app.route("/analysis/<int:prediction_id>")
@login_required
def view_analysis(prediction_id: int):
    """Shows one specific analysis (and its own report) from history."""
    record = owns_prediction_or_404(db.session.get(Prediction, prediction_id))
    patient = record.patient
    gradcam_filename = Path(record.gradcam_path).name if record.gradcam_path else None
    original_filename = (
        gradcam_filename.replace("_gradcam.png", "_original.png")
        if gradcam_filename else None
    )

    return render_template(
        "predict.html",
        active="history",
        prediction=record.predicted_class,
        confidence=record.confidence,
        probabilities={
            "Benign": record.benign_probability,
            "Malignant": record.malignant_probability,
        },
        original_filename=original_filename,
        gradcam_filename=gradcam_filename,
        pdf_filename=Path(record.report_path).name if record.report_path else None,
        patient=patient,
        record=record,
    )


@app.route("/reports")
@login_required
def reports_page():
    predictions = (
        Prediction.query.filter_by(user_id=current_user.id)
        .filter(Prediction.report_path.isnot(None))
        .order_by(Prediction.analysis_date.desc())
        .all()
    )

    metrics = None
    metrics_path = FIGURES_DIR / "metrics.json"
    if metrics_path.exists():
        try:
            with open(metrics_path) as f:
                metrics = json.load(f)
        except Exception:
            logger.exception("Failed to read metrics.json")

    return render_template("reports.html", active="reports", predictions=predictions, metrics=metrics)


@app.route("/reports/download/<int:prediction_id>")
@login_required
def download_report(prediction_id: int):
    record = owns_prediction_or_404(db.session.get(Prediction, prediction_id))
    if not record.report_path:
        abort(404)
    report_file = _resolve_report_file(record.report_path)
    if not report_file.is_file():
        logger.warning("Report file missing on disk: %s", report_file)
        abort(404)
    return send_from_directory(report_file.parent, report_file.name, as_attachment=True)


@app.route("/profile")
@login_required
def profile():
    patients = (
        Patient.query.filter_by(user_id=current_user.id)
        .order_by(Patient.created_at.desc())
        .all()
    )
    return render_template(
        "profile.html",
        active="profile",
        user=current_user,
        patients=patients,
    )


# ---------------------------------------------------------------------------
# Error handlers
# ---------------------------------------------------------------------------

@app.errorhandler(404)
def not_found(_e):
    return render_template("error.html", active="", code=404,
                            message="The page or resource you requested was not found."), 404


@app.errorhandler(413)
def too_large(_e):
    return render_template("error.html", active="", code=413,
                            message="The uploaded file is too large (max 16 MB)."), 413


@app.errorhandler(500)
def server_error(_e):
    logger.exception("Unhandled server error")
    return render_template("error.html", active="", code=500,
                            message="Something went wrong on our end. Please try again."), 500


if __name__ == "__main__":
    with app.app_context():
        db.create_all()
    app.run(debug=os.environ.get("FLASK_DEBUG", "0") == "1", host="0.0.0.0", port=5000)