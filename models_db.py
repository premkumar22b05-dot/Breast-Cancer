"""Database models: User, Patient, Prediction.

New file — does not touch the existing ML model (model.py / efficientnet.py /
cbam.py / aspp.py / vit.py) in any way. Uses Flask-SQLAlchemy so the app can
target PostgreSQL (or SQLite for local/dev fallback) via DATABASE_URL.
"""
from __future__ import annotations

import datetime

from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import check_password_hash, generate_password_hash

db = SQLAlchemy()


class User(db.Model):
    __tablename__ = "users"

    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(120), nullable=False)
    email = db.Column(db.String(255), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(255), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.datetime.utcnow)

    patients = db.relationship("Patient", backref="user", lazy=True,
                                cascade="all, delete-orphan")
    predictions = db.relationship("Prediction", backref="user", lazy=True,
                                   cascade="all, delete-orphan")

    def set_password(self, raw_password: str) -> None:
        self.password_hash = generate_password_hash(raw_password)

    def check_password(self, raw_password: str) -> bool:
        return check_password_hash(self.password_hash, raw_password)

    # --- Flask-Login required interface ---
    @property
    def is_authenticated(self) -> bool:
        return True

    @property
    def is_active(self) -> bool:
        return True

    @property
    def is_anonymous(self) -> bool:
        return False

    def get_id(self) -> str:
        return str(self.id)


class Patient(db.Model):
    __tablename__ = "patients"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    patient_id = db.Column(db.String(64), nullable=False)  # user-entered case/patient ID
    name = db.Column(db.String(120), nullable=False)
    age = db.Column(db.Integer, nullable=True)
    gender = db.Column(db.String(32), nullable=True)
    clinical_notes = db.Column(db.Text, nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.datetime.utcnow)

    # --- moved here from Prediction, where they were mistakenly placed ---
    dob = db.Column(db.Date, nullable=True)
    contact_number = db.Column(db.String(20), nullable=True)
    email = db.Column(db.String(120), nullable=True)
    address = db.Column(db.Text, nullable=True)
    blood_group = db.Column(db.String(5), nullable=True)
    height_cm = db.Column(db.Float, nullable=True)
    weight_kg = db.Column(db.Float, nullable=True)
    family_history = db.Column(db.Text, nullable=True)
    current_symptoms = db.Column(db.Text, nullable=True)
    vaccination_history = db.Column(db.Text, nullable=True)

    predictions = db.relationship("Prediction", backref="patient", lazy=True,
                                   cascade="all, delete-orphan")

    @property
    def bmi(self):
        if not self.height_cm or not self.weight_kg:
            return None
        h = self.height_cm / 100
        return round(self.weight_kg / (h ** 2), 1)

    @property
    def bmi_category(self):
        b = self.bmi
        if b is None:
            return None
        if b < 18.5: return "Underweight"
        if b < 25: return "Normal"
        if b < 30: return "Overweight"
        return "Obese"


class Prediction(db.Model):
    __tablename__ = "predictions"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    patient_id = db.Column(db.Integer, db.ForeignKey("patients.id"), nullable=False, index=True)

    image_path = db.Column(db.String(500), nullable=False)
    predicted_class = db.Column(db.String(32), nullable=False)
    confidence = db.Column(db.Float, nullable=False)
    benign_probability = db.Column(db.Float, nullable=True)
    malignant_probability = db.Column(db.Float, nullable=True)
    model_name = db.Column(db.String(120), nullable=True)
    analysis_date = db.Column(db.DateTime, default=datetime.datetime.utcnow)
    gradcam_path = db.Column(db.String(500), nullable=True)
    report_path = db.Column(db.String(500), nullable=True)
    report_id = db.Column(db.String(64), nullable=True)