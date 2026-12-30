import os
import re
import math
from pathlib import Path
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from dotenv import load_dotenv
from flask import (
    Flask,
    render_template,
    request,
    jsonify,
    session,
    redirect,
)

from database import predictions_collection
from auth_routes import auth


# ============================================================
# ENVIRONMENT AND FLASK CONFIGURATION
# ============================================================

load_dotenv()

app = Flask(__name__)

app.config["SECRET_KEY"] = os.getenv("SECRET_KEY")

if not app.config["SECRET_KEY"]:
    raise RuntimeError("SECRET_KEY is missing from the .env file")

app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

app.register_blueprint(auth)


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "disease_model.pkl"
FEATURE_PATH = BASE_DIR / "symptom_features.pkl"

DATA_FOLDER = BASE_DIR / "data"

DESCRIPTION_PATH = DATA_FOLDER / "description.csv"
MEDICATION_PATH = DATA_FOLDER / "medications.csv"
PRECAUTION_PATH = DATA_FOLDER / "precautions.csv"
DIET_PATH = DATA_FOLDER / "diets.csv"
WORKOUT_PATH = DATA_FOLDER / "workout.csv"


# ============================================================
# CHECK REQUIRED FILES
# ============================================================

required_files = [
    MODEL_PATH,
    FEATURE_PATH,
    DESCRIPTION_PATH,
    MEDICATION_PATH,
    PRECAUTION_PATH,
    DIET_PATH,
    WORKOUT_PATH,
]

for file_path in required_files:
    if not file_path.exists():
        raise FileNotFoundError(
            f"Required file was not found: {file_path}"
        )


# ============================================================
# LOAD MACHINE LEARNING MODEL
# ============================================================

print("\nLoading disease prediction model...")

model = joblib.load(MODEL_PATH)
symptom_features = joblib.load(FEATURE_PATH)

print("Model loaded successfully!")
print(f"Number of symptoms: {len(symptom_features)}")


# ============================================================
# LOAD MEDICAL REFERENCE DATA
# ============================================================

print("Loading medical information...")

description_df = pd.read_csv(DESCRIPTION_PATH)
medication_df = pd.read_csv(MEDICATION_PATH)
precaution_df = pd.read_csv(PRECAUTION_PATH)
diet_df = pd.read_csv(DIET_PATH)
workout_df = pd.read_csv(WORKOUT_PATH)

for dataframe in [
    description_df,
    medication_df,
    precaution_df,
    diet_df,
    workout_df,
]:
    dataframe.columns = (
        dataframe.columns.astype(str).str.strip()
    )

print("Medical information loaded successfully!")


# ============================================================
# NORMALIZED SYMPTOM LOOKUP
# ============================================================

symptom_lookup = {
    str(symptom).strip().lower(): symptom
    for symptom in symptom_features
}


# ============================================================
# VALIDATION HELPERS
# ============================================================

def validation_error(message, status_code=400):
    """Create a consistent validation error response."""
    return jsonify({
        "success": False,
        "message": message,
    }), status_code


def validate_patient(patient):
    """
    Validate patient data received from the browser.

    Required:
        name
        age

    Optional:
        gender
        blood_group
        height_cm
        weight_kg
        age_group
    """

    if not isinstance(patient, dict):
        return None, "Patient information must be an object."

    # ----------------------------
    # PATIENT NAME
    # ----------------------------

    name = patient.get("name")

    if not isinstance(name, str):
        return None, "Please enter a valid patient name."

    name = name.strip()

    if not 2 <= len(name) <= 80:
        return None, "Patient name must contain 2 to 80 characters."

    if not any(character.isalpha() for character in name):
        return None, "Patient name must contain letters."

    if any(ord(character) < 32 for character in name):
        return None, "Patient name contains invalid characters."

    # ----------------------------
    # AGE
    # ----------------------------

    age = patient.get("age")

    if isinstance(age, bool) or age is None:
        return None, "Please provide a valid patient age."

    try:
        numeric_age = float(age)
    except (TypeError, ValueError):
        return None, "Age must be a number between 0 and 120."

    if (
        not math.isfinite(numeric_age)
        or not numeric_age.is_integer()
        or not 0 <= numeric_age <= 120
    ):
        return None, "Age must be a whole number between 0 and 120."

    # ----------------------------
    # OPTIONAL TEXT FIELDS
    # ----------------------------

    optional_fields = {
        "gender": 30,
        "blood_group": 10,
        "age_group": 30,
    }

    cleaned_optional = {}

    for field, maximum_length in optional_fields.items():
        value = patient.get(field)

        if value is None:
            cleaned_optional[field] = ""
            continue

        if not isinstance(value, str):
            return None, f"Invalid {field.replace('_', ' ')} value."

        value = value.strip()

        if len(value) > maximum_length:
            return None, f"{field.replace('_', ' ').title()} is too long."

        if any(ord(character) < 32 for character in value):
            return None, f"Invalid characters in {field.replace('_', ' ')}."

        cleaned_optional[field] = value

    # ----------------------------
    # OPTIONAL HEIGHT AND WEIGHT
    # ----------------------------

    numeric_fields = {
        "height_cm": (30, 250),
        "weight_kg": (1, 500),
    }

    cleaned_numbers = {}

    for field, (minimum, maximum) in numeric_fields.items():
        value = patient.get(field)

        if value is None or value == "":
            cleaned_numbers[field] = None
            continue

        if isinstance(value, bool):
            return None, f"Invalid {field.replace('_', ' ')} value."

        try:
            number = float(value)
        except (TypeError, ValueError):
            return None, f"{field.replace('_', ' ').title()} must be numeric."

        if (
            not math.isfinite(number)
            or not minimum <= number <= maximum
        ):
            return None, (
                f"{field.replace('_', ' ').title()} must be "
                f"between {minimum} and {maximum}."
            )

        cleaned_numbers[field] = number

    cleaned_patient = {
        "name": name,
        "age": int(numeric_age),
        **cleaned_optional,
        **cleaned_numbers,
    }

    return cleaned_patient, None


def validate_symptoms(selected_symptoms):
    """Validate and normalize the submitted symptom list."""

    if not isinstance(selected_symptoms, list):
        return None, "Symptoms must be provided as a list."

    if not selected_symptoms:
        return None, "Please select at least one symptom."

    # Limit request size and model input complexity.
    if len(selected_symptoms) > 50:
        return None, "Please select no more than 50 symptoms per assessment."

    normalized = []

    for symptom in selected_symptoms:

        if not isinstance(symptom, str):
            return None, "Each symptom must be a text value."

        symptom = symptom.strip().lower()

        if not symptom or len(symptom) > 150:
            return None, "One or more symptoms contain invalid text."

        if any(ord(character) < 32 for character in symptom):
            return None, "Symptoms contain invalid characters."

        if symptom not in symptom_lookup:
            return None, (
                "One or more selected symptoms are not recognized "
                "by the trained model. Please select valid symptoms."
            )

        normalized.append(symptom)

    if len(set(normalized)) != len(normalized):
        return None, "Duplicate symptoms are not allowed."

    # Return canonical feature names from the trained model.
    canonical_symptoms = [
        symptom_lookup[symptom]
        for symptom in normalized
    ]

    return canonical_symptoms, None


# ============================================================
# FIND DISEASE ROW
# ============================================================

def find_disease_row(dataframe, disease):

    possible_columns = {
        "disease",
        "diseases",
        "prognosis",
    }

    disease_column = None

    for column in dataframe.columns:
        if str(column).strip().lower() in possible_columns:
            disease_column = column
            break

    if disease_column is None:
        return None

    disease_name = str(disease).strip().lower()

    matches = dataframe[
        dataframe[disease_column]
        .astype(str)
        .str.strip()
        .str.lower()
        == disease_name
    ]

    if matches.empty:
        return None

    return matches.iloc[0]


# ============================================================
# GET FIRST INFORMATION COLUMN
# ============================================================

def get_information_value(dataframe, disease_row, default_message):

    if disease_row is None:
        return default_message

    ignored_columns = {
        "disease",
        "diseases",
        "prognosis",
    }

    for column in dataframe.columns:

        if str(column).strip().lower() not in ignored_columns:

            value = disease_row[column]

            if pd.notna(value):
                value = str(value).strip()

                if value:
                    return value

    return default_message


# ============================================================
# SPECIALIST RECOMMENDATION
# ============================================================

def get_specialist(disease):

    disease_lower = disease.lower()

    specialist_map = {
        "migraine": "Neurologist",
        "parkinson": "Neurologist",
        "epilepsy": "Neurologist",
        "multiple sclerosis": "Neurologist",
        "brachial neuritis": "Neurologist",
        "peripheral nerve disorder": "Neurologist",
        "concussion": "Neurologist",

        "anxiety": "Psychiatrist",
        "panic disorder": "Psychiatrist",
        "depression": "Psychiatrist",
        "schizophrenia": "Psychiatrist",
        "personality disorder": "Psychiatrist",

        "pneumonia": "Pulmonologist",
        "asthma": "Pulmonologist",
        "bronchitis": "Pulmonologist",
        "copd": "Pulmonologist",
        "bronchospasm": "Pulmonologist",
        "croup": "Pulmonologist",

        "heart attack": "Cardiologist",
        "heart failure": "Cardiologist",
        "heart disease": "Cardiologist",
        "angina": "Cardiologist",
        "bradycardia": "Cardiologist",
        "hypertension": "Cardiologist",
        "cardiac": "Cardiologist",

        "diabetes": "Endocrinologist",
        "hypoglycemia": "Endocrinologist",

        "kidney": "Nephrologist",
        "urinary tract infection": "Urologist",
        "cystitis": "Urologist",
        "blood in urine": "Urologist",
        "prostatic": "Urologist",

        "gastroenteritis": "Gastroenterologist",
        "esophagitis": "Gastroenterologist",
        "gastrointestinal": "Gastroenterologist",
        "ulcer": "Gastroenterologist",
        "hiatal hernia": "Gastroenterologist",
        "constipation": "Gastroenterologist",
        "hemorrhoids": "Gastroenterologist",

        "liver": "Hepatologist",

        "gallstone": "Gastroenterologist",
        "cholecystitis": "Gastroenterologist",
        "pancreatitis": "Gastroenterologist",

        "dermatitis": "Dermatologist",
        "eczema": "Dermatologist",
        "psoriasis": "Dermatologist",
        "skin": "Dermatologist",
        "rash": "Dermatologist",
        "acne": "Dermatologist",
        "stye": "Ophthalmologist",

        "conjunctivitis": "Ophthalmologist",
        "cornea": "Ophthalmologist",
        "macular degeneration": "Ophthalmologist",

        "sinusitis": "ENT Specialist",
        "ear": "ENT Specialist",
        "otitis": "ENT Specialist",
        "eustachian tube": "ENT Specialist",
        "nose disorder": "ENT Specialist",
        "strep throat": "ENT Specialist",

        "arthritis": "Orthopedic Specialist",
        "bursitis": "Orthopedic Specialist",
        "herniated disk": "Orthopedic Specialist",
        "spinal stenosis": "Orthopedic Specialist",
        "spondylosis": "Orthopedic Specialist",
        "back pain": "Orthopedic Specialist",
        "sprain": "Orthopedic Specialist",
        "injury to the arm": "Orthopedic Specialist",
        "injury to the leg": "Orthopedic Specialist",
        "injury to the trunk": "Orthopedic Specialist",

        "pregnancy": "Gynecologist / Obstetrician",
        "menstruation": "Gynecologist",
        "menstrual": "Gynecologist",
        "vaginitis": "Gynecologist",
        "vaginal": "Gynecologist",
        "vulvodynia": "Gynecologist",
        "pelvic inflammatory": "Gynecologist",
        "abortion": "Gynecologist / Obstetrician",

        "allergy": "Allergist / Immunologist",
        "allergies": "Allergist / Immunologist",

        "dental caries": "Dentist",
        "gum disease": "Dentist",

        "sepsis": "Infectious Disease Specialist",
        "common cold": "General Physician",
        "infection": "General Physician",

        "sleep apnea": "Sleep Medicine Specialist",

        "sickle cell": "Hematologist",
    }

    for keyword, specialist in specialist_map.items():
        if keyword in disease_lower:
            return specialist

    return "General Physician"


# ============================================================
# HOME / NEW ASSESSMENT PAGE
# ============================================================

@app.route("/")
def home():

    if "user_id" not in session:
        return redirect("/login")

    return render_template(
        "index.html",
        symptoms=symptom_features,
        user_name=session.get("user_name", "Patient"),
        user_email=session.get("user_email", ""),
    )


# ============================================================
# PREDICT DISEASE — B12.2 VALIDATED ENDPOINT
# ============================================================

@app.route("/predict", methods=["POST"])
def predict():

    # Require login before processing patient data.
    if "user_id" not in session:
        return jsonify({
            "success": False,
            "message": "Please log in before starting an assessment.",
            "redirect": "/login",
        }), 401

    # Reject requests with an unsupported content type.
    if not request.is_json:
        return validation_error(
            "Content-Type must be application/json."
        )

    # Reject excessively large requests.
    if request.content_length is not None:
        if request.content_length > 100_000:
            return validation_error(
                "The request is too large."
            ), 413

    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return validation_error(
            "Invalid JSON request. Please submit valid assessment data."
        )

    # ----------------------------
    # VALIDATE PATIENT
    # ----------------------------

    patient, patient_error = validate_patient(
        data.get("patient")
    )

    if patient_error:
        return validation_error(patient_error)

    # ----------------------------
    # VALIDATE SYMPTOMS
    # ----------------------------

    selected_symptoms, symptoms_error = validate_symptoms(
        data.get("symptoms")
    )

    if symptoms_error:
        return validation_error(symptoms_error)

    try:

        # ----------------------------
        # BUILD MODEL INPUT
        # ----------------------------

        selected_normalized = {
            str(symptom).strip().lower()
            for symptom in selected_symptoms
        }

        input_data = np.zeros(
            len(symptom_features),
            dtype=int,
        )

        for index, symptom in enumerate(symptom_features):
            if str(symptom).strip().lower() in selected_normalized:
                input_data[index] = 1

        input_df = pd.DataFrame(
            [input_data],
            columns=symptom_features,
        )

        # ----------------------------
        # PREDICT DISEASE
        # ----------------------------

        prediction = model.predict(input_df)
        predicted_disease = str(prediction[0]).strip()

        # ----------------------------
        # CONFIDENCE / TOP 3
        # ----------------------------

        confidence = None
        top_predictions = []

        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(input_df)[0]

            top_indexes = np.argsort(probabilities)[::-1][:3]

            for index in top_indexes:

                probability = float(probabilities[index] * 100)

                top_predictions.append({
                    "disease": str(model.classes_[index]),
                    "confidence": round(probability, 2),
                })

            if top_predictions:
                confidence = top_predictions[0]["confidence"]

        if confidence is None:
            confidence_status = "Unavailable"
        elif confidence < 40:
            confidence_status = "Low confidence"
        elif confidence < 70:
            confidence_status = "Moderate confidence"
        else:
            confidence_status = "High confidence"

        # ----------------------------
        # DESCRIPTION
        # ----------------------------

        description_row = find_disease_row(
            description_df,
            predicted_disease,
        )

        description = get_information_value(
            description_df,
            description_row,
            "No description available.",
        )

        # ----------------------------
        # MEDICATION INFORMATION
        # ----------------------------

        medication_row = find_disease_row(
            medication_df,
            predicted_disease,
        )

        medications = get_information_value(
            medication_df,
            medication_row,
            "No medication information available.",
        )

        # ----------------------------
        # PRECAUTIONS
        # ----------------------------

        precaution_row = find_disease_row(
            precaution_df,
            predicted_disease,
        )

        precautions = []

        if precaution_row is not None:

            ignored_columns = {
                "disease",
                "diseases",
                "prognosis",
            }

            for column in precaution_df.columns:

                if str(column).strip().lower() in ignored_columns:
                    continue

                value = precaution_row[column]

                if pd.notna(value):
                    value = str(value).strip()

                    if value:
                        precautions.append(value)

        # ----------------------------
        # DIET
        # ----------------------------

        diet_row = find_disease_row(
            diet_df,
            predicted_disease,
        )

        diet = get_information_value(
            diet_df,
            diet_row,
            "No diet information available.",
        )

        # ----------------------------
        # WORKOUT / LIFESTYLE
        # ----------------------------

        workout_row = find_disease_row(
            workout_df,
            predicted_disease,
        )

        workout = get_information_value(
            workout_df,
            workout_row,
            "No workout information available.",
        )

        # ----------------------------
        # SPECIALIST
        # ----------------------------

        specialist = get_specialist(predicted_disease)

        # ----------------------------
        # SAVE PREDICTION HISTORY
        # ----------------------------

        prediction_record = {
            # Never trust a client-provided user ID.
            "user_id": session["user_id"],
            "user_email": session.get("user_email", ""),
            "disease": predicted_disease,
            "confidence": confidence,
            "confidence_status": confidence_status,
            "symptoms": selected_symptoms,
            "specialist": specialist,
            "created_at": datetime.now(timezone.utc),
        }

        predictions_collection.insert_one(prediction_record)

        # ----------------------------
        # RESPONSE
        # ----------------------------

        return jsonify({
            "success": True,
            "disease": predicted_disease,
            "confidence": confidence,
            "confidence_status": confidence_status,
            "top_predictions": top_predictions,
            "specialist": specialist,
            "description": description,
            "medications": medications,
            "precautions": precautions,
            "diet": diet,
            "workout": workout,
            "selected_symptoms": selected_symptoms,
            "disclaimer": (
                "This system provides educational information "
                "and is not a medical diagnosis or prescription. "
                "Please consult a qualified healthcare professional."
            ),
        })

    except Exception:
        # Keep technical details in the server logs only.
        app.logger.exception("Prediction processing failed")

        return jsonify({
            "success": False,
            "message": (
                "An unexpected error occurred while processing "
                "the prediction. Please try again."
            ),
        }), 500


# ============================================================
# RUN APPLICATION
# ============================================================

if __name__ == "__main__":

    print("\n" + "=" * 60)
    print("       INTELLIGENT DISEASE PREDICTION")
    print("              MEDIPREDICT AI")
    print("=" * 60)

    print(f"\nLoaded {len(symptom_features)} symptoms")
    print("\nStarting Flask server...")
    print("Open your browser and visit:")
    print("http://127.0.0.1:5000")
    print("\nPress CTRL + C to stop the server.")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True,
    )