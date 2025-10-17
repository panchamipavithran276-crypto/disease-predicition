# blueprint.py
from flask import Blueprint, render_template, request
import pickle, json
from pathlib import Path

symptom_bp = Blueprint('symptom_bp', __name__, template_folder='templates')

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "disease_model.pkl"
FEATURES_PATH = BASE_DIR / "model" / "features_list.json"

# Load model and metadata if available
model = None
label_encoder = None
features = []

if MODEL_PATH.exists():
    model, label_encoder = pickle.load(open(MODEL_PATH, "rb"))

if FEATURES_PATH.exists():
    features = json.load(open(FEATURES_PATH, "r"))


@symptom_bp.route('/symptom-disease')
def home():
    if not features:
        return "<h3>⚠️ Symptom model not ready. Run the training script first.</h3>"
    return render_template('symptom_home.html', symptoms=features)


@symptom_bp.route('/symptom-disease/predict', methods=['POST'])
def predict():
    selected = request.form.getlist('symptoms')
    if not selected:
        return "<h3>Please select at least one symptom.</h3>"

    # Build input vector in same order as features saved during training
    input_vec = [1 if f in selected else 0 for f in features]

    if model is None:
        return "<h3>⚠️ Model not loaded. Train first.</h3>"

    pred_class = model.predict([input_vec])[0]
    disease = label_encoder.inverse_transform([pred_class])[0]
    return render_template('predict.html', disease=disease, selected=selected)
