import os
import pickle
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# Feature list matching model schema
FEATURE_NAMES = [
    'loan_id',
    'no_of_dependents',
    'education',
    'self_employed',
    'income_annum',
    'loan_amount',
    'loan_term',
    'cibil_score',
    'residential_assets_value',
    'commercial_assets_value',
    'luxury_assets_value',
    'bank_asset_value'
]

# Get absolute path to model file
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'xgb_model.pkl')

# Load trained XGBoost model safely
model = None
try:
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, 'rb') as f:
            model = pickle.load(f)
        print("[INFO] Model successfully loaded.")
    else:
        print(f"[WARNING] Model file not found at: {MODEL_PATH}")
except Exception as e:
    print(f"[ERROR] Failed to load model: {e}")


@app.route('/', methods=['GET'])
def index():
    return render_template('index.html', features=FEATURE_NAMES)


@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'XGBoost model is not loaded on server.'}), 500

    try:
        input_data = []
        feature_values = {}

        for feature in FEATURE_NAMES:
            val = request.form.get(feature, 0)
            val_float = float(val) if val != '' else 0.0
            input_data.append(val_float)
            feature_values[feature] = val_float

        # Convert input data to DataFrame
        df_input = pd.DataFrame([input_data], columns=FEATURE_NAMES)

        # Make prediction
        prediction = int(model.predict(df_input)[0])
        probabilities = model.predict_proba(df_input)[0].tolist()

        # Extract feature importances
        try:
            importances = model.feature_importances_.tolist()
        except AttributeError:
            importances = [1.0 / len(FEATURE_NAMES)] * len(FEATURE_NAMES)

        response_payload = {
            'status': 'success',
            'prediction': prediction,
            'result_text': 'Loan Approved' if prediction == 1 else 'Loan Rejected',
            'probabilities': {
                'Rejected': round(probabilities[0] * 100, 2),
                'Approved': round(probabilities[1] * 100, 2)
            },
            'feature_importances': dict(zip(FEATURE_NAMES, importances)),
            'user_inputs': feature_values
        }

        return jsonify(response_payload)

    except Exception as e:
        return jsonify({'error': str(e)}), 400


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)
