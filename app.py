import os
import pickle
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# Model features as defined in your XGBoost model metadata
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

# Ensure correct path standard across local and Render environments
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'xgb_model.pkl')

# Load trained XGBoost model
model = None
if os.path.exists(MODEL_PATH):
    try:
        with open(MODEL_PATH, 'rb') as f:
            model = pickle.load(f)
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")
else:
    print(f"Warning: '{MODEL_PATH}' not found at path {MODEL_PATH}")


@app.route('/', methods=['GET'])
def index():
    return render_template('index.html', features=FEATURE_NAMES)


@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model file not loaded on server.'}), 500

    try:
        # Extract inputs from request form
        input_data = []
        feature_values = {}
        
        for feature in FEATURE_NAMES:
            val = request.form.get(feature, 0)
            val_float = float(val) if val != '' else 0.0
            input_data.append(val_float)
            feature_values[feature] = val_float

        # Convert to DataFrame matching model input format
        df_input = pd.DataFrame([input_data], columns=FEATURE_NAMES)
        
        # Make Prediction
        prediction = int(model.predict(df_input)[0])
        probabilities = model.predict_proba(df_input)[0].tolist()

        # Extract feature importances safely
        try:
            importances = model.feature_importances_.tolist()
        except AttributeError:
            importances = [1 / len(FEATURE_NAMES)] * len(FEATURE_NAMES)

        # Build response JSON
        response = {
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
        return jsonify(response)

    except Exception as e:
        return jsonify({'error': str(e)}), 400


if __name__ == '__main__':
    # Bind to PORT provided by Render environment, default to 5000 locally
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)
