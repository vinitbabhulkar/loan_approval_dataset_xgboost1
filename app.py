import os
import sys
import pickle
import traceback
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# Fallback feature list (matches standard Loan Approval prediction datasets)
DEFAULT_FEATURES = [
    'loan_id', 'no_of_dependents', 'education', 'self_employed',
    'income_annum', 'loan_amount', 'loan_term', 'cibil_score',
    'residential_assets_value', 'commercial_assets_value',
    'luxury_assets_value', 'bank_asset_value'
]

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'xgb_model.pkl')

model = None
feature_names = DEFAULT_FEATURES

# Load the trained model safely
try:
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, 'rb') as f:
            model = pickle.load(f)
        
        # Extract feature names if stored within the model object
        if hasattr(model, 'feature_names_in_'):
            feature_names = list(model.feature_names_in_)
        elif hasattr(model, 'get_booster'):
            try:
                booster_names = model.get_booster().feature_names
                if booster_names:
                    feature_names = booster_names
            except Exception:
                pass
        print(f"Model loaded successfully from {MODEL_PATH}")
    else:
        print(f"CRITICAL WARNING: Model file not found at {MODEL_PATH}")
except Exception as e:
    print(f"CRITICAL ERROR loading model: {str(e)}")
    traceback.print_exc()


@app.route('/', methods=['GET'])
def index():
    return render_template('index.html', features=feature_names)


@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({
            'status': 'error',
            'message': 'Model file (xgb_model.pkl) failed to load on the server. Ensure the file is committed to your repository.'
        }), 500

    try:
        data = request.get_json(force=True)
        if not data:
            return jsonify({'status': 'error', 'message': 'No JSON payload received.'}), 400

        # Construct input row adhering strictly to expected feature schema
        input_data = {}
        for feature in feature_names:
            val = data.get(feature, 0)
            try:
                input_data[feature] = [float(val)]
            except (ValueError, TypeError):
                input_data[feature] = [0.0]

        # Convert to Pandas DataFrame (XGBoost requires column names matching training data)
        df_input = pd.DataFrame(input_data)

        # Run inference
        prediction = int(model.predict(df_input)[0])

        # Get probabilities safely
        probabilities = [0.5, 0.5]
        if hasattr(model, 'predict_proba'):
            prob_arr = model.predict_proba(df_input)[0]
            probabilities = [float(prob_arr[0]), float(prob_arr[1])]

        # Get feature importance if available
        feature_importance = {}
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            feature_importance = {
                name: float(imp) for name, imp in zip(feature_names, importances)
            }

        return jsonify({
            'status': 'success',
            'prediction': prediction,
            'probabilities': {
                'rejected': round(probabilities[0] * 100, 2),
                'approved': round(probabilities[1] * 100, 2)
            },
            'feature_importance': feature_importance
        })

    except Exception as e:
        # Return explicit failure details for client debugging
        return jsonify({
            'status': 'error',
            'message': str(e),
            'traceback': traceback.format_exc()
        }), 500


# Catch any uncaught server exceptions and convert to explicit JSON instead of crash page
@app.errorhandler(Exception)
def handle_unexpected_error(error):
    response = {
        'status': 'error',
        'message': str(error),
        'type': type(error).__name__,
        'traceback': traceback.format_exc()
    }
    return jsonify(response), 500


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
