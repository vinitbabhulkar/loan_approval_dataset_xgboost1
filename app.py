import os
import pickle
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# Load the trained XGBoost model
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'xgb_model.pkl')

try:
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    
    # Extract feature names from model metadata or fallback to default schema
    if hasattr(model, 'feature_names_in_'):
        FEATURE_NAMES = list(model.feature_names_in_)
    elif hasattr(model, 'get_booster'):
        FEATURE_NAMES = model.get_booster().feature_names
    else:
        FEATURE_NAMES = [
            'loan_id', 'no_of_dependents', 'education', 'self_employed',
            'income_annum', 'loan_amount', 'loan_term', 'cibil_score',
            'residential_assets_value', 'commercial_assets_value',
            'luxury_assets_value', 'bank_asset_value'
        ]
except Exception as e:
    model = None
    FEATURE_NAMES = []
    print(f"Error loading model: {e}")

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html', features=FEATURE_NAMES)

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model pickle file not loaded correctly.'}), 500

    try:
        # Parse incoming JSON payload
        data = request.get_json(force=True)
        
        # Build array adhering strictly to feature ordering
        input_values = []
        for feature in FEATURE_NAMES:
            val = data.get(feature, 0)
            input_values.append(float(val))
            
        input_array = np.array(input_values).reshape(1, -1)
        
        # Compute prediction and probability distribution
        prediction = int(model.predict(input_array)[0])
        probabilities = model.predict_proba(input_array)[0].tolist()
        
        # Extract feature importances if available
        feature_importance = {}
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            feature_importance = {
                name: float(imp) for name, imp in zip(FEATURE_NAMES, importances)
            }

        return jsonify({
            'status': 'success',
            'prediction': prediction,
            'probabilities': {
                'rejected': round(probabilities[0] * 100, 2),
                'approved': round(probabilities[1] * 100, 2)
            },
            'feature_importance': feature_importance,
            'input_data': dict(zip(FEATURE_NAMES, input_values))
        })

    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
