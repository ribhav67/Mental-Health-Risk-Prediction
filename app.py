from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression

app = Flask(__name__, template_folder='templates', static_folder='static', static_url_path='/static')

# Load the model and scaler
try:
    model = joblib.load("models/model.pkl")
    scaler = joblib.load("models/scaler.pkl")
except:
    # Fallback: Create a simple model for demo purposes
    model = None
    scaler = None

@app.route("/")
def home():
    """Render the main dashboard"""
    return render_template('index.html')
# Jenkins trigger test

@app.route("/predict", methods=["POST"])
def predict():
    """API endpoint for risk prediction"""
    try:
        data = request.json
       
        # Extract features from request
        age = float(data.get("Age", 30))
        screen_time = float(data.get("Daily_Screen_Time_Hours", 5))
        social_interactions = float(data.get("Social_Interactions_Per_Week", 3))
        meditation = float(data.get("Meditation_Practice", 15))
        chronic_condition = int(data.get("Has_Chronic_Condition", 0))
        
        # Create feature array with the 5 main features
        features = np.array([[age, screen_time, social_interactions, meditation, chronic_condition]])
        
        # Simple risk assessment logic based on the features
        # This is a fallback if the saved model can't be loaded
        risk_score = 0
        
        # Scoring logic
        if screen_time > 8:
            risk_score += 1
        if social_interactions < 2:
            risk_score += 1
        if meditation < 10:
            risk_score += 1
        if chronic_condition == 1:
            risk_score += 1
        if age > 50 or age < 18:
            risk_score += 1
            
        # Normalize to 0-2 range
        if risk_score >= 4:
            risk_level = 2  # High risk
        elif risk_score >= 2:
            risk_level = 1  # Medium risk
        else:
            risk_level = 0  # Low risk
        
        return jsonify({"risk_level": int(risk_level)}), 200
    except Exception as e:
        print(f"Prediction error: {str(e)}")
        return jsonify({"error": str(e)}), 400

if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0', port=5000)
