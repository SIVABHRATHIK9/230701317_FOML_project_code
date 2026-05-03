"""
STEP 7: FLASK WEB APPLICATION
==============================
This Flask app:
  1. Loads the saved ML pipeline (preprocessor + best model)
  2. Accepts user input from an HTML form
  3. Computes engineered features (BMI, BMR, etc.) on the fly
  4. Runs the prediction pipeline
  5. Returns a human-readable diet recommendation
 
KEY DESIGN DECISIONS:
  - We use the Pipeline object directly (no separate scaler/encoder steps)
  - LabelEncoder.inverse_transform() converts numeric prediction → diet name
  - BMI, BMR, daily_calories are computed server-side (user doesn't enter them)
  - handle_unknown='ignore' in OneHotEncoder handles unseen categories safely
"""
 
from flask import Flask, request, render_template, jsonify
import joblib
import numpy as np
import pandas as pd
 
app = Flask(__name__)
 
# ── Load saved artifacts once at startup ─────────────────────────────────────
model         = joblib.load('models/best_model.pkl')
label_encoder = joblib.load('models/label_encoder.pkl')
 
ACTIVITY_MULTIPLIERS = {
    'Sedentary':          1.2,
    'Lightly Active':     1.375,
    'Moderately Active':  1.55,
    'Very Active':        1.725
}
 
def compute_engineered_features(age, gender, height_cm, weight_kg, activity_level):
    """Re-create all engineered features from raw inputs."""
    height_m = height_cm / 100
    bmi      = round(weight_kg / (height_m ** 2), 2)
 
    if gender == 'Male':
        bmr = 88.362 + (13.397 * weight_kg) + (4.799 * height_cm) - (5.677 * age)
    else:
        bmr = 447.593 + (9.247 * weight_kg) + (3.098 * height_cm) - (4.330 * age)
    bmr = round(bmr, 2)
 
    daily_calories = round(bmr * ACTIVITY_MULTIPLIERS.get(activity_level, 1.2), 2)
 
    # BMI Category
    if bmi < 18.5:
        bmi_category = 'Underweight'
    elif bmi < 25:
        bmi_category = 'Normal'
    elif bmi < 30:
        bmi_category = 'Overweight'
    else:
        bmi_category = 'Obese'
 
    # Calorie Category
    if daily_calories < 1500:
        calorie_category = 'Low'
    elif daily_calories < 2000:
        calorie_category = 'Moderate'
    elif daily_calories < 2500:
        calorie_category = 'High'
    else:
        calorie_category = 'Very High'
 
    # Age Group
    if age < 30:
        age_group = 'Young'
    elif age < 50:
        age_group = 'Middle-aged'
    else:
        age_group = 'Senior'
 
    weight_height_ratio = round(weight_kg / height_cm, 4)
 
    return {
        'bmi':                  bmi,
        'bmr':                  bmr,
        'daily_calories':       daily_calories,
        'bmi_category':         bmi_category,
        'calorie_category':     calorie_category,
        'age_group':            age_group,
        'weight_height_ratio':  weight_height_ratio
    }
 
 
DIET_INFO = {
    'Balanced Diet': {
        'color':       '#27ae60',
        'icon':        '🥗',
        'description': 'A well-rounded diet with proper proportions of carbs, proteins, and fats.',
        'foods':       ['Whole grains', 'Lean proteins', 'Fruits & vegetables', 'Dairy', 'Healthy fats'],
        'avoid':       ['Processed foods', 'Excess sugar', 'Trans fats']
    },
    'High Protein Diet': {
        'color':       '#2980b9',
        'icon':        '💪',
        'description': 'Emphasizes protein intake to support muscle growth and weight gain.',
        'foods':       ['Chicken breast', 'Eggs', 'Greek yogurt', 'Legumes', 'Fish', 'Tofu'],
        'avoid':       ['Empty calories', 'Refined carbs', 'Sugary drinks']
    },
    'Calorie Deficit Diet': {
        'color':       '#e67e22',
        'icon':        '⚖️',
        'description': 'Reduces calorie intake below TDEE to promote gradual, healthy weight loss.',
        'foods':       ['Vegetables', 'Lean proteins', 'Fruits', 'Fiber-rich foods'],
        'avoid':       ['High-calorie snacks', 'Fried foods', 'Alcohol', 'Soda']
    },
    'Low Carb Diet': {
        'color':       '#8e44ad',
        'icon':        '🥦',
        'description': 'Minimizes carbohydrate intake to help manage blood sugar levels.',
        'foods':       ['Non-starchy vegetables', 'Meat', 'Fish', 'Nuts', 'Seeds', 'Olive oil'],
        'avoid':       ['Bread', 'Rice', 'Pasta', 'Sugar', 'Potatoes']
    },
    'Mediterranean Diet': {
        'color':       '#c0392b',
        'icon':        '🫒',
        'description': 'Heart-healthy diet rich in healthy fats, fiber, and antioxidants.',
        'foods':       ['Olive oil', 'Fish', 'Whole grains', 'Legumes', 'Fresh fruits', 'Nuts'],
        'avoid':       ['Red meat (limit)', 'Processed food', 'Refined grains']
    },
    'DASH Diet': {
        'color':       '#16a085',
        'icon':        '❤️',
        'description': 'Dietary Approaches to Stop Hypertension — reduces sodium, boosts potassium.',
        'foods':       ['Fruits', 'Vegetables', 'Low-fat dairy', 'Whole grains', 'Nuts'],
        'avoid':       ['Salt', 'Red meat', 'Sugary foods', 'Full-fat dairy']
    }
}
 
 
@app.route('/')
def home():
    return render_template('index.html')
 
 
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # ── 1. Parse form inputs ──────────────────────────────────────────────
        age              = int(request.form['age'])
        gender           = request.form['gender']
        height_cm        = float(request.form['height_cm'])
        weight_kg        = float(request.form['weight_kg'])
        activity_level   = request.form['activity_level']
        goal             = request.form['goal']
        health_condition = request.form['health_condition']
 
        # ── 2. Compute engineered features ───────────────────────────────────
        eng = compute_engineered_features(age, gender, height_cm, weight_kg, activity_level)
 
        # ── 3. Build input DataFrame (must match training columns exactly) ────
        input_data = pd.DataFrame([{
            'age':                 age,
            'gender':              gender,
            'height_cm':           height_cm,
            'weight_kg':           weight_kg,
            'activity_level':      activity_level,
            'goal':                goal,
            'health_condition':    health_condition,
            'bmi':                 eng['bmi'],
            'bmr':                 eng['bmr'],
            'daily_calories':      eng['daily_calories'],
            'bmi_category':        eng['bmi_category'],
            'calorie_category':    eng['calorie_category'],
            'age_group':           eng['age_group'],
            'weight_height_ratio': eng['weight_height_ratio']
        }])
 
        # ── 4. Predict ────────────────────────────────────────────────────────
        pred_encoded = model.predict(input_data)[0]
        pred_proba   = model.predict_proba(input_data)[0]
        diet_name    = label_encoder.inverse_transform([pred_encoded])[0]
        confidence   = round(max(pred_proba) * 100, 1)
 
        # All diet probabilities
        all_probs = {
            label_encoder.inverse_transform([i])[0]: round(p * 100, 1)
            for i, p in enumerate(pred_proba)
        }
 
        diet_details = DIET_INFO.get(diet_name, {})
 
        return render_template(
            'result.html',
            diet_name        = diet_name,
            confidence       = confidence,
            bmi              = eng['bmi'],
            bmi_category     = eng['bmi_category'],
            bmr              = eng['bmr'],
            daily_calories   = eng['daily_calories'],
            calorie_category = eng['calorie_category'],
            all_probs        = all_probs,
            diet_details     = diet_details,
            user_input       = request.form
        )
 
    except Exception as e:
        return render_template('index.html', error=str(e))
 
 
if __name__ == '__main__':
    app.run(debug=True, port=5000)
 