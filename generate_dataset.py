"""
STEP 1: DATASET GENERATION
===========================
We generate a realistic synthetic dataset for diet recommendation.
In a real project, you'd use sources like:
  - Kaggle nutrition datasets
  - USDA food database
  - WHO BMI/calorie guidelines
 
Features generated:
  - age, gender, height, weight, activity_level, goal, health_condition
  - BMI, BMR, daily_calories (these are ENGINEERED features, added later in preprocessing too)
  - diet_plan (TARGET label - what we want to predict)
"""
 
import pandas as pd
import numpy as np
import os
 
np.random.seed(42)  # For reproducibility
 
N = 2000  # Number of samples
 
# ── Raw input features ──────────────────────────────────────────────────────
age            = np.random.randint(18, 70, N)
gender         = np.random.choice(['Male', 'Female'], N)
height_cm      = np.random.randint(150, 195, N)
weight_kg      = np.random.randint(45, 120, N)
activity_level = np.random.choice(
    ['Sedentary', 'Lightly Active', 'Moderately Active', 'Very Active'], N
)
goal           = np.random.choice(['Weight Loss', 'Weight Gain', 'Maintain Weight'], N)
health_condition = np.random.choice(
    ['None', 'Diabetes', 'Hypertension', 'High Cholesterol', 'Obesity'], N
)
 
# ── Engineered features (computed from raw inputs) ───────────────────────────
height_m = height_cm / 100
bmi = weight_kg / (height_m ** 2)
 
# BMR = Basal Metabolic Rate (Harris-Benedict equation)
# How many calories your body needs at complete rest
bmr = np.where(
    gender == 'Male',
    88.362 + (13.397 * weight_kg) + (4.799 * height_cm) - (5.677 * age),
    447.593 + (9.247 * weight_kg) + (3.098 * height_cm) - (4.330 * age)
)
 
# Activity multiplier to estimate total daily energy expenditure (TDEE)
activity_multiplier = {
    'Sedentary': 1.2,
    'Lightly Active': 1.375,
    'Moderately Active': 1.55,
    'Very Active': 1.725
}
daily_calories = np.array([
    bmr[i] * activity_multiplier[activity_level[i]] for i in range(N)
])
 
# ── Label generation (rule-assisted to create realistic patterns) ─────────────
# In a real dataset, labels come from nutritionist recommendations.
# Here we simulate realistic diet assignments based on health logic.
diet_plan = []
 
for i in range(N):
    b = bmi[i]
    g = goal[i]
    h = health_condition[i]
    a = activity_level[i]
 
    if h == 'Diabetes':
        diet_plan.append('Low Carb Diet')
    elif h == 'Hypertension':
        diet_plan.append('DASH Diet')
    elif h == 'High Cholesterol':
        diet_plan.append('Mediterranean Diet')
    elif g == 'Weight Loss' and b > 25:
        diet_plan.append('Calorie Deficit Diet')
    elif g == 'Weight Gain' and b < 18.5:
        diet_plan.append('High Protein Diet')
    elif g == 'Maintain Weight' and 18.5 <= b <= 24.9:
        diet_plan.append('Balanced Diet')
    elif h == 'Obesity' or b > 30:
        diet_plan.append('Calorie Deficit Diet')
    elif a == 'Very Active':
        diet_plan.append('High Protein Diet')
    else:
        diet_plan.append('Balanced Diet')
 
# ── Assemble DataFrame ────────────────────────────────────────────────────────
df = pd.DataFrame({
    'age':              age,
    'gender':           gender,
    'height_cm':        height_cm,
    'weight_kg':        weight_kg,
    'activity_level':   activity_level,
    'goal':             goal,
    'health_condition': health_condition,
    'bmi':              bmi.round(2),
    'bmr':              bmr.round(2),
    'daily_calories':   daily_calories.round(2),
    'diet_plan':        diet_plan   # ← TARGET column
})
 
# Introduce 5% missing values to simulate real-world noise
for col in ['age', 'weight_kg', 'activity_level']:
    mask = np.random.choice([True, False], size=N, p=[0.05, 0.95])
    df.loc[mask, col] = np.nan
 
os.makedirs('data', exist_ok=True)
df.to_csv('data/diet_dataset.csv', index=False)
 
print("✅ Dataset generated: data/diet_dataset.csv")
print(f"   Shape : {df.shape}")
print(f"\n   Diet Plan Distribution:\n{df['diet_plan'].value_counts()}")
print(f"\n   Sample rows:\n{df.head(3)}")