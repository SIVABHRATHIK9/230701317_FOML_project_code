"""
STEP 2 & 3: DATA PREPROCESSING + FEATURE ENGINEERING
======================================================
 
PREPROCESSING covers:
  1. Loading the dataset
  2. Handling missing values
  3. Encoding categorical variables with OneHotEncoder
  4. Feature scaling with StandardScaler
 
FEATURE ENGINEERING covers:
  - BMI  : Body Mass Index — measures obesity level
  - BMR  : Basal Metabolic Rate — calories burned at rest
  - TDEE : Total Daily Energy Expenditure — actual calorie need
  - BMI Category — converts numeric BMI into clinical bands
  - Calorie Surplus/Deficit — difference between TDEE and target calories
 
WHY THESE FEATURES MATTER:
  - BMI directly correlates with diet type (obese → deficit diet)
  - BMR personalizes calorie targets by body composition
  - Activity multiplier adjusts for lifestyle, not just weight
  - Encoding avoids ordinal bias (e.g., Male=0, Female=1 implies order)
"""
 
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import joblib
import os
 
os.makedirs('models', exist_ok=True)
os.makedirs('data', exist_ok=True)
 
# ─────────────────────────────────────────────────────────────────────────────
# 2.1  LOAD DATA
# ─────────────────────────────────────────────────────────────────────────────
df = pd.read_csv('data/diet_dataset.csv')
print("=" * 60)
print("STEP 2: DATA PREPROCESSING")
print("=" * 60)
print(f"\n[INFO] Dataset shape: {df.shape}")
print(f"\n[INFO] Missing values per column:\n{df.isnull().sum()}")
print(f"\n[INFO] Data types:\n{df.dtypes}")
 
# ─────────────────────────────────────────────────────────────────────────────
# 2.2  HANDLE MISSING VALUES
# ─────────────────────────────────────────────────────────────────────────────
# Strategy:
#   - Numeric columns  → fill with MEDIAN (robust to outliers)
#   - Categorical cols → fill with MODE  (most frequent value)
 
numeric_cols     = ['age', 'height_cm', 'weight_kg', 'bmi', 'bmr', 'daily_calories']
categorical_cols = ['gender', 'activity_level', 'goal', 'health_condition']
 
for col in numeric_cols:
    if df[col].isnull().sum() > 0:
        median_val = df[col].median()
        df[col].fillna(median_val, inplace=True)
        print(f"  ✅ Filled missing '{col}' with median={median_val:.2f}")
 
for col in categorical_cols:
    if df[col].isnull().sum() > 0:
        mode_val = df[col].mode()[0]
        df[col].fillna(mode_val, inplace=True)
        print(f"  ✅ Filled missing '{col}' with mode='{mode_val}'")
 
print(f"\n[INFO] Missing values after imputation: {df.isnull().sum().sum()}")
 
# ─────────────────────────────────────────────────────────────────────────────
# 3.0  FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 3: FEATURE ENGINEERING")
print("=" * 60)
 
# BMI Category — converts numeric BMI into clinically meaningful bands
# WHY: The ML model can learn different patterns for underweight vs obese
def bmi_category(bmi):
    if bmi < 18.5:
        return 'Underweight'
    elif bmi < 25:
        return 'Normal'
    elif bmi < 30:
        return 'Overweight'
    else:
        return 'Obese'
 
df['bmi_category'] = df['bmi'].apply(bmi_category)
print("  ✅ Added 'bmi_category'  — clinical BMI bands")
 
# Calorie Need Category — groups daily calorie requirement into bands
# WHY: Helps model distinguish high-energy athletes from sedentary users
df['calorie_category'] = pd.cut(
    df['daily_calories'],
    bins=[0, 1500, 2000, 2500, 9999],
    labels=['Low', 'Moderate', 'High', 'Very High']
)
print("  ✅ Added 'calorie_category' — calorie need bands")
 
# Age Group — life-stage matters for nutrition
# WHY: A 20-year-old and a 60-year-old need very different diets
def age_group(age):
    if age < 30:
        return 'Young'
    elif age < 50:
        return 'Middle-aged'
    else:
        return 'Senior'
 
df['age_group'] = df['age'].apply(age_group)
print("  ✅ Added 'age_group'     — life-stage grouping")
 
# Weight-to-Height Ratio (alternative body metric)
df['weight_height_ratio'] = (df['weight_kg'] / df['height_cm']).round(4)
print("  ✅ Added 'weight_height_ratio' — lean body metric")
 
print(f"\n[INFO] Dataset shape after feature engineering: {df.shape}")
print(f"\n[INFO] New features preview:\n{df[['bmi','bmi_category','daily_calories','calorie_category','age_group']].head()}")
 
# ─────────────────────────────────────────────────────────────────────────────
# 2.3  SEPARATE FEATURES & TARGET
# ─────────────────────────────────────────────────────────────────────────────
X = df.drop(columns=['diet_plan'])
y = df['diet_plan']
 
# Encode target labels
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
print(f"\n[INFO] Target classes: {list(label_encoder.classes_)}")
 
# Save label encoder for use in Flask app
joblib.dump(label_encoder, 'models/label_encoder.pkl')
print("  ✅ Saved label_encoder → models/label_encoder.pkl")
 
# ─────────────────────────────────────────────────────────────────────────────
# 2.4  DEFINE COLUMN TYPES FOR PIPELINE
# ─────────────────────────────────────────────────────────────────────────────
numeric_features     = ['age', 'height_cm', 'weight_kg', 'bmi', 'bmr',
                        'daily_calories', 'weight_height_ratio']
 
categorical_features = ['gender', 'activity_level', 'goal', 'health_condition',
                        'bmi_category', 'calorie_category', 'age_group']
 
# ─────────────────────────────────────────────────────────────────────────────
# 2.5  BUILD PREPROCESSING PIPELINE
# ─────────────────────────────────────────────────────────────────────────────
# A Pipeline chains steps so:
#   1. Imputer fills any remaining NaN
#   2. Scaler normalizes numeric features (important for KNN, SVM)
#   3. OneHotEncoder converts categories to binary columns (no ordinal bias)
 
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler',  StandardScaler())       # z-score normalization: (x-mean)/std
])
 
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot',  OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])
 
preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer,     numeric_features),
    ('cat', categorical_transformer, categorical_features)
])
 
# ─────────────────────────────────────────────────────────────────────────────
# 2.6  TRAIN / TEST SPLIT
# ─────────────────────────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)
 
print(f"\n[INFO] Train size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")
 
# Save preprocessor and split data
joblib.dump(preprocessor, 'models/preprocessor.pkl')
joblib.dump((X_train, X_test, y_train, y_test), 'data/train_test_split.pkl')
joblib.dump(X.columns.tolist(), 'models/feature_columns.pkl')
 
print("  ✅ Saved preprocessor     → models/preprocessor.pkl")
print("  ✅ Saved train/test split → data/train_test_split.pkl")
print("  ✅ Saved feature columns  → models/feature_columns.pkl")
print("\n✅ Preprocessing & Feature Engineering complete!")