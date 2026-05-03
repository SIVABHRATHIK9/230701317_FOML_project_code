"""
STEP 4 & 5: MODEL BUILDING + EVALUATION
=========================================
 
We train THREE models and compare them:
 
1. Decision Tree  — Interpretable, tree-based splits
2. Random Forest  — Ensemble of trees, reduces overfitting
3. K-Nearest Neighbors (KNN) — Distance-based, instance learning
 
WHY MULTIPLE MODELS?
  - No single model is best for all datasets
  - Comparing helps us understand bias-variance tradeoffs
  - Good ML practice = always benchmark
 
EVALUATION METRICS:
  - Accuracy    : % of correct predictions overall
  - Precision   : Of all "predicted X", how many were truly X?
  - Recall      : Of all "actual X", how many did we catch?
  - F1 Score    : Harmonic mean of Precision & Recall
  - Confusion Matrix : Visual grid of TP, FP, FN, TN per class
"""
 
import pandas as pd
import numpy as np
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import os
 
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay
)
 
os.makedirs('models', exist_ok=True)
os.makedirs('plots', exist_ok=True)
 
# ─────────────────────────────────────────────────────────────────────────────
# LOAD SAVED OBJECTS FROM PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────
preprocessor                    = joblib.load('models/preprocessor.pkl')
label_encoder                   = joblib.load('models/label_encoder.pkl')
X_train, X_test, y_train, y_test = joblib.load('data/train_test_split.pkl')
class_names                     = label_encoder.classes_
 
print("=" * 60)
print("STEP 4: MODEL BUILDING")
print("=" * 60)
 
# ─────────────────────────────────────────────────────────────────────────────
# 4.1  DEFINE MODELS
# ─────────────────────────────────────────────────────────────────────────────
models = {
    "Decision Tree": DecisionTreeClassifier(
        max_depth=10,           # Limit depth to prevent overfitting
        min_samples_split=5,    # Node must have ≥5 samples to split
        random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,       # 100 trees in the forest
        max_depth=12,
        min_samples_split=4,
        random_state=42,
        n_jobs=-1               # Use all CPU cores
    ),
    "KNN": KNeighborsClassifier(
        n_neighbors=7,          # Look at 7 nearest neighbors
        metric='euclidean',     # Euclidean distance
        weights='distance'      # Closer neighbors have more influence
    )
}
 
# ─────────────────────────────────────────────────────────────────────────────
# 4.2  TRAIN + EVALUATE EACH MODEL (inside a full Pipeline)
# ─────────────────────────────────────────────────────────────────────────────
results = {}
 
for name, clf in models.items():
    print(f"\n[Training] {name} ...")
 
    # Build full pipeline: preprocessing → classifier
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier',   clf)
    ])
 
    # FIT on training data
    pipeline.fit(X_train, y_train)
 
    # PREDICT on held-out test data
    y_pred = pipeline.predict(X_test)
 
    # METRICS
    acc       = accuracy_score(y_test, y_pred)
    report    = classification_report(y_test, y_pred,
                                      target_names=class_names, output_dict=True)
    cm        = confusion_matrix(y_test, y_pred)
 
    results[name] = {
        'pipeline':  pipeline,
        'accuracy':  acc,
        'report':    report,
        'cm':        cm,
        'y_pred':    y_pred
    }
 
    print(f"  Accuracy : {acc * 100:.2f}%")
    print(f"  F1-score (weighted): {report['weighted avg']['f1-score']:.4f}")
 
# ─────────────────────────────────────────────────────────────────────────────
# STEP 5: EVALUATION
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 5: EVALUATION")
print("=" * 60)
 
# ── 5.1  Full Classification Report ──────────────────────────────────────────
for name, res in results.items():
    print(f"\n{'─'*50}")
    print(f"MODEL: {name}")
    print(f"{'─'*50}")
    print(classification_report(y_test, res['y_pred'], target_names=class_names))
 
# ── 5.2  Accuracy Comparison Bar Chart ───────────────────────────────────────
model_names = list(results.keys())
accuracies  = [results[m]['accuracy'] * 100 for m in model_names]
 
plt.figure(figsize=(8, 5))
colors = ['#4C72B0', '#55A868', '#C44E52']
bars   = plt.bar(model_names, accuracies, color=colors, edgecolor='black', width=0.5)
plt.ylim(50, 100)
plt.title('Model Accuracy Comparison', fontsize=14, fontweight='bold')
plt.xlabel('Model', fontsize=12)
plt.ylabel('Accuracy (%)', fontsize=12)
for bar, acc in zip(bars, accuracies):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             f'{acc:.2f}%', ha='center', va='bottom', fontweight='bold')
plt.tight_layout()
plt.savefig('plots/model_accuracy_comparison.png', dpi=150)
plt.close()
print("\n  ✅ Saved: plots/model_accuracy_comparison.png")
 
# ── 5.3  Confusion Matrices ───────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(20, 6))
for ax, (name, res) in zip(axes, results.items()):
    disp = ConfusionMatrixDisplay(
        confusion_matrix=res['cm'],
        display_labels=class_names
    )
    disp.plot(ax=ax, colorbar=False, cmap='Blues')
    ax.set_title(f'{name}', fontsize=11, fontweight='bold')
    ax.set_xticklabels(class_names, rotation=30, ha='right', fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)
 
plt.suptitle('Confusion Matrices — All Models', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('plots/confusion_matrices.png', dpi=150)
plt.close()
print("  ✅ Saved: plots/confusion_matrices.png")
 
# ── 5.4  Feature Importance (Random Forest only) ─────────────────────────────
rf_pipeline = results['Random Forest']['pipeline']
rf_model    = rf_pipeline.named_steps['classifier']
prep        = rf_pipeline.named_steps['preprocessor']
 
# Get feature names after OneHotEncoding
num_features = prep.transformers_[0][2]
cat_features = (prep.transformers_[1][1]
                    .named_steps['onehot']
                    .get_feature_names_out(prep.transformers_[1][2]))
all_features = list(num_features) + list(cat_features)
 
importances = rf_model.feature_importances_
indices     = np.argsort(importances)[::-1][:15]  # Top 15
 
plt.figure(figsize=(10, 6))
plt.bar(range(15), importances[indices], color='steelblue', edgecolor='black')
plt.xticks(range(15), [all_features[i] for i in indices], rotation=40, ha='right', fontsize=9)
plt.title('Top 15 Feature Importances — Random Forest', fontsize=13, fontweight='bold')
plt.ylabel('Importance Score')
plt.tight_layout()
plt.savefig('plots/feature_importance.png', dpi=150)
plt.close()
print("  ✅ Saved: plots/feature_importance.png")
 
# ─────────────────────────────────────────────────────────────────────────────
# STEP 6: SAVE BEST MODEL
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 6: SAVING BEST MODEL")
print("=" * 60)
 
best_model_name = max(results, key=lambda m: results[m]['accuracy'])
best_pipeline   = results[best_model_name]['pipeline']
best_accuracy   = results[best_model_name]['accuracy']
 
joblib.dump(best_pipeline, 'models/best_model.pkl')
print(f"\n  🏆 Best Model : {best_model_name}")
print(f"  🎯 Accuracy   : {best_accuracy * 100:.2f}%")
print(f"  ✅ Saved      : models/best_model.pkl")
 
# Save all model pipelines individually
for name, res in results.items():
    fname = name.lower().replace(' ', '_') + '_pipeline.pkl'
    joblib.dump(res['pipeline'], f'models/{fname}')
    print(f"  ✅ Saved: models/{fname}")
 
print("\n✅ Model training, evaluation and saving complete!")
 
# ── Summary Table ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("SUMMARY TABLE")
print("=" * 60)
summary = []
for name, res in results.items():
    r = res['report']
    summary.append({
        'Model':      name,
        'Accuracy':   f"{res['accuracy']*100:.2f}%",
        'Precision':  f"{r['weighted avg']['precision']:.4f}",
        'Recall':     f"{r['weighted avg']['recall']:.4f}",
        'F1-Score':   f"{r['weighted avg']['f1-score']:.4f}",
    })
 
summary_df = pd.DataFrame(summary)
print(summary_df.to_string(index=False))