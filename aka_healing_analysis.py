import pandas as pd
import numpy as np
import xgboost as xgb
import shap
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# AKA STUMP HEALING PREDICTION MODEL
# Uses XGBoost + SHAP for interpretable AI insights
# ============================================================================

print("="*70)
print("AKA STUMP HEALING PREDICTOR - Prospective Data Analysis")
print("="*70)

# 1. LOAD DATA
# Ensure your CSV columns match the Google Form names exactly
print("\n[1] Loading data from Google Forms CSV...")
df = pd.read_csv('aka_data.csv')
print(f"✓ Loaded {len(df)} patient records")
print(f"✓ Columns: {list(df.columns)}")

# 2. DATA VALIDATION & CLEANING
print("\n[2] Data validation...")
required_features = [
    'Age', 'Hemoglobin', 'HbA1c', 'Serum_Sodium', 
    'Serum_Albumin', 'Serum_Creatinine', 'Doppler_Grade', 
    'Surgeon_Gut_Feeling', 'Neutrophils_pct', 'Lymphocytes_pct', 
    'WBC_Count', '14_Day_Outcome'
]

missing_cols = [col for col in required_features if col not in df.columns]
if missing_cols:
    print(f"⚠️  WARNING: Missing columns: {missing_cols}")
    print("   Please ensure your CSV has these columns from the Google Form")
else:
    print("✓ All required columns present")

# Check for missing values
missing_data = df[required_features].isnull().sum()
if missing_data.sum() > 0:
    print(f"\n⚠️  Missing values detected:")
    print(missing_data[missing_data > 0])
    print("\nRemoving rows with missing values...")
    df = df.dropna(subset=required_features)
    print(f"✓ Retained {len(df)} complete records")

# 3. FEATURE ENGINEERING
print("\n[3] Engineering features...")

# Calculate Neutrophil-to-Lymphocyte Ratio (NLR)
df['NLR'] = df['Neutrophils_pct'] / (df['Lymphocytes_pct'] + 1e-6)  # Avoid division by zero
print(f"✓ NLR calculated (mean: {df['NLR'].mean():.2f}, range: {df['NLR'].min():.2f}-{df['NLR'].max():.2f})")

# Calculate Prognostic Nutritional Index (PNI)
# Formula: (10 * Albumin) + (0.005 * Total Lymphocyte Count)
df['PNI'] = (10 * df['Serum_Albumin']) + (0.005 * df['WBC_Count'] * (df['Lymphocytes_pct']/100))
print(f"✓ PNI calculated (mean: {df['PNI'].mean():.2f})")

# 4. DEFINE TARGET & FEATURES
print("\n[4] Setting up classification task...")

# Target (y): 0 = Healing, 1 = Complication/Failure (Outcome >= 1)
df['Target'] = (df['14_Day_Outcome'] >= 1).astype(int)

class_counts = df['Target'].value_counts()
print(f"✓ Class distribution:")
print(f"   Healed (0): {class_counts[0]} patients ({class_counts[0]/len(df)*100:.1f}%)")
print(f"   Complication (1): {class_counts[1]} patients ({class_counts[1]/len(df)*100:.1f}%)")

features = [
    'Age', 'Hemoglobin', 'HbA1c', 'Serum_Sodium', 
    'Serum_Albumin', 'Serum_Creatinine', 'Doppler_Grade', 
    'Surgeon_Gut_Feeling', 'NLR', 'PNI'
]

X = df[features].copy()
y = df['Target'].copy()

# Verify no missing values in features
print(f"✓ Feature matrix shape: {X.shape}")

# 5. TRAIN/TEST SPLIT (Stratified to preserve class balance)
print("\n[5] Splitting data (80% train / 20% test)...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"✓ Training set: {len(X_train)} samples")
print(f"✓ Test set: {len(X_test)} samples")

# 6. XGBOOST MODEL WITH CLASS IMBALANCE HANDLING
print("\n[6] Training XGBoost model...")

# Calculate scale_pos_weight for class imbalance
scale_weight = (len(y_train) - sum(y_train)) / (sum(y_train) + 1e-6)
print(f"   Scale weight for imbalance: {scale_weight:.2f}")

model = xgb.XGBClassifier(
    n_estimators=100,
    max_depth=3,
    learning_rate=0.05,
    subsample=0.8,
    scale_pos_weight=scale_weight,  # Weights the minority class
    objective='binary:logistic',
    random_state=42,
    verbosity=0
)

model.fit(X_train, y_train)
print("✓ Model training complete")

# 7. MODEL EVALUATION
print("\n[7] Model Performance on Test Set:")
print("-" * 70)

y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)[:, 1]

roc_auc = roc_auc_score(y_test, y_pred_proba)
print(f"\n🎯 ROC-AUC Score: {roc_auc:.4f}")

print("\nClasification Report:")
print(classification_report(y_test, y_pred, target_names=['Healed', 'Complication']))

# 8. SHAP EXPLAINABILITY
print("\n[8] Generating SHAP explanations...")
print("-" * 70)

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

# Global Feature Importance
print("\n📊 GLOBAL FEATURE IMPORTANCE (Summary Plot)")
print("   Top predictors for 14-day AKA stump outcomes:\n")

feature_importance = pd.DataFrame({
    'Feature': features,
    'SHAP_Mean': np.abs(shap_values).mean(axis=0)
}).sort_values('SHAP_Mean', ascending=False)

for idx, row in feature_importance.iterrows():
    print(f"   {row['Feature']:20s} | Importance: {row['SHAP_Mean']:.4f}")

# Visualization 1: Global SHAP Summary
print("\n   Generating Global SHAP Summary Plot...")
plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X_test, show=False)
plt.tight_layout()
plt.savefig('shap_summary_plot.png', dpi=300, bbox_inches='tight')
print("   ✓ Saved: shap_summary_plot.png")
plt.close()

# Visualization 2: Local Explanation (for the first patient in the test set)
print("\n   Generating Waterfall Plot for Patient #1...")
plt.figure(figsize=(10, 6))
shap.plots.waterfall(explainer(X_test)[0])
plt.tight_layout()
plt.savefig('shap_waterfall_patient1.png', dpi=300, bbox_inches='tight')
print("   ✓ Saved: shap_waterfall_patient1.png")
plt.close()

# 9. PREDICTION EXAMPLES
print("\n[9] Sample Predictions:")
print("-" * 70)

for i in range(min(3, len(X_test))):
    patient_features = X_test.iloc[i]
    pred_proba = y_pred_proba[i]
    actual = y_test.iloc[i]
    
    print(f"\nPatient #{i+1}:")
    print(f"  Age: {patient_features['Age']:.0f} | Albumin: {patient_features['Serum_Albumin']:.2f}")
    print(f"  NLR: {patient_features['NLR']:.2f} | Doppler: {patient_features['Doppler_Grade']:.1f}")
    print(f"  Predicted Complication Risk: {pred_proba*100:.1f}%")
    print(f"  Actual Outcome: {'Complication' if actual == 1 else 'Healed'}")

print("\n" + "="*70)
print("✓ Analysis complete! Check the saved PNG files for SHAP visualizations")
print("="*70)
