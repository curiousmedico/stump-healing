# AKA Stump Healing Predictor - WebApp

A Streamlit-based web application for predicting 14-day AKA stump healing outcomes using XGBoost + SHAP explainability.

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

Or with conda:
```bash
conda install --file requirements.txt
```

### 2. Run the App

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`

---

## 📱 Features

### 🔍 **Model Training**
- Upload your `aka_data.csv` from Google Forms
- Automatically handles feature engineering (NLR, PNI calculations)
- Class imbalance correction for rare complications
- View ROC-AUC, classification metrics, and confusion matrix
- SHAP feature importance rankings

### 📊 **Single Patient Prediction**
- Input individual patient data
- Get real-time complication risk (%)
- See SHAP waterfall plot showing what factors pushed toward/away from complications
- Risk categorization: Low (<30%), Medium (30-60%), High (>60%)

### 📈 **Batch Analysis**
- Upload CSV with multiple patients
- Get predictions for all patients at once
- Risk stratification (High/Medium/Low)
- Visual distribution charts
- Download results as CSV

---

## 📋 Required CSV Columns

When training the model, your CSV must include these columns:

| Column | Type | Description |
|--------|------|-------------|
| `Age` | Number | Years |
| `Hemoglobin` | Number | g/dL |
| `HbA1c` | Number | % |
| `Serum_Sodium` | Number | mEq/L |
| `Serum_Albumin` | Number | g/dL |
| `Serum_Creatinine` | Number | mg/dL |
| `Doppler_Grade` | Number | 1-4 scale |
| `Surgeon_Gut_Feeling` | Number | 1-5 scale |
| `Neutrophils_pct` | Number | % |
| `Lymphocytes_pct` | Number | % |
| `WBC_Count` | Number | ×10³/µL |
| `14_Day_Outcome` | Number | 0=Healed, 1+=Complication |

---

## 🔄 Workflow

1. **Train Model** (First time only)
   - Go to "Model Training" tab
   - Upload `aka_data.csv`
   - Click "Train Model"
   - Review performance metrics and feature importance

2. **Predict Individual Patients**
   - Go to "Single Patient Prediction"
   - Enter patient data
   - Click "Predict Complication Risk"
   - View SHAP explanation

3. **Batch Analysis**
   - Go to "Batch Analysis"
   - Upload CSV with multiple patients
   - Click "Analyze All Patients"
   - View risk stratification and download results

---

## 🎯 Interpreting Results

### Risk Categories
- **🟢 Low Risk (<30%)** — Expected good healing, routine follow-up
- **🟡 Medium Risk (30-60%)** — Monitor closely, consider preventive measures
- **🔴 High Risk (>60%)** — High complication potential, aggressive intervention

### SHAP Waterfall Plot
- **Starting point** = Average risk across all patients
- **Green bars** = Factors pushing toward healing
- **Red bars** = Factors predicting complications
- Shows exactly how each patient's characteristics influenced the prediction

### Feature Importance
- Top features = Most predictive of 14-day outcomes
- Red dots in SHAP plot = High values push toward complications
- Blue dots = Low values push toward complications

---

## 📊 Data Requirements

- **Minimum:** 15-20 patients (see initial trends, rough predictions)
- **Recommended:** 50+ patients (robust, thesis-grade predictions)
- **Optimal:** 100+ patients (excellent calibration and generalization)

---

## 🛠️ Technical Details

- **Model:** XGBoost Classifier
- **Explainability:** SHAP (TreeExplainer)
- **Class Imbalance Handling:** scale_pos_weight
- **Train/Test Split:** 80/20 with stratification
- **Feature Engineering:** NLR (Neutrophil-to-Lymphocyte Ratio), PNI (Prognostic Nutritional Index)

---

## ❓ Troubleshooting

**"No trained model available"**
- Go to Model Training tab and upload a CSV file

**"Missing columns" error**
- Check your CSV column names match exactly (use underscores, no spaces)
- Example: `Serum_Sodium` NOT `Serum Sodium`

**App is slow**
- Training is I/O bound; allow a few seconds for 100+ patient datasets
- SHAP calculations for batch analysis take time with large datasets

---

## 📚 Files

- `app.py` — Main Streamlit application
- `aka_healing_analysis.py` — Batch analysis script (alternative to webapp)
- `requirements.txt` — Python dependencies
- `aka_data.csv` — Your Google Forms data (place in same folder)

---

## 💡 Clinical Notes

This tool is **NOT** a replacement for clinical judgment. It's a decision support system to:
- Highlight high-risk patients who need closer monitoring
- Surface important prognostic factors
- Provide transparent, explainable predictions

Always combine with clinical experience and physical assessment.

---

**Ready to start collecting data and predicting outcomes!** 🩺
