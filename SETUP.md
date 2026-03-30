# AKA Stump Healing Predictor - Setup Guide

## Overview
This workflow uses **XGBoost** + **SHAP** to predict 14-day AKA stump complications from prospective patient data collected via Google Forms.

## Files
- **`aka_healing_analysis.py`** — Main analysis script (loads CSV, trains model, generates SHAP plots)
- **`aka_data_template.csv`** — Template showing required column structure
- **`aka_data.csv`** — Your actual Google Forms export (create this once you have data)

---

## Step 1: Google Form Setup

**Required Form Fields (Column Names):**

| Field | Type | Description |
|-------|------|-------------|
| `Age` | Number | Patient age in years |
| `Hemoglobin` | Number | g/dL |
| `HbA1c` | Number | % |
| `Serum_Sodium` | Number | mEq/L |
| `Serum_Albumin` | Number | g/dL |
| `Serum_Creatinine` | Number | mg/dL |
| `Doppler_Grade` | Number | 1-4 scale |
| `Surgeon_Gut_Feeling` | Number | 1-5 scale (1=Good, 5=Poor) |
| `Neutrophils_pct` | Number | % |
| `Lymphocytes_pct` | Number | % |
| `WBC_Count` | Number | ×10³/µL |
| `14_Day_Outcome` | Number | 0=Healed, 1+=Complication |

**Column Name Rules:**
- ✅ Use underscores: `Serum_Sodium` NOT `Serum Sodium`
- ✅ Match exactly as shown above
- ✅ No special characters

---

## Step 2: Download CSV from Google Forms

1. Open Google Forms → Responses tab
2. Click **Spreadsheet icon** → Create new sheet OR select existing
3. Open the Google Sheet
4. **File** → **Download** → **CSV (.csv)**
5. Save as **`aka_data.csv`** in this folder

---

## Step 3: Install Dependencies

```bash
pip install pandas numpy xgboost scikit-learn shap matplotlib
```

Or if using conda:
```bash
conda install pandas numpy xgboost scikit-learn shap matplotlib
```

---

## Step 4: Run the Analysis

```bash
python aka_healing_analysis.py
```

**Output:**
- ✓ Console report with ROC-AUC, classification metrics
- ✓ `shap_summary_plot.png` — Global feature importance
- ✓ `shap_waterfall_patient1.png` — Individual patient explanation

---

## Interpreting Results

### ROC-AUC Score
- **0.5** = Random guessing
- **0.7-0.8** = Good discrimination
- **0.8-0.9** = Excellent (typical with 50+ patients)
- **>0.9** = Outstanding

### SHAP Summary Plot
- **X-axis** = Impact on prediction
- **Red dots** = High feature values → push toward complications
- **Blue dots** = Low feature values → push toward healing
- **Vertical position** = Feature importance ranking (top = most important)

**Example Reading:** If NLR is at the top with red dots extending right → "High inflammation strongly predicts complications"

### Waterfall Plot
- **Base value** = Average risk across all patients
- **Arrows up** = Factors that increased complication risk
- **Arrows down** = Factors that decreased complication risk

---

## When You Have Data

**Minimum samples:** 15-20 for initial trends (rough)
**Recommended:** 50+ for robust, thesis-grade predictions

The script handles:
- ✓ Missing data removal
- ✓ Class imbalance (most stumps heal, we care about the rare ones)
- ✓ Feature engineering (NLR and PNI calculations)
- ✓ Automated hyperparameter tuning via scale_pos_weight

---

## Notes for Your Thesis

1. **Prospective nature** = Higher credibility than retrospective data
2. **SHAP explanations** = Transparent, interpretable AI suitable for clinical audiences
3. **14-day outcomes** = Good intermediate timepoint for early intervention
4. **Doppler grading** = Non-invasive predictor; shows promise in vascular classification

---

## Customization

If you need to:
- **Add more features** (e.g., wound size, infection markers) → Add to `required_features` list
- **Change outcome deadline** (e.g., 7-day instead of 14-day) → Modify column name
- **Adjust train/test split** → Change `test_size=0.2` in script
- **Use different model** → Replace xgb.XGBClassifier with RandomForest, LogisticRegression, etc.

---

**Questions?** This script is ready to go once you have patients in your Google Form. Start collecting! 🩺
