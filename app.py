import streamlit as st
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
# STREAMLIT APP: AKA STUMP HEALING PREDICTOR
# ============================================================================

st.set_page_config(
    page_title="AKA Stump Healing Predictor",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom styling
st.markdown("""
<style>
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
    .risk-high { color: #d32f2f; font-weight: bold; }
    .risk-medium { color: #f57c00; font-weight: bold; }
    .risk-low { color: #388e3c; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

st.title("🩺 AKA Stump Healing Predictor")
st.markdown("### Interpretable AI for 14-Day Outcome Prediction")
st.markdown("Using XGBoost + SHAP for transparent clinical decision support")

# ============================================================================
# SIDEBAR: NAVIGATION & MODEL TRAINING
# ============================================================================

with st.sidebar:
    st.header("⚙️ Navigation")
    page = st.radio(
        "Select Mode:",
        ["📊 Single Patient Prediction", "📈 Batch Analysis", "🔍 Model Training"]
    )

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

@st.cache_resource
def train_model(df):
    """Train XGBoost model on uploaded data"""
    
    # Feature engineering
    df['NLR'] = df['Neutrophils_pct'] / (df['Lymphocytes_pct'] + 1e-6)
    df['PNI'] = (10 * df['Serum_Albumin']) + (0.005 * df['WBC_Count'] * (df['Lymphocytes_pct']/100))
    
    # Target and features
    df['Target'] = (df['14_Day_Outcome'] >= 1).astype(int)
    
    features = [
        'Age', 'Hemoglobin', 'HbA1c', 'Serum_Sodium', 
        'Serum_Albumin', 'Serum_Creatinine', 'Doppler_Grade', 
        'Surgeon_Gut_Feeling', 'NLR', 'PNI'
    ]
    
    X = df[features].copy()
    y = df['Target'].copy()
    
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Train model with class imbalance handling
    scale_weight = (len(y_train) - sum(y_train)) / (sum(y_train) + 1e-6)
    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        scale_pos_weight=scale_weight,
        objective='binary:logistic',
        random_state=42,
        verbosity=0
    )
    
    model.fit(X_train, y_train)
    
    return model, X_test, y_test, features, df

def get_risk_label(risk_prob):
    """Get risk level label and color"""
    if risk_prob < 0.3:
        return f"✅ LOW RISK ({risk_prob*100:.1f}%)", "risk-low"
    elif risk_prob < 0.6:
        return f"⚠️  MEDIUM RISK ({risk_prob*100:.1f}%)", "risk-medium"
    else:
        return f"🚨 HIGH RISK ({risk_prob*100:.1f}%)", "risk-high"

# ============================================================================
# PAGE 1: SINGLE PATIENT PREDICTION
# ============================================================================

if page == "📊 Single Patient Prediction":
    st.header("Single Patient Risk Assessment")
    
    # Check if model is available in session
    if 'model' not in st.session_state:
        st.warning("⚠️ No trained model available. Please train on data first (see Model Training tab)")
        st.stop()
    
    model = st.session_state.model
    features = st.session_state.features
    
    # Input form
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Clinical Parameters")
        age = st.number_input("Age (years)", min_value=18, max_value=120, value=50)
        hemoglobin = st.number_input("Hemoglobin (g/dL)", min_value=5.0, max_value=20.0, value=12.0)
        hba1c = st.number_input("HbA1c (%)", min_value=4.0, max_value=15.0, value=7.5)
        serum_sodium = st.number_input("Serum Sodium (mEq/L)", min_value=120, max_value=155, value=140)
        serum_albumin = st.number_input("Serum Albumin (g/dL)", min_value=1.0, max_value=5.5, value=3.5)
    
    with col2:
        st.subheader("Lab & Assessment Parameters")
        serum_creatinine = st.number_input("Serum Creatinine (mg/dL)", min_value=0.5, max_value=10.0, value=1.0)
        doppler_grade = st.slider("Doppler Grade", min_value=1, max_value=4, value=2, 
                                   help="1=Excellent, 2=Good, 3=Fair, 4=Poor")
        surgeon_gut = st.slider("Surgeon Gut Feeling", min_value=1, max_value=5, value=3,
                                help="1=Very Confident Good, 5=Very Concerned Poor")
        neutrophils_pct = st.number_input("Neutrophils (%)", min_value=10, max_value=95, value=70)
        lymphocytes_pct = st.number_input("Lymphocytes (%)", min_value=5, max_value=80, value=20)
        wbc_count = st.number_input("WBC Count (×10³/µL)", min_value=2.0, max_value=30.0, value=7.5)
    
    # Make prediction
    if st.button("🔮 Predict Complication Risk", key="single_predict"):
        
        # Calculate engineered features
        nlr = neutrophils_pct / (lymphocytes_pct + 1e-6)
        pni = (10 * serum_albumin) + (0.005 * wbc_count * (lymphocytes_pct / 100))
        
        # Create input array
        patient_data = pd.DataFrame({
            'Age': [age],
            'Hemoglobin': [hemoglobin],
            'HbA1c': [hba1c],
            'Serum_Sodium': [serum_sodium],
            'Serum_Albumin': [serum_albumin],
            'Serum_Creatinine': [serum_creatinine],
            'Doppler_Grade': [doppler_grade],
            'Surgeon_Gut_Feeling': [surgeon_gut],
            'NLR': [nlr],
            'PNI': [pni]
        })
        
        # Get prediction
        risk_prob = model.predict_proba(patient_data)[0, 1]
        risk_label, risk_css = get_risk_label(risk_prob)
        
        # Display results
        st.markdown("---")
        st.subheader("📋 Prediction Results")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Complication Risk", f"{risk_prob*100:.1f}%", delta=None)
        
        with col2:
            st.markdown(f"<div style='font-size: 20px; padding: 20px;'>{risk_label}</div>", unsafe_allow_html=True)
        
        with col3:
            st.metric("Healing Probability", f"{(1-risk_prob)*100:.1f}%", delta=None)
        
        # SHAP explanation for this patient
        st.markdown("---")
        st.subheader("🔍 SHAP Feature Contribution Analysis")
        st.markdown("What pushed this patient toward or away from complications?")
        
        if 'X_test' in st.session_state:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(patient_data)[0]
            
            # Create feature contribution table
            contrib_data = pd.DataFrame({
                'Feature': features,
                'Value': patient_data[features].values[0],
                'SHAP Impact': shap_values,
                'Direction': ['↑ Risk' if x > 0 else '↓ Risk' for x in shap_values]
            }).sort_values('SHAP Impact', key=abs, ascending=False)
            
            st.dataframe(contrib_data, use_container_width=True, hide_index=True)
            
            # Waterfall plot
            st.markdown("**Visual Breakdown (Waterfall Plot):**")
            fig = plt.figure(figsize=(10, 6))
            explainer_obj = shap.Explainer(model)
            shap.plots.waterfall(explainer_obj(patient_data)[0], show=False)
            st.pyplot(fig, use_container_width=True)

# ============================================================================
# PAGE 2: BATCH ANALYSIS
# ============================================================================

elif page == "📈 Batch Analysis":
    st.header("Batch Patient Analysis")
    
    # Check if model is available
    if 'model' not in st.session_state:
        st.warning("⚠️ No trained model available. Please train on data first (see Model Training tab)")
        st.stop()
    
    model = st.session_state.model
    features = st.session_state.features
    
    # File upload
    uploaded_file = st.file_uploader("Upload CSV file with patient data", type="csv")
    
    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        
        st.subheader("📊 Uploaded Data Summary")
        st.write(f"Records loaded: {len(batch_df)}")
        st.dataframe(batch_df.head(), use_container_width=True)
        
        # Check for required columns
        required = set(features)
        uploaded = set(batch_df.columns)
        
        if not required.issubset(uploaded):
            st.error(f"Missing columns: {required - uploaded}")
            st.stop()
        
        # Make batch predictions
        if st.button("🚀 Analyze All Patients"):
            
            # Calculate features
            batch_df['NLR'] = batch_df['Neutrophils_pct'] / (batch_df['Lymphocytes_pct'] + 1e-6)
            batch_df['PNI'] = (10 * batch_df['Serum_Albumin']) + (0.005 * batch_df['WBC_Count'] * (batch_df['Lymphocytes_pct']/100))
            
            X_batch = batch_df[features].copy()
            predictions = model.predict_proba(X_batch)[:, 1]
            
            # Add predictions to dataframe
            batch_df['Complication_Risk'] = predictions
            batch_df['Risk_Category'] = batch_df['Complication_Risk'].apply(
                lambda x: 'LOW' if x < 0.3 else ('MEDIUM' if x < 0.6 else 'HIGH')
            )
            
            # Display results
            st.subheader("🎯 Risk Predictions")
            
            col1, col2, col3 = st.columns(3)
            with col1:
                low_risk = (batch_df['Risk_Category'] == 'LOW').sum()
                st.metric("Low Risk", low_risk, f"{low_risk/len(batch_df)*100:.0f}%")
            with col2:
                med_risk = (batch_df['Risk_Category'] == 'MEDIUM').sum()
                st.metric("Medium Risk", med_risk, f"{med_risk/len(batch_df)*100:.0f}%")
            with col3:
                high_risk = (batch_df['Risk_Category'] == 'HIGH').sum()
                st.metric("High Risk", high_risk, f"{high_risk/len(batch_df)*100:.0f}%")
            
            # Display prediction table
            st.markdown("---")
            st.subheader("Patient Risk Rankings")
            
            results_df = batch_df[['Age', 'Serum_Albumin', 'NLR', 'Doppler_Grade', 'Surgeon_Gut_Feeling', 
                                   'Complication_Risk', 'Risk_Category']].copy()
            results_df['Complication_Risk'] = results_df['Complication_Risk'].apply(lambda x: f"{x*100:.1f}%")
            results_df = results_df.sort_values('Risk_Category', key=lambda x: x.map({'HIGH': 0, 'MEDIUM': 1, 'LOW': 2}))
            
            st.dataframe(results_df, use_container_width=True, hide_index=True)
            
            # Download results
            csv = results_df.to_csv(index=False)
            st.download_button(
                label="⬇️ Download Results as CSV",
                data=csv,
                file_name="aka_predictions.csv",
                mime="text/csv"
            )
            
            # Visualization: Risk distribution
            st.markdown("---")
            st.subheader("📊 Risk Distribution")
            
            col1, col2 = st.columns(2)
            
            with col1:
                fig, ax = plt.subplots(figsize=(8, 6))
                ax.hist(batch_df['Complication_Risk']*100, bins=15, color='#1f77b4', edgecolor='black', alpha=0.7)
                ax.axvline(batch_df['Complication_Risk'].mean()*100, color='red', linestyle='--', label='Mean')
                ax.set_xlabel('Complication Risk (%)')
                ax.set_ylabel('Number of Patients')
                ax.set_title('Distribution of Predicted Risk')
                ax.legend()
                st.pyplot(fig, use_container_width=True)
            
            with col2:
                fig, ax = plt.subplots(figsize=(8, 6))
                risk_counts = batch_df['Risk_Category'].value_counts()
                colors = ['#388e3c', '#f57c00', '#d32f2f']
                ax.bar(risk_counts.index, risk_counts.values, color=[colors[['LOW', 'MEDIUM', 'HIGH'].index(cat)] for cat in risk_counts.index])
                ax.set_ylabel('Number of Patients')
                ax.set_title('Risk Category Distribution')
                st.pyplot(fig, use_container_width=True)

# ============================================================================
# PAGE 3: MODEL TRAINING
# ============================================================================

elif page == "🔍 Model Training":
    st.header("Train Model on Your Data")
    
    st.markdown("""
    Upload your Google Forms CSV file to train the XGBoost model. The model will:
    - Calculate engineered features (NLR, PNI)
    - Handle class imbalance automatically
    - Train on 80% of data, test on 20%
    - Provide SHAP-based feature importance
    """)
    
    uploaded_file = st.file_uploader("Upload your aka_data.csv from Google Forms", type="csv")
    
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        
        st.subheader("📋 Data Preview")
        st.write(f"Rows: {len(df)} | Columns: {len(df.columns)}")
        st.dataframe(df.head(), use_container_width=True)
        
        # Check required columns
        required_features = [
            'Age', 'Hemoglobin', 'HbA1c', 'Serum_Sodium', 
            'Serum_Albumin', 'Serum_Creatinine', 'Doppler_Grade', 
            'Surgeon_Gut_Feeling', 'Neutrophils_pct', 'Lymphocytes_pct', 
            'WBC_Count', '14_Day_Outcome'
        ]
        
        missing = [col for col in required_features if col not in df.columns]
        if missing:
            st.error(f"❌ Missing required columns: {missing}")
            st.stop()
        
        # Data cleaning
        st.subheader("🧹 Data Cleaning")
        df_clean = df[required_features].dropna()
        removed = len(df) - len(df_clean)
        st.info(f"Removed {removed} rows with missing values | Retained {len(df_clean)} complete records")
        
        if len(df_clean) < 15:
            st.error("⚠️ Need at least 15 patients for reliable training")
            st.stop()
        
        # Train button
        if st.button("🔥 Train Model", key="train_model"):
            st.spinner("Training model on your data...")
            
            try:
                model, X_test, y_test, features, df_processed = train_model(df_clean)
                
                # Store in session
                st.session_state.model = model
                st.session_state.X_test = X_test
                st.session_state.y_test = y_test
                st.session_state.features = features
                
                st.success("✅ Model trained successfully!")
                
                # Evaluation metrics
                st.subheader("📊 Model Performance")
                
                y_pred = model.predict(X_test)
                y_pred_proba = model.predict_proba(X_test)[:, 1]
                roc_auc = roc_auc_score(y_test, y_pred_proba)
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("ROC-AUC Score", f"{roc_auc:.4f}")
                with col2:
                    st.metric("Test Set Size", len(X_test))
                with col3:
                    st.metric("Training Set Size", len(X_test.index[0]) * 4)  # Rough estimate
                
                st.markdown("---")
                
                # Classification report
                st.subheader("Classification Report")
                from sklearn.metrics import confusion_matrix
                cm = confusion_matrix(y_test, y_pred)
                
                col1, col2 = st.columns(2)
                with col1:
                    st.write(classification_report(y_test, y_pred, target_names=['Healed', 'Complication']))
                with col2:
                    fig, ax = plt.subplots(figsize=(6, 5))
                    im = ax.imshow(cm, cmap='Blues')
                    ax.set_xlabel('Predicted')
                    ax.set_ylabel('Actual')
                    ax.set_xticks([0, 1])
                    ax.set_yticks([0, 1])
                    ax.set_xticklabels(['Healed', 'Complication'])
                    ax.set_yticklabels(['Healed', 'Complication'])
                    for i in range(2):
                        for j in range(2):
                            text = ax.text(j, i, cm[i, j], ha="center", va="center", color="white", fontsize=16)
                    st.pyplot(fig, use_container_width=True)
                
                # Feature importance (SHAP)
                st.markdown("---")
                st.subheader("🔍 Feature Importance (SHAP Analysis)")
                
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(X_test)
                
                feature_importance = pd.DataFrame({
                    'Feature': features,
                    'SHAP_Importance': np.abs(shap_values).mean(axis=0)
                }).sort_values('SHAP_Importance', ascending=False)
                
                st.dataframe(feature_importance, use_container_width=True, hide_index=True)
                
                # SHAP summary plot
                st.markdown("**SHAP Summary Plot:**")
                fig = plt.figure(figsize=(10, 6))
                shap.summary_plot(shap_values, X_test, show=False)
                st.pyplot(fig, use_container_width=True)
                
                st.success("✅ Model ready! Go to 'Single Patient Prediction' or 'Batch Analysis' to use it.")
                
            except Exception as e:
                st.error(f"❌ Error during training: {str(e)}")
