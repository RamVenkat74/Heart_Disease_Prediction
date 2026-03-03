import streamlit as st
import numpy as np
import joblib
import pandas as pd
import plotly.express as px

# Set page config for a wider layout
st.set_page_config(page_title="Heart Disease Diagnostics", layout="wide")

# -------------------------
# Load Models & Artifacts (with Caching)
# -------------------------


@st.cache_resource
def load_assets():
    models = {
        "lr": joblib.load("models/logistic_model.pkl"),
        "rf": joblib.load("models/rf_model.pkl"),
        "kmeans": joblib.load("models/kmeans_model.pkl"),
        "pca": joblib.load("models/pca_model.pkl"),
        "scaler": joblib.load("models/scaler.pkl"),
        "metrics": joblib.load("models/metrics.pkl")
    }
    try:
        models["X_pca"] = joblib.load("models/X_pca.pkl")
        models["cluster_labels"] = joblib.load("models/kmeans_labels.pkl")
    except:
        models["X_pca"], models["cluster_labels"] = None, None
    return models


assets = load_assets()

st.title("🏥 Heart Disease Prediction System")
st.markdown("---")

# -------------------------
# Sidebar: User Inputs
# -------------------------
st.sidebar.header("Patient Clinical Features")

# Helper for categorical mapping
sex_map = {"Male": 1, "Female": 0}
fbs_map = {"> 120 mg/dl": 1, "< 120 mg/dl": 0}
exang_map = {"Yes": 1, "No": 0}

with st.sidebar:
    age = st.number_input("Age", 20, 100, 50)
    sex = st.selectbox("Sex", options=list(sex_map.keys()))
    cp = st.slider("Chest Pain Type (0-3)", 0, 3, 1)
    trestbps = st.number_input("Resting Blood Pressure", 80, 200, 120)
    chol = st.number_input("Serum Cholestoral (mg/dl)", 100, 600, 200)
    fbs = st.selectbox("Fasting Blood Sugar", options=list(fbs_map.keys()))
    restecg = st.slider("Resting ECG Results", 0, 2, 1)
    thalach = st.number_input("Max Heart Rate Achieved", 60, 220, 150)
    exang = st.selectbox("Exercise Induced Angina",
                         options=list(exang_map.keys()))
    oldpeak = st.number_input("ST Depression (Oldpeak)", 0.0, 6.0, 1.0)
    slope = st.slider("Slope of Peak Exercise ST", 0, 2, 1)
    ca = st.slider("Number of Major Vessels (0-4)", 0, 4, 0)
    thal = st.slider("Thal (0-3)", 0, 3, 2)

# Prepare data for prediction
input_data = np.array([[
    age, sex_map[sex], cp, trestbps, chol, fbs_map[fbs],
    restecg, thalach, exang_map[exang], oldpeak, slope, ca, thal
]])

input_scaled = assets["scaler"].transform(input_data)

# -------------------------
# Main Panel: Prediction & Visualization
# -------------------------
col1, col2 = st.columns([1, 1.5])

with col1:
    if st.button("Generate Diagnostic Report", use_container_width=True):
        st.subheader("Results")

        lr_prob = assets["lr"].predict_proba(input_scaled)[0][1]
        rf_pred = assets["rf"].predict(input_scaled)[0]
        cluster = assets["kmeans"].predict(input_scaled)[0]

        # Using visual indicators
        lr_status = "⚠️ Disease Detected" if lr_prob > 0.5 else "✅ Healthy"
        rf_status = "⚠️ Disease Detected" if rf_pred == 1 else "✅ Healthy"

        st.metric("Logistic Regression Probability", f"{lr_prob:.2%}")
        st.write(f"**Model A (LR):** {lr_status}")
        st.write(f"**Model B (RF):** {rf_status}")
        st.info(f"Patient assigned to Cluster: {cluster}")

with col2:
    if assets["X_pca"] is not None:
        st.subheader("Patient Similarity (PCA)")
        new_point_pca = assets["pca"].transform(input_scaled)

        # Create DataFrame for Plotly
        df_pca = pd.DataFrame(assets["X_pca"], columns=['PC1', 'PC2'])
        df_pca['Cluster'] = assets["cluster_labels"].astype(str)

        fig = px.scatter(df_pca, x='PC1', y='PC2', color='Cluster', opacity=0.5,
                         title="New Patient relative to Historical Data")

        # Add the new patient point
        fig.add_scatter(x=[new_point_pca[0, 0]], y=[new_point_pca[0, 1]],
                        name="Current Patient", marker=dict(color='red', size=15, symbol='x'))

        st.plotly_chart(fig, use_container_width=True)

# -------------------------
# Model Performance Footer
# -------------------------
st.markdown("---")
with st.expander("View Model Performance & Metrics"):
    m = assets["metrics"]
    c1, c2, c3 = st.columns(3)

    with c1:
        st.write("**Logistic Regression**")
        st.dataframe(pd.DataFrame({
            "Metric": ["Accuracy", "F1 Score"],
            "Value": [m["lr_accuracy"], m["lr_f1"]]
        }))

    with c2:
        st.write("**Random Forest**")
        st.dataframe(pd.DataFrame({
            "Metric": ["Accuracy", "F1 Score"],
            "Value": [m["rf_accuracy"], m["rf_f1"]]
        }))

    with c3:
        st.write("**Clustering/PCA**")
        st.write(f"Silhouette: {m['kmeans_silhouette']:.2f}")
        st.write(f"Explained Variance: {sum(m['pca_variance']):.2%}")
