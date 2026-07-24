"""
app.py
------
Streamlit dashboard for the Student Placement Prediction project.

Tabs:
  1. Overview       - dataset snapshot + EDA charts
  2. Predict        - form -> probability gauge + downloadable result
  3. Model Insights - feature importance, confusion matrix, accuracy, report

Run with:
    streamlit run app.py
"""

import sys
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent / "src"))
sys.path.append(str(Path(__file__).resolve().parent / "utils"))

from preprocessing import transform, BRANCH_CATEGORIES  # noqa: E402
from viz import (  # noqa: E402
    confusion_matrix_figure,
    feature_importance_figure,
    probability_gauge,
    dataset_distribution_figure,
    cgpa_vs_placement_figure,
)

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
DATA_PATH = ROOT / "data" / "placement_data.csv"

st.set_page_config(
    page_title="Student Placement Prediction Dashboard",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Custom styling ----------
st.markdown(
    """
    <style>
    .main > div { padding-top: 1.2rem; }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.1rem 1.3rem; border-radius: 14px; color: white;
    }
    .metric-card h3 { margin: 0; font-size: 0.95rem; font-weight: 500; opacity: 0.9; }
    .metric-card p { margin: 0.15rem 0 0 0; font-size: 1.8rem; font-weight: 700; }
    .stTabs [data-baseweb="tab-list"] { gap: 6px; }
    .stTabs [data-baseweb="tab"] {
        background-color: #f0f2f6; border-radius: 8px 8px 0 0; padding: 8px 18px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODELS_DIR / "model.pkl")
    preprocessor = joblib.load(MODELS_DIR / "preprocessor.pkl")
    metrics = joblib.load(MODELS_DIR / "metrics.pkl")
    return model, preprocessor, metrics


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


missing = [p for p in [MODELS_DIR / "model.pkl", DATA_PATH] if not p.exists()]
if missing:
    st.error(
        "Required files are missing: "
        + ", ".join(str(m) for m in missing)
        + "\n\nRun these first:\n\n```\npython src/generate_data.py\npython src/train_model.py\n```"
    )
    st.stop()

model, preprocessor, metrics = load_artifacts()
df = load_data()

if "history" not in st.session_state:
    st.session_state.history = []

# ---------- Sidebar ----------
with st.sidebar:
    st.title("🎓 Placement Predictor")
    st.caption("Random Forest · scikit-learn · Streamlit")
    st.divider()
    st.markdown("**Dataset**")
    st.write(f"{len(df)} students · {df['Placed'].mean()*100:.1f}% placed")
    st.markdown("**Model test accuracy**")
    st.write(f"{metrics['accuracy']*100:.1f}%")
    st.divider()
    st.info(
        "⚠️ This dataset is **synthetically generated** for demonstration. "
        "Swap in real placement records (same columns) before drawing "
        "real conclusions from the accuracy numbers.",
        icon="⚠️",
    )

st.title("Student Placement Prediction Dashboard")
st.caption("Predict a student's placement likelihood and explore what drives the model's decisions.")

tab_overview, tab_predict, tab_model = st.tabs(
    ["📊 Overview", "🔮 Predict", "🧠 Model Insights"]
)

# ============================================================ OVERVIEW TAB
with tab_overview:
    c1, c2, c3, c4 = st.columns(4)
    for col, label, value in zip(
        [c1, c2, c3, c4],
        ["Total Students", "Placement Rate", "Avg CGPA", "Avg Internships"],
        [
            f"{len(df)}",
            f"{df['Placed'].mean()*100:.1f}%",
            f"{df['CGPA'].mean():.2f}",
            f"{df['Internships'].mean():.1f}",
        ],
    ):
        col.markdown(
            f'<div class="metric-card"><h3>{label}</h3><p>{value}</p></div>',
            unsafe_allow_html=True,
        )

    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(dataset_distribution_figure(df), use_container_width=True)
    with c2:
        st.plotly_chart(cgpa_vs_placement_figure(df), use_container_width=True)

    with st.expander("View raw dataset"):
        st.dataframe(df, use_container_width=True, height=350)

# ============================================================ PREDICT TAB
with tab_predict:
    st.subheader("Enter student details")

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            cgpa = st.slider("CGPA", 4.0, 10.0, 7.5, 0.1)
            internships = st.number_input("Internships", 0, 5, 1)
            projects = st.number_input("Projects", 0, 8, 2)
        with col2:
            backlogs = st.number_input("Backlogs", 0, 6, 0)
            communication = st.slider("Communication Skill (1-10)", 1.0, 10.0, 7.0, 0.5)
            aptitude = st.slider("Aptitude Score (0-100)", 0.0, 100.0, 65.0, 1.0)
        with col3:
            ssc = st.slider("SSC Percentage", 40.0, 100.0, 75.0, 0.5)
            hsc = st.slider("HSC Percentage", 40.0, 100.0, 72.0, 0.5)
            branch = st.selectbox("Branch", BRANCH_CATEGORIES)
            extra = st.checkbox("Active in Extra-Curriculars")

        submitted = st.form_submit_button("Predict Placement", use_container_width=True, type="primary")

    if submitted:
        input_df = pd.DataFrame(
            [
                {
                    "CGPA": cgpa,
                    "Internships": internships,
                    "Projects": projects,
                    "Backlogs": backlogs,
                    "Communication_Skill": communication,
                    "Aptitude_Score": aptitude,
                    "SSC_Percentage": ssc,
                    "HSC_Percentage": hsc,
                    "Extra_Curricular": int(extra),
                    "Branch": branch,
                }
            ]
        )
        X_input = transform(input_df, preprocessor)
        proba = model.predict_proba(X_input)[0, 1]
        prediction = "Placed" if proba >= 0.5 else "Not Placed"

        result_col1, result_col2 = st.columns([1, 1.2])
        with result_col1:
            st.plotly_chart(probability_gauge(proba), use_container_width=True)
        with result_col2:
            if prediction == "Placed":
                st.success(f"### ✅ Predicted: {prediction}")
            else:
                st.error(f"### ❌ Predicted: {prediction}")
            st.metric("Placement Probability", f"{proba*100:.1f}%")
            st.metric("Model Confidence", f"{max(proba, 1-proba)*100:.1f}%")

        result_row = input_df.copy()
        result_row["Predicted_Outcome"] = prediction
        result_row["Placement_Probability"] = round(float(proba), 4)
        result_row["Timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        st.session_state.history.append(result_row)

        st.download_button(
            "⬇️ Download this prediction (CSV)",
            data=result_row.to_csv(index=False).encode("utf-8"),
            file_name=f"placement_prediction_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            use_container_width=True,
        )

    if st.session_state.history:
        st.divider()
        st.subheader("Prediction history (this session)")
        history_df = pd.concat(st.session_state.history, ignore_index=True)
        st.dataframe(history_df, use_container_width=True)
        st.download_button(
            "⬇️ Download full session history (CSV)",
            data=history_df.to_csv(index=False).encode("utf-8"),
            file_name="placement_prediction_history.csv",
            mime="text/csv",
        )

# ============================================================ MODEL TAB
with tab_model:
    c1, c2, c3 = st.columns(3)
    c1.metric("Accuracy", f"{metrics['accuracy']*100:.2f}%")
    c2.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")
    c3.metric("Test Set Size", f"{metrics['n_test']} students")

    st.write("")
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(
            confusion_matrix_figure(metrics["confusion_matrix"]), use_container_width=True
        )
    with col2:
        st.plotly_chart(
            feature_importance_figure(metrics["feature_importances"]), use_container_width=True
        )

    with st.expander("Full classification report"):
        report_df = pd.DataFrame(metrics["classification_report"]).transpose()
        st.dataframe(report_df.round(3), use_container_width=True)

    st.caption(
        "Model: RandomForestClassifier (n_estimators=300, max_depth=8, "
        "class_weight='balanced'). Retrain via `python src/train_model.py` "
        "after changing the dataset or hyperparameters."
    )
