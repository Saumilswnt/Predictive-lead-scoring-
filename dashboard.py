import os
import sys
import io
import time
import joblib
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score

from typing import Optional

# Add the parent directory to sys.path to import src
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.ml_pipeline import load_data, score_leads


# ---------- Simple RBAC ----------
ROLES = {
    "Admin": {"can_export": True, "can_train": True},
    "Sales Manager": {"can_export": True, "can_train": False},
    "Sales Representative": {"can_export": False, "can_train": False},
}


def get_role() -> str:
    # Session-based role selection for demo purposes
    role = st.session_state.get("role")
    if not role:
        st.sidebar.info("Select your role to begin")
    return st.sidebar.selectbox("Role", list(ROLES.keys()), key="role")


def load_model(models_dir: str) -> Optional[object]:
    if not os.path.isdir(models_dir):
        return None
    candidates = [f for f in os.listdir(models_dir) if f.endswith(".joblib")]
    if not candidates:
        return None
    # Use the most recent model
    candidates.sort(key=lambda f: os.path.getmtime(os.path.join(models_dir, f)), reverse=True)
    path = os.path.join(models_dir, candidates[0])
    return joblib.load(path)


def export_downloads(df: pd.DataFrame, role_caps: dict):
    st.subheader("Export")
    if not role_caps.get("can_export"):
        st.warning("You do not have permission to export. Contact your Admin.")
        return

    col1, col2 = st.columns(2)
    with col1:
        csv = df.to_csv(index=False)
        st.download_button("Download CSV", data=csv, file_name="leads_scored.csv", mime="text/csv")
    with col2:
        # Excel export using pandas ExcelWriter to memory buffer
        buffer = io.BytesIO()
        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="Leads")
        st.download_button(
            "Download Excel",
            data=buffer.getvalue(),
            file_name="leads_scored.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )


def main():
    st.set_page_config(page_title="Predictive Lead Scoring", layout="wide")
    st.title("Predictive Lead Scoring System")
    st.caption("C129 Harsh Tanna , C139 Rajvi Mahidhar , C154 Dhriti Jangla , C155 Saumil Sawant")

    role = get_role()
    role_caps = ROLES[role]

    with st.sidebar:
        st.header("Data")
        # Default to user's provided CSV path
        default_data = "data/leads_synthetic.csv"
        data_file = st.text_input("Dataset CSV path", value=os.path.abspath(default_data))
        st.header("Upload & Score")
        uploaded_file = st.file_uploader("Upload CSV to score leads", type=["csv"])
        st.header("Models")
        models_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models"))
        st.code(models_dir, language="bash")

    # Load data
    if not os.path.exists(data_file):
        st.warning("Dataset not found. Generate it from CLI: `python -m src.data_gen --n 3000`.")
        st.stop()

    df = load_data(data_file)

    # Load or upload model
    model = load_model(models_dir)
    if model is None:
        st.info("No trained model found. Score based on raw conversion_probability if present, else please train.")

    # Optional: allow Admin to train from UI
    if role_caps.get("can_train"):
        if st.button("Train/Refresh Model"):
            with st.spinner("Training model..."):
                from src.ml_pipeline import train_cli

                model_path, auc, model_name = train_cli(data_file, models_dir)
                # Remove success message to avoid green prompt after training
                # st.success(f"Saved best model ({model_name}) to {os.path.basename(model_path)} | AUC={auc:.3f}")
                time.sleep(0.5)
                model = load_model(models_dir)
                # Reload data after training to get updated true labels if any
                df = load_data(data_file)

    # Score leads
    if model is not None:
        # Load threshold from model artifacts if available, else default
        try:
            artifacts = joblib.load(model_path)  # Assuming model_path is the path to the joblib file
            threshold = getattr(artifacts, 'threshold', 0.5)
        except:
            threshold = 0.5
        scored = score_leads(model, df.copy(), threshold=threshold)
    else:
        # Fallback: use existing probability or uniform baseline
        fallback_prob = df["conversion_probability"] if "conversion_probability" in df.columns else pd.Series(0.5, index=df.index)
        scored = df.copy()
        scored["predicted_probability"] = fallback_prob
        scored["predicted_conversion"] = (fallback_prob >= 0.5).astype(int)
        scored["lead_score"] = (fallback_prob * 100).round(1)
        scored["priority"] = np.where(scored["predicted_conversion"] == 1, "Hot",
                                      pd.qcut(scored["lead_score"], q=3, labels=["Low", "Medium", "High"]).astype(str))

    # Sidebar filters
    st.sidebar.header("Filters")
    industries = sorted([x for x in scored["industry"].dropna().unique()])
    industry_filter = st.sidebar.multiselect("Industry", options=industries, default=[])
    regions = sorted([x for x in scored["region"].dropna().unique()])
    region_filter = st.sidebar.multiselect("Region", options=regions, default=[])
    min_score, max_score = st.sidebar.slider("Lead score range", 0.0, 100.0, (0.0, 100.0), 1.0)
    priority_filter = st.sidebar.multiselect("Priority", options=["Low", "Medium", "High", "Hot"], default=[])

    filtered = scored.copy()
    if industry_filter:
        filtered = filtered[filtered["industry"].isin(industry_filter)]
    if region_filter:
        filtered = filtered[filtered["region"].isin(region_filter)]
    filtered = filtered[(filtered["lead_score"] >= min_score) & (filtered["lead_score"] <= max_score)]
    if priority_filter:
        filtered = filtered[filtered["priority"].isin(priority_filter)]

    st.subheader("Leads")
    st.dataframe(
        filtered.sort_values(["priority", "lead_score"], ascending=[True, False]),
        width='stretch',
    )

    # Summary KPIs
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Total Leads", len(filtered))
    with c2:
        st.metric("Avg Score", round(filtered["lead_score"].mean(), 1))
    with c3:
        st.metric("Hot Leads", int((filtered["priority"] == "Hot").sum()))
    with c4:
        st.metric("High+ Leads", int((filtered["priority"].isin(["High", "Hot"]).sum())))

    # Export
    export_downloads(filtered, role_caps)

    # Model Performance
    st.subheader("Model Performance")
    if model is not None and "converted" in filtered.columns:
        y_true = filtered["converted"]
        y_proba = filtered["predicted_probability"]
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        auc_score = roc_auc_score(y_true, y_proba)
        fig, ax = plt.subplots()
        ax.plot(fpr, tpr, label=f'ROC curve (AUC = {auc_score:.3f})')
        ax.plot([0, 1], [0, 1], 'k--')
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('ROC Curve')
        ax.legend()
        st.pyplot(fig, clear_figure=True)
        st.metric("AUC Score", f"{auc_score * 100:.2f} %")
    else:
        st.info("Model performance metrics require true labels in the data.")

    # Handle uploaded file for real-time scoring
    if uploaded_file is not None:
        try:
            uploaded_df = pd.read_csv(uploaded_file)
            
            # Check for required columns (excluding target column 'converted')
            required_columns = {'lead_id', 'age', 'industry', 'company_size', 'region', 'annual_revenue', 
                             'num_employees', 'campaign_source', 'email_opens', 'email_clicks', 
                             'site_visits', 'time_on_site_sec', 'form_submissions', 'webinar_attended', 
                             'demo_requested', 'lead_stage', 'days_since_first_touch', 
                             'days_since_last_activity', 'sales_calls', 'sales_emails'}
            missing_columns = required_columns - set(uploaded_df.columns)
            
            if missing_columns:
                st.error(f"Uploaded file is missing required columns: {missing_columns}")
                st.info(f"Please upload a CSV file with all required columns: {sorted(required_columns)}")
                st.stop()
            
            if model is not None:
                uploaded_scored = score_leads(model, uploaded_df.copy())
            else:
                # Fallback: use existing probability or uniform baseline
                fallback_prob = uploaded_df["conversion_probability"] if "conversion_probability" in uploaded_df.columns else pd.Series(0.5, index=uploaded_df.index)
                uploaded_scored = uploaded_df.copy()
                uploaded_scored["predicted_probability"] = fallback_prob
                uploaded_scored["predicted_conversion"] = (fallback_prob >= 0.5).astype(int)
                uploaded_scored["lead_score"] = (fallback_prob * 100).round(1)
                uploaded_scored["priority"] = np.where(uploaded_scored["predicted_conversion"] == 1, "Hot",
                                      pd.qcut(uploaded_scored["lead_score"], q=3, labels=["Low", "Medium", "High"]).astype(str))

            st.subheader("Uploaded Leads Scored")
            st.dataframe(
                uploaded_scored.sort_values(["priority", "lead_score"], ascending=[True, False]),
                width='stretch',
            )

            # Summary KPIs
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.metric("Total Leads", len(uploaded_scored))
            with c2:
                st.metric("Avg Score", round(uploaded_scored["lead_score"].mean(), 1))
            with c3:
                st.metric("Hot Leads", int((uploaded_scored["priority"] == "Hot").sum()))
            with c4:
                st.metric("High+ Leads", int((uploaded_scored["priority"].isin(["High", "Hot"]).sum())))

            # Export
            export_downloads(uploaded_scored, role_caps)

        except Exception as e:
            st.error(f"Error processing uploaded file: {e}")


if __name__ == "__main__":
    main()

