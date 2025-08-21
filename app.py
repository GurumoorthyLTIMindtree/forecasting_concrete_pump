import streamlit as st
import pandas as pd
import os
from pathlib import Path
from src.pipeline import run_pipeline_for_ui  # <-- Enable real pipeline import

st.set_page_config(page_title="Concrete Pumps Predictive Maintenance", layout="wide")
st.title("🚧 Concrete Pumps Predictive Maintenance Dashboard")
st.markdown("""
Upload your telemetry data, run the predictive pipeline, and view actionable insights, model interpretability, and forecasts.
""")

# --- Sidebar ---
st.sidebar.header("Pipeline Controls")
uploaded_file = st.sidebar.file_uploader("Upload telemetry CSV", type=["csv"])
model_options = ["Default Model"]  # Extend if you add more models
model_choice = st.sidebar.selectbox("Model Selection", model_options)
run_btn = st.sidebar.button("Run Pipeline")

# --- Main Logic ---
if uploaded_file and run_btn:
    # Save uploaded file to a temp location
    data_path = Path("data/raw/uploaded.csv")
    with open(data_path, "wb") as f:
        f.write(uploaded_file.read())
    st.success("File uploaded and pipeline started!")
    # Use the real pipeline function
    results = run_pipeline_for_ui(str(data_path), model_choice)

    # --- Show summary stats ---
    st.subheader("Summary Statistics")
    st.write(results["summary_stats"])

    # --- Model evaluation ---
    st.subheader("Model Evaluation Metrics")
    st.write(results["metrics"])

    # --- Plots ---
    st.subheader("Model Interpretability & Forecasts")
    st.markdown("**SHAP Summary Plot**")
    if os.path.exists(results["shap_plot"]):
        st.image(results["shap_plot"])
    else:
        st.warning("SHAP summary plot not available.")
    st.markdown("**Feature Importance**")
    if os.path.exists(results["feature_importance_plot"]):
        st.image(results["feature_importance_plot"])
    else:
        st.warning("Feature importance plot not available.")
    st.markdown("**Forecast Plot**")
    if os.path.exists(results["forecast_plot"]):
        st.image(results["forecast_plot"])
    else:
        st.warning("Forecast plot not available.")
    st.markdown("**Time Series Plot**")
    if os.path.exists(results["timeseries_plot"]):
        st.image(results["timeseries_plot"])
    else:
        st.warning("Time series plot not available.")

    # --- Cycle Analytics ---
    st.subheader("Cycle Analytics")
    st.markdown("**Cycle Gantt Chart**")
    if os.path.exists(results["cycle_gantt_plot"]):
        st.image(results["cycle_gantt_plot"])
    else:
        st.warning("Cycle Gantt chart not available.")
    st.markdown("**Concrete Delivered per Cycle**")
    if os.path.exists(results["concrete_per_cycle_plot"]):
        st.image(results["concrete_per_cycle_plot"])
    else:
        st.warning("Concrete per cycle plot not available.")
    st.markdown("**Cycle Duration vs. Concrete Delivered**")
    if os.path.exists(results["cycle_duration_vs_output_plot"]):
        st.image(results["cycle_duration_vs_output_plot"])
    else:
        st.warning("Cycle duration vs. output plot not available.")
    st.markdown("**Daily Concrete Delivery**")
    if os.path.exists(results["daily_concrete_plot"]):
        st.image(results["daily_concrete_plot"])
    else:
        st.warning("Daily concrete plot not available.")
    st.markdown("**Cycle KPI Table**")
    if "cycle_summary" in results and not results["cycle_summary"].empty:
        st.dataframe(results["cycle_summary"])
    else:
        st.warning("Cycle summary table not available.")

    # --- Downloadable reports ---
    st.subheader("Reports & Alerts")
    if os.path.exists(results["html_report"]):
        with open(results["html_report"], "rb") as f:
            st.download_button("Download HTML Report", f, file_name="report.html")
    else:
        st.warning("HTML report not available.")
    if os.path.exists(results["alerts_csv"]):
        with open(results["alerts_csv"], "rb") as f:
            st.download_button("Download Alerts CSV", f, file_name="alerts.csv")
    else:
        st.warning("Alerts CSV not available.")

    # --- Alerts Table ---
    if "alerts_table" in results and not results["alerts_table"].empty:
        st.subheader("Assets with Low RUL (Alerts)")
        st.dataframe(results["alerts_table"])

    # --- Probability & RUL Timelines ---
    st.subheader("Failure Probability & RUL Timelines")
    # Try to plot for each asset in alerts (or all assets if you want)
    if "alerts_table" in results and not results["alerts_table"].empty:
        prob_rul_df = results["alerts_table"]
        asset_ids = prob_rul_df["AssetId"].unique()
        for asset_id in asset_ids:
            asset_df = prob_rul_df[prob_rul_df["AssetId"] == asset_id]
            st.markdown(f"**Asset {asset_id}**")
            if not asset_df.empty:
                import matplotlib.pyplot as plt
                fig, ax1 = plt.subplots(figsize=(8, 3))
                ax1.plot(asset_df["InstanceOccuringDateTime"], asset_df["predicted_failure_prob"], color='red', label='Failure Probability')
                ax1.set_ylabel('Failure Probability', color='red')
                ax1.set_xlabel('Time')
                ax1.tick_params(axis='y', labelcolor='red')
                ax2 = ax1.twinx()
                ax2.plot(asset_df["InstanceOccuringDateTime"], asset_df["RUL"], color='blue', label='RUL')
                ax2.set_ylabel('RUL (hours)', color='blue')
                ax2.tick_params(axis='y', labelcolor='blue')
                fig.tight_layout()
                st.pyplot(fig)
            else:
                st.info(f"No probability/RUL data for asset {asset_id}.")
else:
    st.info("Upload a CSV file and click 'Run Pipeline' to begin.")

# --- Helper: You need to implement this in src/pipeline.py ---
# def run_pipeline_for_ui(input_csv_path, model_choice):
#     ...
#     return {
#         "summary_stats": ...,  # dict or DataFrame
#         "metrics": ...,        # dict or DataFrame
#         "shap_plot": "reports/figures/shap_summary.png",
#         "feature_importance_plot": "reports/figures/feature_importance.png",
#         "forecast_plot": "reports/figures/forecast_AssetId.png",
#         "timeseries_plot": "reports/figures/timeseries.png",
#         "html_report": "reports/report.html",
#         "alerts_csv": "reports/alerts.csv",
#         "alerts_table": pd.DataFrame(...)
#     }