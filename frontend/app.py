"""
Streamlit frontend for Energy Consumption AutoML regression.
"""
import io
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st


st.set_page_config(
    page_title="Energy Consumption AutoML",
    page_icon="⚡",
    layout="wide",
)

st.title("⚡ End-to-End AutoML: Energy Consumption Prediction")
st.caption("H2O AutoML + MLflow + FastAPI + Streamlit  |  Regression")

ENDPOINT = os.getenv("BACKEND_URL", "http://localhost:8000/predict")
TARGET_COL = "energie_totale_consommee"

# -----------------------------------------------------------------------
# About
# -----------------------------------------------------------------------
with st.expander("About this project and dataset", expanded=True):
    st.markdown(
        """
**Goal.** Predict the total energy consumed (kWh) by a group of connected smart-thermostat clients 
for a given hour, using weather, indoor/outdoor temperatures, solar irradiance, calendar features 
and thermostat activity.

**Dataset.** Hourly records from three stations (A/B/C) covering Dec 2023 – Jun 2024.

| Feature group | Examples |
|---|---|
| Station & occupancy | `poste`, `clients_connectes`, `tstats_intelligents_connectes` |
| Temperatures | `temperature_consigne_moyenne`, `temperature_interieure_moyenne`, `temperature_exterieure_moyenne` |
| Weather | `irradiance_solaire_moyenne`, `humidite_relative_moyenne`, `precipitations_neige_moyenne`, `vitesse_vent_moyenne` |
| Calendar / cyclic | `heure_locale`, `mois`, `jour_semaine`, `heure_sin/cos`, `mois_sin/cos`, weekend & holiday flags |
| Event flags | `indicateur_evenement`, `pre_post_indicateur_evenement` |
| **Target** | **`energie_totale_consommee`** (continuous, kWh) |

**Model.** An H2O AutoML model was trained automatically (multiple algorithms + ensembles).  
The best model (lowest RMSE) is registered in MLflow under the alias `@champion` and served by FastAPI.

**Two ways to use this app:**
- Upload a CSV **without** the target column → pure predictions.
- Upload a CSV **with** the target column → predictions + regression metrics (MAE, RMSE, R²) and residual plots.
"""
    )

# -----------------------------------------------------------------------
# File upload
# -----------------------------------------------------------------------
st.header("1. Upload CSV")
uploaded = st.file_uploader("Choose a CSV file", type=["csv"])

if uploaded is not None:
    raw_bytes = uploaded.read()
    df_preview = pd.read_csv(io.BytesIO(raw_bytes))
    st.write(f"Preview ({len(df_preview)} rows × {len(df_preview.columns)} columns):")
    st.dataframe(df_preview.head(10), use_container_width=True)

    has_target = TARGET_COL in df_preview.columns

    if st.button("🚀 Start Prediction", type="primary"):
        with st.spinner("Sending file to FastAPI backend and running H2O model…"):
            try:
                files = {"file": (uploaded.name, raw_bytes, "text/csv")}
                resp = requests.post(ENDPOINT, files=files, timeout=120)
                resp.raise_for_status()
                preds = resp.json()
            except Exception as e:
                st.error(f"Prediction request failed: {e}")
                st.stop()

        # Normalise prediction format
        if isinstance(preds, dict):
            pred_list = list(preds.values())
            id_list = list(preds.keys())
        else:
            pred_list = preds
            id_list = list(range(len(pred_list)))

        st.success(f"Received {len(pred_list)} predictions.")

        # ----------------------------------------------------------------
        # Results summary
        # ----------------------------------------------------------------
        st.header("2. Prediction Results")
        res_df = pd.DataFrame({"id": id_list, "predicted_energy_kWh": pred_list})
        if has_target:
            res_df["actual_energy_kWh"] = df_preview[TARGET_COL].values[: len(pred_list)]
            res_df["residual"] = res_df["actual_energy_kWh"] - res_df["predicted_energy_kWh"]

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Mean prediction", f"{np.mean(pred_list):.1f} kWh")
        col2.metric("Median prediction", f"{np.median(pred_list):.1f} kWh")
        col3.metric("Min prediction", f"{np.min(pred_list):.1f} kWh")
        col4.metric("Max prediction", f"{np.max(pred_list):.1f} kWh")

        # Histogram of predictions
        fig_hist = px.histogram(
            res_df,
            x="predicted_energy_kWh",
            nbins=40,
            title="Distribution of predicted energy consumption",
            labels={"predicted_energy_kWh": "Predicted energy (kWh)"},
        )
        st.plotly_chart(fig_hist, use_container_width=True)

        st.dataframe(res_df.head(50), use_container_width=True)

        # ----------------------------------------------------------------
        # Evaluation when labels are present
        # ----------------------------------------------------------------
        if has_target:
            st.header("3. Model Evaluation (labeled file)")
            y_true = res_df["actual_energy_kWh"]
            y_pred = res_df["predicted_energy_kWh"]

            mae = np.mean(np.abs(y_true - y_pred))
            rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
            ss_res = np.sum((y_true - y_pred) ** 2)
            ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

            m1, m2, m3 = st.columns(3)
            m1.metric("MAE", f"{mae:.2f} kWh")
            m2.metric("RMSE", f"{rmse:.2f} kWh")
            m3.metric("R²", f"{r2:.3f}")

            # Scatter actual vs predicted
            fig_scatter = px.scatter(
                res_df,
                x="actual_energy_kWh",
                y="predicted_energy_kWh",
                title="Actual vs Predicted",
                labels={
                    "actual_energy_kWh": "Actual energy (kWh)",
                    "predicted_energy_kWh": "Predicted energy (kWh)",
                },
                opacity=0.6,
            )
            fig_scatter.add_trace(
                go.Scatter(
                    x=[y_true.min(), y_true.max()],
                    y=[y_true.min(), y_true.max()],
                    mode="lines",
                    name="Ideal",
                    line=dict(dash="dash", color="red"),
                )
            )
            st.plotly_chart(fig_scatter, use_container_width=True)

            # Residuals
            fig_res = px.scatter(
                res_df,
                x="predicted_energy_kWh",
                y="residual",
                title="Residuals vs Predicted",
                labels={"residual": "Residual (actual − predicted)", "predicted_energy_kWh": "Predicted"},
                opacity=0.5,
            )
            fig_res.add_hline(y=0, line_dash="dash", line_color="red")
            st.plotly_chart(fig_res, use_container_width=True)

        # Download
        csv_buf = res_df.to_csv(index=False).encode()
        st.download_button(
            "Download predictions as CSV",
            data=csv_buf,
            file_name="energy_predictions.csv",
            mime="text/csv",
        )
else:
    st.info("Upload a CSV file to begin. Sample files are located in `backend/data/`.")
