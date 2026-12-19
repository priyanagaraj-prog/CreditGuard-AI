import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st  # noqa: E402

from dashboard.components import data, theme  # noqa: E402
from src import config  # noqa: E402
from src.imbalance import STRATEGIES  # noqa: E402

theme.apply_theme()
theme.page_header("Project Information", "Objective, method, limitations and roadmap")

st.subheader("Objective")
st.write("Detect potentially fraudulent credit card transactions with classical machine learning on a highly "
         "imbalanced dataset, compare algorithms with metrics that suit rare events, and expose the best model "
         "through an API and this dashboard. It is an educational and analytical prototype, not a payment authorisation system.")

c1, c2 = st.columns(2)
with c1:
    st.subheader("Technology stack")
    st.markdown("- **Data/ML:** Python, pandas, NumPy, scikit-learn, imbalanced-learn, XGBoost, LightGBM, SHAP\n"
                "- **Backend:** FastAPI, Pydantic, SQLite (history)\n- **Frontend:** Streamlit, Plotly, custom CSS\n"
                "- **Quality:** pytest, joblib model persistence")
with c2:
    st.subheader("Dataset")
    eda = data.eda_summary()
    st.markdown(f"Kaggle *Credit Card Fraud Detection* ([source]({config.KAGGLE_URL})): European card transactions over two days. "
                "`Time`, `Amount`, `V1`-`V28` (anonymised PCA components) and `Class`.")
    if eda:
        st.caption(f"Loaded file: {eda['n_rows']:,} rows, {eda['fraud_percentage']:.3f}% fraud.")

st.subheader("ML workflow")
st.markdown("1. Validate data, remove exact duplicates\n"
            "2. Split 60/20/20 (stratified); chronological split kept as a robustness check\n"
            "3. Preprocess inside the pipeline (log-scaled Amount, cyclic hour from Time, PCA features untouched)\n"
            "4. Compare 5 models x 5 imbalance strategies on validation AUPRC; random-search the best strategy per model\n"
            "5. Tune the decision threshold on validation; evaluate once on the untouched test set\n"
            "6. Save the pipeline, metrics and explainability artifacts; serve via FastAPI / Streamlit")

st.subheader("Imbalance strategies")
for key, v in STRATEGIES.items():
    st.markdown(f"**{v['label']}** - {v['advantages']} *Limitation:* {v['limitations']}")

c1, c2 = st.columns(2)
with c1:
    st.subheader("Limitations")
    st.markdown("- Only ~492 fraud cases: metrics are noisy; small gaps between models are not conclusive\n"
                "- Two days of data from one region; real fraud patterns drift over time\n"
                "- PCA features are anonymised, so explanations cannot be mapped to real-world behaviour\n"
                "- Scores are not calibrated probabilities; costs of FP/FN are not modelled\n"
                "- Not production banking software")
with c2:
    st.subheader("Future improvements")
    st.markdown("- Real-time stream simulation and alert management\n- Drift detection and scheduled retraining\n"
                "- Isolation Forest / autoencoder anomaly detection\n- Cost-sensitive threshold selection\n"
                "- Probability calibration and monitoring dashboards")
