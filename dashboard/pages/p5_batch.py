import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

from dashboard.components import backend, data, theme  # noqa: E402
from src import config  # noqa: E402
from src.predict import ModelNotAvailableError  # noqa: E402
from src.preprocessing import InputValidationError, validate_feature_frame  # noqa: E402

MAX_ROWS = 100_000

theme.apply_theme()
theme.page_header("Batch Analysis", "Upload a CSV of transaction features and score every row")

if not backend.model_available():
    theme.empty_state(*data.NO_MODEL)
    st.stop()

st.markdown(f"Required columns: `{', '.join(config.FEATURE_COLUMNS)}`. An optional `Class` column is ignored "
            "for scoring (it is only used to show a confusion matrix if present). Your file is never modified.")
template = pd.DataFrame(columns=config.FEATURE_COLUMNS).to_csv(index=False)
c1, c2 = st.columns(2)
c1.download_button("Download empty CSV template", template, "creditguard_template.csv", "text/csv")
samples = data.artifact_csv("sample_transactions.csv")
if samples is not None:
    c2.download_button("Download real anonymised sample rows", samples.to_csv(index=False),
                       "creditguard_samples.csv", "text/csv")

up = st.file_uploader("Transaction CSV", type=["csv"])
if up is None:
    theme.empty_state("No file uploaded", "Upload a CSV with the columns above, or download the template/sample first.")
    st.stop()

try:
    df = pd.read_csv(up)
except Exception as exc:
    st.error(f"Could not read the file as CSV: {exc}")
    st.stop()
if len(df) > MAX_ROWS:
    st.error(f"File has {len(df):,} rows; this dashboard processes at most {MAX_ROWS:,} per upload.")
    st.stop()

st.subheader("Preview")
st.dataframe(df.head(20))
st.caption(f"{len(df):,} rows x {df.shape[1]} columns")
try:
    validate_feature_frame(df)
except InputValidationError as exc:
    st.error("The file did not pass validation:\n\n" + "\n".join(f"- {p}" for p in exc.problems))
    st.stop()

save = st.checkbox("Also save results to the demonstration history", value=False)
if st.button("Run fraud analysis", type="primary"):
    try:
        with st.spinner("Scoring transactions..."):
            results = backend.predict_batch(df, save_history=save)
        out = df.copy()  # original columns untouched; predictions are appended with a cg_ prefix
        out["cg_fraud_probability"] = [r["fraud_probability"] for r in results]
        out["cg_prediction"] = [r["prediction"] for r in results]
        out["cg_risk_category"] = [r["risk_category"] for r in results]
        out["cg_decision"] = [r["decision"] for r in results]
        st.session_state["batch_out"] = out
        st.session_state["batch_threshold"] = results[0]["threshold"]
    except (InputValidationError, ModelNotAvailableError) as exc:
        st.error(str(exc))
    except Exception as exc:
        st.error(f"Batch prediction failed: {exc}")

out = st.session_state.get("batch_out")
if out is not None and len(out) == len(df):
    flagged = int(out["cg_prediction"].sum())
    theme.kpi_row([("Transactions scored", f"{len(out):,}", ""),
                   ("Flagged as potential fraud", f"{flagged:,}", f"{100 * flagged / len(out):.2f}% of the file", theme.RED),
                   ("Decision threshold", f"{st.session_state['batch_threshold']:.4f}", "")])
    st.write("")
    a, b = st.columns(2)
    risk_counts = out["cg_risk_category"].value_counts().reset_index()
    risk_counts.columns = ["risk", "count"]
    a.plotly_chart(theme.style_fig(px.bar(risk_counts, x="risk", y="count", color="risk",
                                          color_discrete_map=theme.RISK_COLORS, title="Risk categories")))
    b.plotly_chart(theme.style_fig(px.histogram(out, x="cg_fraud_probability", nbins=40,
                                                title="Fraud score distribution", log_y=True)))
    if "Class" in out.columns and out["Class"].isin([0, 1]).all():
        cm = pd.crosstab(out["Class"], out["cg_prediction"]).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
        st.markdown("**Confusion matrix vs the `Class` column in your file** (rows = actual, columns = predicted)")
        st.dataframe(cm)
        theme.callout("If this file contains rows the model was trained on, these numbers will be optimistic.", "warn")
    st.subheader("Results")
    st.dataframe(out.sort_values("cg_fraud_probability", ascending=False).head(500))
    st.download_button("Download full results (CSV)", out.to_csv(index=False), "creditguard_predictions.csv", "text/csv")
