import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from dashboard.components import backend, data, theme  # noqa: E402
from src import config  # noqa: E402
from src.predict import ModelNotAvailableError  # noqa: E402
from src.preprocessing import InputValidationError  # noqa: E402

theme.apply_theme()
theme.page_header("Transaction Analyzer", "Score a single transaction with the trained model")
theme.callout("Enter only the anonymised dataset features. Never type real card numbers, CVVs, PINs or passwords.", "warn")

if not backend.model_available():
    theme.empty_state(*data.NO_MODEL)
    st.stop()

samples = data.artifact_csv("sample_transactions.csv")
for col in config.FEATURE_COLUMNS:
    st.session_state.setdefault(f"f_{col}", 0.0)


def _load_sample(idx: int) -> None:
    row = samples.iloc[idx]
    for col in config.FEATURE_COLUMNS:
        st.session_state[f"f_{col}"] = float(row[col])
    st.session_state["loaded_label"] = int(row["Class"])
    st.session_state.pop("analysis", None)


if samples is not None and len(samples):
    c1, c2 = st.columns([3, 1])
    labels = [f"Sample {i + 1} (known label: {'fraud' if r.Class == 1 else 'legitimate'}, amount {r.Amount:,.2f})"
              for i, r in samples.reset_index(drop=True).iterrows()]
    choice = c1.selectbox("Real anonymised test-set transactions", range(len(labels)), format_func=lambda i: labels[i])
    c2.write("")
    c2.write("")
    c2.button("Load sample", on_click=_load_sample, args=(choice,))
else:
    st.caption("No sample transactions available - they are created by `python run.py train`.")

c1, c2 = st.columns(2)
c1.number_input("Time (seconds since first transaction)", min_value=0.0, step=1.0, key="f_Time")
c2.number_input("Amount", min_value=0.0, step=1.0, key="f_Amount")
with st.expander("Anonymised PCA features V1 - V28", expanded=False):
    cols = st.columns(4)
    for i, col in enumerate(config.PCA_COLUMNS):
        cols[i % 4].number_input(col, step=0.1, format="%.4f", key=f"f_{col}")
save = st.checkbox("Save this result to the demonstration history", value=True)

if st.button("Analyze transaction", type="primary"):
    record = {col: float(st.session_state[f"f_{col}"]) for col in config.FEATURE_COLUMNS}
    try:
        with st.spinner("Scoring..."):
            st.session_state["analysis"] = backend.predict_one(record, save_history=save)
    except InputValidationError as exc:
        st.error("Please fix the input:\n\n" + "\n".join(f"- {p}" for p in exc.problems))
    except ModelNotAvailableError as exc:
        st.error(str(exc))
    except Exception as exc:  # network / unexpected
        st.error(f"Prediction failed: {exc}")

res = st.session_state.get("analysis")
if res:
    st.divider()
    left, right = st.columns([2, 3])
    with left:
        p = res["fraud_probability"]
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=100 * p, number=dict(suffix="%"),
            title=dict(text="Model fraud score"),
            gauge=dict(axis=dict(range=[0, 100]), bar=dict(color=theme.RISK_COLORS[res["risk_category"]]),
                       steps=[dict(range=[0, 100 * res["threshold"] * config.RISK_MEDIUM_FRACTION], color="rgba(16,185,129,.15)"),
                              dict(range=[100 * res["threshold"] * config.RISK_MEDIUM_FRACTION, 100 * res["threshold"]], color="rgba(245,158,11,.15)"),
                              dict(range=[100 * res["threshold"], 100], color="rgba(244,63,94,.15)")],
                       threshold=dict(line=dict(color="white", width=3), value=100 * res["threshold"]))))
        st.plotly_chart(theme.style_fig(gauge, 300))
    with right:
        st.markdown(theme.risk_chip(res["risk_category"]), unsafe_allow_html=True)
        st.markdown(f"### {res['status']}")
        st.write(f"**Decision:** {res['decision']}  \n**Decision threshold:** {res['threshold']:.4f}  \n"
                 f"**Model:** {res['model_name']}  \n**Reference ID:** `{res['reference_id']}`")
        if st.session_state.get("loaded_label") is not None:
            st.caption(f"Known label of the loaded sample: {'fraud' if st.session_state['loaded_label'] == 1 else 'legitimate'}.")
        st.caption(res["disclaimer"])
    ex = res.get("explanation")
    if ex and ex.get("top_features"):
        st.subheader("Why did the model score it this way?")
        tf = ex["top_features"]
        fig = go.Figure(go.Bar(x=[f["contribution"] for f in tf], y=[f["feature"] for f in tf], orientation="h",
                               marker_color=[theme.RED if f["contribution"] > 0 else theme.GREEN for f in tf]))
        fig.update_layout(title=f"Top contributions ({ex['method']}); red raises, green lowers the fraud score",
                          yaxis_autorange="reversed")
        st.plotly_chart(theme.style_fig(fig, 320))
        theme.callout(ex["note"])
