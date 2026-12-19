import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from dashboard.components import backend, data, theme  # noqa: E402
from src import config  # noqa: E402

theme.apply_theme()
theme.page_header("Executive Overview", "Dataset, model and activity at a glance")

eda, metrics, meta = data.eda_summary(), data.metrics(), data.metadata()

if eda:
    cc = eda["class_counts"]
    theme.kpi_row([
        ("Transactions analysed", f"{eda['n_rows']:,}", "rows in the loaded dataset"),
        ("Legitimate", f"{cc.get('0', 0):,}", "", theme.BLUE),
        ("Fraudulent", f"{cc.get('1', 0):,}", "", theme.RED),
        ("Fraud rate", f"{eda['fraud_percentage']:.3f}%", f"~1 in {eda['imbalance_ratio'] + 1:,.0f}", theme.AMBER),
    ])
else:
    theme.empty_state(*data.NO_EDA)

st.write("")
if metrics:
    t = metrics["final"]["test"]
    theme.kpi_row([
        ("Selected model", metrics["final"]["display_name"], metrics["final"]["strategy_label"]),
        ("Recall (test)", f"{t['recall']:.3f}", "share of fraud caught", theme.GREEN),
        ("Precision (test)", f"{t['precision']:.3f}", "share of flags that are fraud", theme.GREEN),
        ("Average Precision (test)", f"{t['auprc']:.3f}", "AUPRC", theme.VIOLET),
    ])
else:
    theme.empty_state(*data.NO_MODEL)

st.write("")
left, right = st.columns(2)
with left:
    st.subheader("Transaction distribution")
    if eda:
        fig = go.Figure(go.Bar(x=["Legitimate", "Fraud"], y=[cc.get("0", 0), cc.get("1", 0)],
                               marker_color=[theme.BLUE, theme.RED], text=[f"{cc.get('0', 0):,}", f"{cc.get('1', 0):,}"]))
        fig.update_yaxes(type="log", title="Transactions (log scale)")
        st.plotly_chart(theme.style_fig(fig))
    else:
        theme.empty_state("Waiting for dataset analysis", "Run the EDA step to populate this chart.")
with right:
    st.subheader("Fraud trend over time")
    if eda:
        th = eda["time_hourly"]
        total = [a + b for a, b in zip(th["legit"], th["fraud"])]
        fig = go.Figure()
        fig.add_bar(x=th["hour"], y=th["fraud"], name="Fraud cases", marker_color=theme.RED)
        fig.add_scatter(x=th["hour"], y=[100 * f / t if t else None for f, t in zip(th["fraud"], total)],
                        name="Fraud rate %", yaxis="y2", line=dict(color=theme.CYAN))
        fig.update_layout(yaxis2=dict(overlaying="y", side="right", title="Fraud rate %", showgrid=False),
                          xaxis_title="Hours since first transaction", yaxis_title="Fraud cases")
        st.plotly_chart(theme.style_fig(fig))
    else:
        theme.empty_state("Waiting for dataset analysis", "Run the EDA step to populate this chart.")

left, right = st.columns([3, 2])
with left:
    st.subheader("Recent prediction activity")
    rows = backend.get_history(10)
    if rows:
        df = pd.DataFrame(rows)[["created_at", "reference_id", "status", "fraud_probability", "risk_category", "source"]]
        df["fraud_probability"] = (100 * df["fraud_probability"]).round(1).astype(str) + "%"
        st.dataframe(df, hide_index=True)
    else:
        theme.empty_state("No predictions yet", "Use the Transaction Analyzer to score a transaction.")
with right:
    st.subheader("Model status")
    ok = backend.model_available()
    theme.callout(("Model loaded and ready." if ok else "No trained model available yet.")
                  + f" Backend: {'FastAPI service' if backend.mode() == 'api' else 'local model'}.",
                  "info" if ok else "warn")
    if meta:
        st.write(f"**Threshold:** {meta['threshold']:.4f}  \n**Trained:** {meta['trained_at']}  \n"
                 f"**Risk bands:** High ≥ threshold, Medium ≥ {config.RISK_MEDIUM_FRACTION:g} × threshold")
        if meta.get("quick_mode"):
            theme.callout("This model was trained in quick (smoke-test) mode. Retrain without --quick for real results.", "warn")
