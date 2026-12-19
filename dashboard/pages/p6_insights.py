import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from dashboard.components import data, theme  # noqa: E402
from src.explainability import CAVEAT  # noqa: E402

theme.apply_theme()
theme.page_header("Fraud Insights", "What the data shows and what the model relies on")
theme.callout(CAVEAT, "warn")

eda, metrics, imp = data.eda_summary(), data.metrics(), data.artifact_json("feature_importance.json")

st.subheader("Statistical observations (dataset)")
if eda:
    for line in eda["insights"]:
        st.markdown(f"- {line}")
    top = pd.DataFrame(eda["top_features_by_effect"])
    fig = go.Figure(go.Bar(x=top["corr_with_class"], y=top["feature"], orientation="h", marker_color=theme.CYAN))
    fig.update_layout(title="Correlation with the fraud label (association, not causation)", yaxis_autorange="reversed")
    st.plotly_chart(theme.style_fig(fig))
else:
    theme.empty_state(*data.NO_EDA)

st.subheader("Model explainability")
if imp:
    c1, c2 = st.columns(2)
    for col, key, mkey in ((c1, "native", "native_method"), (c2, "contribution", "contribution_method")):
        with col:
            rows = (imp.get(key) or [])[:12]
            if rows:
                fig = go.Figure(go.Bar(x=[r["importance"] for r in rows], y=[r["feature"] for r in rows],
                                       orientation="h", marker_color=theme.BLUE if key == "native" else theme.VIOLET))
                fig.update_layout(title=imp.get(mkey) or key, yaxis_autorange="reversed")
                st.plotly_chart(theme.style_fig(fig, 420))
            else:
                st.info(imp.get("contribution_note") or "Not available.")
    if imp.get("contribution_note"):
        st.caption(imp["contribution_note"])
    st.caption("`hour_sin` / `hour_cos` encode the hour of the recording window; `Amount_log` is log(1+Amount), robust-scaled.")
else:
    theme.empty_state(*data.NO_MODEL)

st.subheader("Evaluation insights")
if metrics:
    t, f = metrics["final"]["test"], metrics["final"]
    cm = t["confusion_matrix"]
    st.markdown(
        f"- On {t['n']:,} held-out test transactions ({t['n_fraud']} fraud), **{f['display_name']}** caught "
        f"{cm['tp']} of {t['n_fraud']} frauds (recall {t['recall']:.1%}) and {t['precision']:.1%} of its flags were real fraud.\n"
        f"- It missed {cm['fn']} fraud cases (false negatives) and wrongly flagged {cm['fp']} legitimate transactions (false positives).\n"
        f"- The threshold ({f['threshold']:.4f}) was tuned on validation data, not the test set.")
    rob = metrics.get("robustness_chronological", {})
    if rob.get("status") == "ok":
        st.markdown(f"- On a chronological split (train on past, test on future) the same configuration reached "
                    f"AUPRC {rob['test']['auprc']:.3f} and recall {rob['test']['recall']:.1%}.")
else:
    theme.empty_state(*data.NO_MODEL)
