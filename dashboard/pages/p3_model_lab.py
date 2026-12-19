import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from dashboard.components import data, theme  # noqa: E402
from src import config  # noqa: E402
from src.evaluate import CONFUSION_EXPLANATIONS  # noqa: E402
from src.imbalance import STRATEGIES  # noqa: E402

theme.apply_theme()
theme.page_header("Model Lab", "Five algorithms, five imbalance strategies - compared on real evaluation results")

metrics = data.metrics()
if not metrics:
    theme.empty_state(*data.NO_MODEL)
    st.stop()
if metrics.get("quick_mode"):
    theme.callout("These results come from a quick smoke-test run. Retrain without --quick for meaningful numbers.", "warn")

final = metrics["final"]
st.subheader("Why this model was selected")
theme.callout(f"{final['display_name']} + {final['strategy_label']} (threshold {final['threshold']:.4f}). "
              + metrics["selection_rationale"])

comp = data.artifact_csv("model_comparison.csv")
tab1, tab2, tab3, tab4, tab5 = st.tabs(["Comparison", "Confusion matrices", "ROC / PR curves",
                                        "Imbalance strategies", "Robustness & overfitting"])
with tab1:
    show = comp.copy()
    st.dataframe(show.style.format({c: "{:.4f}" for c in show.select_dtypes("float").columns}), hide_index=True)
    mcols = ["test_precision", "test_recall", "test_f1", "test_auprc", "test_roc_auc", "test_accuracy"]
    long = comp.melt(id_vars="model", value_vars=mcols, var_name="metric", value_name="value")
    long["metric"] = long["metric"].str.replace("test_", "")
    st.plotly_chart(theme.style_fig(px.bar(long, x="metric", y="value", color="model", barmode="group",
                                           title="Test-set metrics (thresholds tuned on validation)"), 400))
    theme.callout(f"Accuracy is shown but never decides the winner: always answering 'legitimate' would score "
                  f"{metrics['naive_baseline']['accuracy_always_legit']:.4f} accuracy with zero recall.")

with tab2:
    names = {v["display_name"]: k for k, v in metrics["models"].items()}
    pick = st.selectbox("Model", list(names), index=list(names.values()).index(final["model"]))
    m = metrics["models"][names[pick]]["test"]
    cm = m["confusion_matrix"]
    mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    fig = px.imshow(mat, x=["Pred. legitimate", "Pred. fraud"], y=["Actual legitimate", "Actual fraud"],
                    text_auto=",", color_continuous_scale="Blues")
    c1, c2 = st.columns([3, 2])
    with c1:
        st.plotly_chart(theme.style_fig(fig, 380))
    with c2:
        for k, v in CONFUSION_EXPLANATIONS.items():
            st.markdown(f"**{k}** - {v}")
        st.caption("Lowering the threshold catches more fraud (higher recall) but flags more legitimate "
                   "customers (lower precision); raising it does the opposite.")

with tab3:
    curves = data.artifact_json("curves.json")
    c1, c2 = st.columns(2)
    roc, pr = go.Figure(), go.Figure()
    for k, v in curves.items():
        roc.add_scatter(x=v["roc"]["fpr"], y=v["roc"]["tpr"], name=v["label"], mode="lines")
        pr.add_scatter(x=v["pr"]["recall"], y=v["pr"]["precision"], name=v["label"], mode="lines")
    roc.add_scatter(x=[0, 1], y=[0, 1], line=dict(dash="dash", color="gray"), name="Chance")
    prev = next(iter(curves.values()))["prevalence"]
    pr.add_hline(y=prev, line_dash="dash", line_color="gray", annotation_text="No-skill")
    roc.update_layout(title="ROC curves (test)", xaxis_title="False positive rate", yaxis_title="True positive rate")
    pr.update_layout(title="Precision-Recall curves (test)", xaxis_title="Recall", yaxis_title="Precision")
    with c1:
        st.plotly_chart(theme.style_fig(roc, 420))
    with c2:
        st.plotly_chart(theme.style_fig(pr, 420))
    theme.callout("With extreme imbalance the PR curve is more informative than ROC: ROC-AUC can look excellent "
                  "even when precision is poor.")

with tab4:
    sc = data.artifact_csv("strategy_comparison.csv")
    pivot = sc.pivot(index="model", columns="strategy", values="val_auprc")
    pivot.index = [config.DISPLAY_NAMES[i] for i in pivot.index]
    st.markdown("**Validation AUPRC, default parameters**")
    st.plotly_chart(theme.style_fig(px.imshow(pivot, text_auto=".3f", color_continuous_scale="Teal", aspect="auto"), 360))
    st.markdown("**Advantages and limitations**")
    st.dataframe(pd.DataFrame(STRATEGIES).T[["label", "advantages", "limitations"]], hide_index=True)
    theme.callout("Resampling is applied inside the training pipeline only. Validation and test data keep their original class balance.")

with tab5:
    rob = metrics.get("robustness_chronological", {})
    if rob.get("status") == "ok":
        a, b = metrics["final"]["test"], rob["test"]
        tbl = pd.DataFrame({"Stratified random test": a, "Chronological test (past -> future)": b}).loc[
            ["precision", "recall", "f1", "auprc", "roc_auc", "n_fraud"]]
        st.dataframe(tbl.style.format("{:.4f}"))
        theme.callout("A noticeably lower chronological score would suggest the model degrades on future data (drift).")
    else:
        st.info(f"Chronological check skipped: {rob.get('reason', 'not available')}")
    sweep = data.artifact_csv("decision_tree_depth_sweep.csv")
    if sweep is not None:
        fig = go.Figure()
        fig.add_scatter(x=sweep["max_depth"].astype(str), y=sweep["train_auprc"], name="Train AUPRC")
        fig.add_scatter(x=sweep["max_depth"].astype(str), y=sweep["val_auprc"], name="Validation AUPRC")
        fig.update_layout(title="Decision tree: depth vs overfitting", xaxis_title="max_depth")
        st.plotly_chart(theme.style_fig(fig))
