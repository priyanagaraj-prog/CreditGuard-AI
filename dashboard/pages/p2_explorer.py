import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from dashboard.components import data, theme  # noqa: E402

theme.apply_theme()
theme.page_header("Dataset Explorer", "Structure, quality and class differences in the transaction data")

eda = data.eda_summary()
if not eda:
    theme.empty_state(*data.NO_EDA)
    st.stop()

theme.kpi_row([
    ("Rows", f"{eda['n_rows']:,}", ""), ("Columns", eda["n_columns"], ""),
    ("Missing values", f"{eda['missing_total']:,}", "", theme.GREEN if eda["missing_total"] == 0 else theme.AMBER),
    ("Duplicate rows", f"{eda['duplicates']:,}", "removed before training", theme.AMBER),
])
for w in eda.get("validation_warnings", []):
    theme.callout(w, "warn")
st.write("")

tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Distributions", "Correlation", "Fraud vs legitimate"])

with tab1:
    st.markdown("**Statistical summary**")
    st.dataframe(pd.DataFrame(eda["describe"]).T)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Data types and missing values**")
        st.dataframe(pd.DataFrame({"dtype": eda["dtypes"], "missing": eda["missing_per_column"]}))
    with c2:
        st.markdown("**Key observations**")
        for line in eda["insights"]:
            st.markdown(f"- {line}")

with tab2:
    ah = eda["amount_hist"]
    edges = np.array(ah["edges"])
    mids = np.expm1((edges[:-1] + edges[1:]) / 2)
    c1, c2 = st.columns(2)
    with c1:
        norm = st.toggle("Normalise each class (density)", value=True)
        fig = go.Figure()
        for key, name, color in (("legit", "Legitimate", theme.BLUE), ("fraud", "Fraud", theme.RED)):
            y = np.array(ah[key], dtype=float)
            fig.add_bar(x=mids, y=y / y.sum() if norm and y.sum() else y, name=name, marker_color=color, opacity=0.7)
        fig.update_layout(barmode="overlay", title="Amount distribution (log axis)", xaxis_type="log",
                          xaxis_title="Amount", yaxis_title="Share" if norm else "Count")
        st.plotly_chart(theme.style_fig(fig))
    with c2:
        th = eda["time_hourly"]
        fig = go.Figure()
        fig.add_bar(x=th["hour"], y=th["legit"], name="Legitimate", marker_color=theme.BLUE)
        fig.add_bar(x=th["hour"], y=th["fraud"], name="Fraud", marker_color=theme.RED)
        fig.update_layout(barmode="stack", title="Transactions per hour", xaxis_title="Hours since first transaction")
        st.plotly_chart(theme.style_fig(fig))

with tab3:
    cols = eda["correlation"]["columns"]
    fig = px.imshow(np.array(eda["correlation"]["matrix"]), x=cols, y=cols, zmin=-1, zmax=1,
                    color_continuous_scale="RdBu_r", aspect="auto")
    st.plotly_chart(theme.style_fig(fig, 640))
    theme.callout("V1-V28 are PCA components, so they are close to uncorrelated with each other by construction.")

with tab4:
    fs = pd.DataFrame(eda["feature_stats"]).T
    top = pd.DataFrame(eda["top_features_by_effect"])
    fig = go.Figure(go.Bar(x=top["cohens_d"], y=top["feature"], orientation="h",
                           marker_color=[theme.RED if v > 0 else theme.BLUE for v in top["cohens_d"]]))
    fig.update_layout(title="Largest standardised differences (Cohen's d, fraud vs legitimate)", yaxis_autorange="reversed")
    st.plotly_chart(theme.style_fig(fig))
    feat = st.selectbox("Inspect a feature", list(fs.index))
    st.dataframe(fs.loc[[feat]].T.rename(columns={feat: "value"}))
    theme.callout("These are statistical associations in this dataset, not causal explanations.")
