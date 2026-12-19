"""CreditGuard AI dashboard entry point:  streamlit run dashboard/app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="CreditGuard AI", page_icon=":material/shield:", layout="wide")

from dashboard.components import backend, theme  # noqa: E402

theme.apply_theme()

pages = [
    st.Page("pages/p1_overview.py", title="Executive Overview", icon=":material/dashboard:", default=True),
    st.Page("pages/p2_explorer.py", title="Dataset Explorer", icon=":material/table_chart:"),
    st.Page("pages/p3_model_lab.py", title="Model Lab", icon=":material/science:"),
    st.Page("pages/p4_analyzer.py", title="Transaction Analyzer", icon=":material/manage_search:"),
    st.Page("pages/p5_batch.py", title="Batch Analysis", icon=":material/upload_file:"),
    st.Page("pages/p6_insights.py", title="Fraud Insights", icon=":material/insights:"),
    st.Page("pages/p7_about.py", title="Project Information", icon=":material/info:"),
]
with st.sidebar:
    st.markdown('<div class="cg-brand">CREDIT<span>GUARD</span> AI</div>', unsafe_allow_html=True)
    st.caption("Fraud detection and risk analysis")
nav = st.navigation(pages)
with st.sidebar:
    st.divider()
    m = backend.mode()
    st.caption("Prediction backend: " + ("FastAPI service" if m == "api" else "local model"))
    st.caption("Educational prototype. Not for real payment decisions.")
nav.run()
