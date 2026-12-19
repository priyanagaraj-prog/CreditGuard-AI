"""Visual theme: dark-navy fintech look, KPI cards, chart styling helpers."""
from __future__ import annotations

import html

import streamlit as st

NAVY, PANEL = "#0A1428", "#101E3A"
CYAN, BLUE, VIOLET = "#22D3EE", "#3B82F6", "#A78BFA"
RED, AMBER, GREEN = "#F43F5E", "#F59E0B", "#10B981"
TEXT, MUTED = "#E6EDF7", "#8EA0BC"

RISK_COLORS = {"High Risk": RED, "Medium Risk": AMBER, "Low Risk": GREEN}

_CSS = f"""
<style>
.stApp {{ background: radial-gradient(1200px 600px at 10% -10%, #12274d 0%, {NAVY} 55%); color: {TEXT}; }}
section[data-testid="stSidebar"] {{ background: linear-gradient(180deg,#0d1b36 0%,#0A1428 100%);
    border-right: 1px solid rgba(34,211,238,.12); }}
.block-container {{ padding-top: 2rem; max-width: 1280px; }}
h1,h2,h3 {{ letter-spacing: -0.01em; }}
.cg-header h1 {{ font-size: 2rem; margin: 0; background: linear-gradient(90deg,#fff,{CYAN});
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; }}
.cg-header p {{ color: {MUTED}; margin: .25rem 0 1.25rem 0; }}
.cg-card {{ background: linear-gradient(145deg, rgba(25,45,84,.75), rgba(16,30,58,.85));
    border: 1px solid rgba(148,163,184,.14); border-radius: 16px; padding: 16px 18px;
    box-shadow: 0 8px 24px rgba(0,0,0,.25); height: 100%; }}
.cg-kpi-label {{ color: {MUTED}; font-size: .78rem; text-transform: uppercase; letter-spacing: .08em; }}
.cg-kpi-value {{ font-size: 1.7rem; font-weight: 700; margin-top: 2px; }}
.cg-kpi-sub {{ color: {MUTED}; font-size: .78rem; margin-top: 2px; }}
.cg-chip {{ display:inline-block; padding: 4px 12px; border-radius: 999px; font-weight: 600; font-size: .85rem; }}
.cg-callout {{ border-left: 3px solid {CYAN}; background: rgba(34,211,238,.07); border-radius: 8px;
    padding: 10px 14px; margin: 8px 0; color: {TEXT}; font-size: .92rem; }}
.cg-callout.warn {{ border-color: {AMBER}; background: rgba(245,158,11,.08); }}
.cg-empty {{ border: 1px dashed rgba(148,163,184,.35); border-radius: 16px; padding: 28px; text-align:center;
    background: rgba(16,30,58,.5); }}
.cg-empty code {{ background: rgba(34,211,238,.12); padding: 2px 8px; border-radius: 6px; color: {CYAN}; }}
.cg-brand {{ font-size: 1.25rem; font-weight: 800; letter-spacing: .04em; }}
.cg-brand span {{ color: {CYAN}; }}
div[data-testid="stMetric"] {{ background: rgba(16,30,58,.6); border-radius: 12px; padding: 10px 14px; }}
</style>
"""


def apply_theme() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def page_header(title: str, subtitle: str = "") -> None:
    st.markdown(f'<div class="cg-header"><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>',
                unsafe_allow_html=True)


def kpi(label: str, value, sub: str = "", accent: str = CYAN) -> None:
    st.markdown(
        f'<div class="cg-card"><div class="cg-kpi-label">{html.escape(label)}</div>'
        f'<div class="cg-kpi-value" style="color:{accent}">{html.escape(str(value))}</div>'
        f'<div class="cg-kpi-sub">{html.escape(sub)}</div></div>', unsafe_allow_html=True)


def kpi_row(items: list[tuple]) -> None:
    cols = st.columns(len(items))
    for col, item in zip(cols, items):
        with col:
            kpi(*item)


def empty_state(title: str, hint: str, command: str | None = None) -> None:
    cmd = f"<br><br><code>{html.escape(command)}</code>" if command else ""
    st.markdown(f'<div class="cg-empty"><h4>{html.escape(title)}</h4>'
                f'<span style="color:{MUTED}">{html.escape(hint)}</span>{cmd}</div>', unsafe_allow_html=True)


def callout(text: str, kind: str = "info") -> None:
    cls = "cg-callout warn" if kind == "warn" else "cg-callout"
    st.markdown(f'<div class="{cls}">{html.escape(text)}</div>', unsafe_allow_html=True)


def risk_chip(category: str) -> str:
    color = RISK_COLORS.get(category, BLUE)
    return (f'<span class="cg-chip" style="background:{color}22;color:{color};border:1px solid {color}66">'
            f'{html.escape(category)}</span>')


def style_fig(fig, height: int = 340):
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT), margin=dict(l=10, r=10, t=45, b=10),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        colorway=[CYAN, BLUE, VIOLET, AMBER, RED, GREEN])
    fig.update_xaxes(gridcolor="rgba(148,163,184,.12)", zerolinecolor="rgba(148,163,184,.2)")
    fig.update_yaxes(gridcolor="rgba(148,163,184,.12)", zerolinecolor="rgba(148,163,184,.2)")
    return fig
