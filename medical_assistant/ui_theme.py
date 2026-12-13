"""Shared Streamlit UI theme for CCare."""

from __future__ import annotations

import streamlit as st


HARMONY_CSS = """
<style>
    :root {
        --cc-bg0: #050912;
        --cc-bg1: #081426;
        --cc-bg2: #0e2438;
        --cc-panel: rgba(8, 20, 38, .72);
        --cc-panel-strong: rgba(12, 31, 54, .84);
        --cc-line: rgba(137, 220, 255, .18);
        --cc-line-hot: rgba(34, 211, 238, .48);
        --cc-text: #f3fbff;
        --cc-muted: #91b8c9;
        --cc-cyan: #22d3ee;
        --cc-mint: #34d399;
        --cc-violet: #8b5cf6;
        --cc-rose: #fb7185;
        --cc-amber: #facc15;
    }
    #MainMenu, footer, header[data-testid="stHeader"], [data-testid="stSidebarNav"] {
        display: none !important;
    }
    section[data-testid="stSidebar"] {
        background:
            linear-gradient(180deg, rgba(7, 16, 31, .96), rgba(9, 26, 44, .90)),
            radial-gradient(circle at 30% 0%, rgba(34, 211, 238, .22), transparent 32%) !important;
        border-right: 1px solid var(--cc-line) !important;
        box-shadow: 18px 0 70px rgba(0, 0, 0, .28);
        backdrop-filter: blur(28px) saturate(1.28);
    }
    section[data-testid="stSidebar"] > div {
        padding-top: 1.2rem;
    }
    section[data-testid="stSidebar"] * {
        color: var(--cc-text) !important;
    }
    .stApp {
        background:
            radial-gradient(circle at 14% 12%, rgba(34, 211, 238, .22), transparent 28%),
            radial-gradient(circle at 88% 4%, rgba(139, 92, 246, .22), transparent 26%),
            radial-gradient(circle at 70% 92%, rgba(52, 211, 153, .12), transparent 30%),
            linear-gradient(135deg, var(--cc-bg0) 0%, var(--cc-bg1) 46%, var(--cc-bg2) 100%) !important;
        color: var(--cc-text) !important;
    }
    .stApp::before {
        content: "";
        position: fixed;
        inset: 0;
        z-index: 0;
        pointer-events: none;
        background-image:
            linear-gradient(rgba(137, 220, 255, .055) 1px, transparent 1px),
            linear-gradient(90deg, rgba(137, 220, 255, .045) 1px, transparent 1px),
            radial-gradient(circle at 50% 20%, rgba(34, 211, 238, .13), transparent 28%);
        background-size: 42px 42px, 42px 42px, 100% 100%;
        mask-image: radial-gradient(ellipse at 50% 28%, black 0%, transparent 78%);
        animation: ccGridDrift 18s linear infinite;
    }
    .stApp::after {
        content: "";
        position: fixed;
        inset: -20% -10%;
        z-index: 0;
        pointer-events: none;
        background:
            conic-gradient(from 210deg at 50% 50%, transparent, rgba(34,211,238,.10), transparent, rgba(139,92,246,.10), transparent);
        filter: blur(26px);
        opacity: .72;
        animation: ccAurora 14s ease-in-out infinite alternate;
    }
    .stApp > div, section[data-testid="stSidebar"] {
        position: relative;
        z-index: 1;
    }
    @keyframes ccGridDrift {
        from { background-position: 0 0, 0 0, 0 0; }
        to { background-position: 42px 42px, -42px 42px, 0 0; }
    }
    @keyframes ccAurora {
        from { transform: translate3d(-2%, -1%, 0) rotate(0deg); opacity: .54; }
        to { transform: translate3d(2%, 1%, 0) rotate(8deg); opacity: .88; }
    }
    .block-container {
        padding-top: 1rem !important;
        padding-bottom: 2rem !important;
        max-width: 1220px !important;
    }
    h1, h2, h3, h4, p, label, span, div {
        letter-spacing: 0 !important;
    }
    h1, h2, h3, h4, p, label, span, div {
        color: var(--cc-text) !important;
    }
    .h-shell {
        min-height: auto;
        border-radius: 30px;
        padding: clamp(.85rem, 1.8vw, 1.25rem);
        background:
            linear-gradient(145deg, rgba(11, 28, 49, .78), rgba(5, 14, 28, .58));
        border: 1px solid var(--cc-line);
        box-shadow: 0 32px 90px rgba(0, 0, 0, .34), inset 0 1px 0 rgba(255,255,255,.07);
        backdrop-filter: blur(30px) saturate(1.22);
    }
    .h-shell:empty {
        display: none !important;
    }
    .h-nav {
        display: flex; align-items: center; gap: .7rem; flex-wrap: wrap;
        padding: .64rem .7rem; margin-bottom: 1rem;
        border: 1px solid rgba(137,220,255,.16);
        border-radius: 22px;
        background: rgba(7, 20, 38, .54);
        box-shadow: inset 0 1px 0 rgba(255,255,255,.06), 0 14px 34px rgba(0,0,0,.14);
    }
    .h-brand {
        font-weight: 850; color: var(--cc-text) !important; font-size: .98rem;
        padding: .28rem .58rem; border-radius: 16px;
        background: linear-gradient(135deg, rgba(34,211,238,.18), rgba(139,92,246,.14));
        border: 1px solid rgba(137,220,255,.18);
    }
    .h-chip {
        display: inline-flex; align-items: center; gap: .35rem;
        padding: .36rem .74rem; border-radius: 999px;
        background: rgba(10, 36, 60, .68);
        border: 1px solid rgba(137,220,255,.22);
        color: #c9f5ff !important; font-size: .78rem; font-weight: 700;
    }
    .h-hero {
        border-radius: 28px;
        padding: clamp(1.4rem, 4vw, 2.6rem);
        background:
            radial-gradient(circle at 18% 18%, rgba(34,211,238,.18), transparent 30%),
            radial-gradient(circle at 88% 4%, rgba(251,113,133,.12), transparent 28%),
            linear-gradient(135deg, rgba(13, 40, 66, .86), rgba(6, 17, 32, .62));
        border: 1px solid rgba(137,220,255,.17);
        box-shadow: 0 24px 64px rgba(0,0,0,.24), inset 0 1px 0 rgba(255,255,255,.07);
        overflow: hidden;
    }
    .h-title {
        font-size: clamp(2.35rem, 5vw, 4.65rem);
        line-height: .96;
        color: var(--cc-text) !important;
        font-weight: 900;
        margin: .3rem 0 .7rem 0;
    }
    .h-title .accent {
        color: var(--cc-cyan) !important;
        text-shadow: 0 0 30px rgba(34,211,238,.26);
    }
    .h-sub {
        color: var(--cc-muted) !important;
        font-size: .98rem;
        line-height: 1.75;
        max-width: 680px;
    }
    .h-card {
        border-radius: 22px;
        padding: 1.1rem;
        background: linear-gradient(145deg, rgba(12, 31, 54, .78), rgba(7, 20, 38, .58));
        border: 1px solid rgba(137,220,255,.16);
        box-shadow: 0 18px 46px rgba(0,0,0,.22), inset 0 1px 0 rgba(255,255,255,.06);
        backdrop-filter: blur(22px) saturate(1.15);
    }
    .h-card.tight { padding: .85rem; border-radius: 20px; }
    .h-card-title {
        color: var(--cc-text) !important;
        font-size: 1rem;
        font-weight: 800;
        margin-bottom: .35rem;
    }
    .h-muted { color: var(--cc-muted) !important; }
    .h-metric {
        display: flex; flex-direction: column; gap: .28rem;
        min-height: 112px; justify-content: space-between;
    }
    .h-metric .label { color:#8bdff0 !important; font-size:.78rem; font-weight:760; }
    .h-metric .value { color:#ffffff !important; font-size:1.85rem; font-weight:950; }
    .h-metric .hint { color:var(--cc-muted) !important; font-size:.76rem; }
    .h-grid {
        display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
        gap: 1rem;
    }
    .h-divider {
        height: 1px; background: rgba(137,220,255,.16);
        margin: 1rem 0;
    }
    .stButton > button {
        border-radius: 999px !important;
        border: 1px solid rgba(137,220,255,.22) !important;
        background:
            linear-gradient(135deg, rgba(12, 51, 84, .92), rgba(21, 73, 92, .70)) !important;
        color: var(--cc-text) !important;
        min-height: 2.55rem !important;
        box-shadow: 0 10px 26px rgba(0,0,0,.22), inset 0 1px 0 rgba(255,255,255,.07) !important;
        font-weight: 820 !important;
    }
    .stButton > button:hover {
        border-color: var(--cc-line-hot) !important;
        background:
            linear-gradient(135deg, rgba(19, 72, 110, .98), rgba(22, 100, 105, .78)) !important;
        color: #ffffff !important;
        transform: translateY(-1px);
        box-shadow: 0 0 0 4px rgba(34,211,238,.08), 0 16px 34px rgba(0,0,0,.28) !important;
    }
    .stTextArea textarea, .stTextInput input, .stNumberInput input,
    .stSelectbox > div > div, .stMultiSelect > div > div, .stDateInput input {
        background: rgba(4, 16, 31, .72) !important;
        border: 1px solid rgba(137,220,255,.20) !important;
        color: var(--cc-text) !important;
        border-radius: 16px !important;
        box-shadow: inset 0 1px 0 rgba(255,255,255,.05) !important;
    }
    .stTextArea textarea:focus, .stTextInput input:focus, .stNumberInput input:focus {
        border-color: rgba(34,211,238,.58) !important;
        box-shadow: 0 0 0 4px rgba(34,211,238,.10) !important;
    }
    .stExpander {
        background: rgba(8, 24, 42, .64) !important;
        border: 1px solid rgba(137,220,255,.16) !important;
        border-radius: 20px !important;
        box-shadow: 0 12px 32px rgba(0,0,0,.16) !important;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: .35rem;
        background: rgba(7, 20, 38, .62);
        border-radius: 999px;
        padding: .3rem;
        border: 1px solid rgba(137,220,255,.14);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 999px;
        color: var(--cc-muted);
        font-weight: 750;
    }
    .stTabs [aria-selected="true"] {
        background: rgba(34,211,238,.16);
        color: #dffcff !important;
        box-shadow: 0 8px 18px rgba(0,0,0,.14);
    }
    [data-testid="stChatMessage"] {
        background: transparent !important;
    }
    [data-testid="stChatMessage"] > div:first-child {
        border-radius: 22px !important;
        border: 1px solid rgba(137,220,255,.16) !important;
        background: rgba(8,24,42,.72) !important;
        box-shadow: 0 16px 38px rgba(0,0,0,.18) !important;
    }
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(12, 31, 54, .70), rgba(7, 20, 38, .52));
        border: 1px solid rgba(137,220,255,.14);
        border-radius: 18px;
        padding: .82rem .9rem;
    }
    .streamlit-expanderHeader, .stMarkdown, .stCaption, [data-testid="stDataFrame"] {
        color: var(--cc-text) !important;
    }
    @media (max-width: 720px) {
        .h-shell { border-radius: 24px; padding: .7rem; }
        .h-nav { border-radius: 18px; }
        .h-hero { border-radius: 24px; }
    }
</style>
"""


def apply_harmony_theme() -> None:
    st.markdown(HARMONY_CSS, unsafe_allow_html=True)


def open_shell() -> None:
    return None


def close_shell() -> None:
    return None
