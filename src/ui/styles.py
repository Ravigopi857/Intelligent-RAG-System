"""
Enterprise CSS design system supporting Dark and Light themes,
accessible high-contrast controls, print styling, and visible sidebar toggle.
"""

import streamlit as st


def _build_css(theme: str = "dark") -> str:
    if theme == "light":
        vars_block = """
        --bg-base:        #F8FAFC;
        --bg-surface:     #FFFFFF;
        --bg-elevated:    #F1F5F9;
        --accent:         #1D4ED8;
        --accent-hover:   #1E40AF;
        --text-primary:   #0F172A;
        --text-secondary: #334155;
        --text-muted:     #64748B;
        --border:         #CBD5E1;
        --shadow:         0 2px 10px rgba(15, 23, 42, 0.06);
        --sec-btn-bg:     #E2E8F0;
        --sec-btn-text:   #0F172A;
        --sec-btn-border: #94A3B8;
        --cite-header:    #1D4ED8;
        --cite-text:      #1E293B;
        """
    else:
        vars_block = """
        --bg-base:        #0B1120;
        --bg-surface:     #111827;
        --bg-elevated:    #1E293B;
        --accent:         #2563EB;
        --accent-hover:   #1D4ED8;
        --text-primary:   #F8FAFC;
        --text-secondary: #CBD5E1;
        --text-muted:     #94A3B8;
        --border:         #334155;
        --shadow:         0 4px 20px rgba(0, 0, 0, 0.35);
        --sec-btn-bg:     #1E293B;
        --sec-btn-text:   #F8FAFC;
        --sec-btn-border: #475569;
        --cite-header:    #93C5FD;
        --cite-text:      #CBD5E1;
        """

    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
}}

:root {{
    {vars_block}
    --radius:    10px;
    --radius-sm: 6px;
}}

/* ── Hide default Streamlit menu/deploy chrome, keep sidebar toggle visible ── */
#MainMenu,
[data-testid="stAppDeployButton"],
[data-testid="stDecoration"],
[data-testid="stStatusWidget"],
footer {{
    visibility: hidden !important;
    display: none !important;
}}

header[data-testid="stHeader"] {{
    background: transparent !important;
}}

[data-testid="stSidebarCollapsedControl"] {{
    visibility: visible !important;
    display: flex !important;
    background-color: var(--bg-elevated) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text-primary) !important;
    margin: 0.4rem !important;
}}

/* ── App background & container ──────────────────────────────── */
.stApp {{
    background-color: var(--bg-base) !important;
    color: var(--text-primary) !important;
}}

.main .block-container {{
    padding: 1.25rem 2.25rem 3rem 2.25rem !important;
    max-width: 1180px !important;
}}

/* ── Sidebar ─────────────────────────────────────────────────── */
[data-testid="stSidebar"] {{
    background-color: var(--bg-surface) !important;
    border-right: 1px solid var(--border) !important;
}}

[data-testid="stSidebar"] .block-container {{
    padding: 1.25rem 1rem !important;
}}

[data-testid="stSidebar"] [data-testid="stRadio"] label {{
    padding: 0.45rem 0.65rem !important;
    border-radius: var(--radius-sm) !important;
    transition: background-color 0.15s ease !important;
    color: var(--text-secondary) !important;
    font-weight: 500 !important;
}}

[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {{
    background-color: var(--bg-elevated) !important;
    color: var(--text-primary) !important;
}}

/* ── Typography ──────────────────────────────────────────────── */
h1, h2, h3, h4, h5, h6 {{
    color: var(--text-primary) !important;
    font-weight: 600 !important;
    letter-spacing: -0.015em !important;
}}

p, li, span, label {{
    color: var(--text-secondary) !important;
}}

/* ── Accessible High-Contrast Buttons ────────────────────────── */
.stButton > button,
.stFormSubmitButton > button {{
    background-color: var(--accent) !important;
    color: #FFFFFF !important;
    border: 1px solid var(--accent) !important;
    border-radius: var(--radius-sm) !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
    padding: 0.42rem 0.9rem !important;
}}

.stButton > button:hover,
.stFormSubmitButton > button:hover {{
    background-color: var(--accent-hover) !important;
    color: #FFFFFF !important;
}}

.stButton > button p,
.stButton > button span,
.stFormSubmitButton > button p,
.stFormSubmitButton > button span {{
    color: #FFFFFF !important;
}}

.stButton > button[kind="secondary"] {{
    background-color: var(--sec-btn-bg) !important;
    color: var(--sec-btn-text) !important;
    border: 1px solid var(--sec-btn-border) !important;
}}

.stButton > button[kind="secondary"] p,
.stButton > button[kind="secondary"] span {{
    color: var(--sec-btn-text) !important;
}}

/* ── Inputs ──────────────────────────────────────────────────── */
.stTextInput input,
.stTextArea textarea,
.stSelectbox [data-baseweb="select"] > div {{
    background-color: var(--bg-elevated) !important;
    border: 1px solid var(--border) !important;
    color: var(--text-primary) !important;
    border-radius: var(--radius-sm) !important;
}}

/* ── Cards ───────────────────────────────────────────────────── */
.brand-header {{
    padding: 0.25rem 0 0.85rem 0;
    border-bottom: 1px solid var(--border);
    margin-bottom: 0.9rem;
}}

.brand-title {{
    font-size: 1.05rem;
    font-weight: 700;
    color: var(--text-primary);
}}

.brand-subtitle {{
    font-size: 0.78rem;
    color: var(--text-muted);
    margin-top: 0.15rem;
}}

.user-card {{
    background: var(--bg-elevated);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 0.85rem 0.95rem;
    margin-bottom: 1rem;
}}

.question-card {{
    background: var(--bg-elevated);
    border: 1px solid var(--border);
    border-radius: var(--radius) var(--radius) 0 0;
    padding: 0.9rem 1.2rem;
    color: var(--text-primary) !important;
    font-weight: 500;
}}

.answer-card {{
    background: var(--bg-surface);
    border: 1px solid var(--border);
    border-left: 4px solid var(--accent);
    border-radius: 0 0 var(--radius) var(--radius);
    padding: 1.2rem 1.35rem;
    margin-bottom: 0.65rem;
    box-shadow: var(--shadow);
    color: var(--text-primary) !important;
    line-height: 1.6;
}}

.answer-card-standalone {{
    background: var(--bg-surface);
    border: 1px solid var(--border);
    border-left: 4px solid var(--accent);
    border-radius: var(--radius);
    padding: 1.15rem 1.35rem;
    margin: 0.5rem 0;
    color: var(--text-primary) !important;
    line-height: 1.6;
}}

.citation-box {{
    background: var(--bg-elevated);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    padding: 0.8rem 1rem;
    margin: 0.4rem 0;
    font-size: 0.85rem;
}}
.citation-box .cite-header {{
    font-weight: 600;
    color: var(--cite-header);
    font-size: 0.8rem;
}}
.citation-box .cite-body {{
    margin-top: 0.4rem;
    color: var(--cite-text);
    font-size: 0.84rem;
}}
.citation-box .cite-score {{
    float: right;
    color: var(--text-muted);
    font-size: 0.76rem;
}}

.badge {{
    display: inline-block;
    padding: 0.16rem 0.55rem;
    border-radius: 999px;
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}}
.badge-admin   {{ background: rgba(239,68,68,0.16);  color: #EF4444; border: 1px solid rgba(239,68,68,0.35); }}
.badge-user    {{ background: rgba(37,99,235,0.16);  color: #3B82F6; border: 1px solid rgba(37,99,235,0.35); }}
.badge-viewer  {{ background: rgba(100,116,139,0.16); color: #64748B; border: 1px solid rgba(100,116,139,0.35); }}
.badge-shared  {{ background: rgba(16,185,129,0.16); color: #10B981; border: 1px solid rgba(16,185,129,0.35); }}
.badge-private {{ background: rgba(245,158,11,0.16); color: #D97706; border: 1px solid rgba(245,158,11,0.35); }}
.badge-rerank  {{ background: rgba(139,92,246,0.16); color: #8B5CF6; border: 1px solid rgba(139,92,246,0.35); }}

.latency-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 1.4rem;
    padding: 0.45rem 0 0.7rem 0;
    font-size: 0.8rem;
    color: var(--text-muted);
}}
.latency-row span {{
    font-weight: 600;
    color: var(--text-primary);
}}

/* ── Print support ───────────────────────────────────────────── */
@media print {{
    [data-testid="stSidebar"],
    [data-testid="stSidebarCollapsedControl"],
    header[data-testid="stHeader"],
    .stButton,
    .stForm,
    .no-print {{
        display: none !important;
    }}
    .stApp, .answer-card, .question-card {{
        background: #FFFFFF !important;
        color: #000000 !important;
        box-shadow: none !important;
    }}
}}
</style>
"""


def inject_styles(theme: str = "dark") -> None:
    """Inject enterprise CSS for the active theme ('dark' or 'light')."""
    st.markdown(_build_css(theme), unsafe_allow_html=True)


def role_badge(role: str) -> str:
    css = {"Admin": "badge-admin", "User": "badge-user", "Viewer": "badge-viewer"}.get(role, "badge-viewer")
    return f'<span class="badge {css}">{role}</span>'


def visibility_badge(vis: str) -> str:
    css = "badge-shared" if vis == "shared" else "badge-private"
    return f'<span class="badge {css}">{vis}</span>'
