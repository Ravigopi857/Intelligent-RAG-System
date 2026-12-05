"""
Enterprise SaaS CSS design system supporting Light and Dark themes,
consistent blue buttons, 3-dot popover menu styling, SaaS sidebar navigation,
accessible high-contrast controls, print rules, and responsive layout.
"""

import html
import streamlit as st


def _build_css(theme: str = "dark") -> str:
    if theme == "light":
        vars_block = """
        --bg-base:          #F4F7FB;
        --bg-surface:       #FFFFFF;
        --bg-elevated:      #F8FAFC;
        --bg-hover:         #EFF6FF;
        --bg-active-nav:    rgba(37, 99, 235, 0.10);
        --accent:           #2563EB;
        --accent-hover:     #1D4ED8;
        --accent-active:    #1E40AF;
        --accent-ring:      rgba(37, 99, 235, 0.18);
        --text-primary:     #0F172A;
        --text-secondary:   #334155;
        --text-muted:       #64748B;
        --border:           #E2E8F0;
        --border-strong:    #CBD5E1;
        --shadow-sm:        0 1px 3px rgba(15, 23, 42, 0.05);
        --shadow:           0 4px 16px rgba(15, 23, 42, 0.07);
        --shadow-pop:       0 12px 32px rgba(15, 23, 42, 0.12);
        --cite-header:      #1D4ED8;
        --cite-text:        #1E293B;
        --nav-icon-filter:  brightness(0) saturate(100%) invert(32%) sepia(14%) saturate(850%) hue-rotate(176deg) brightness(95%) contrast(90%);
        --nav-icon-active:  brightness(0) saturate(100%) invert(31%) sepia(93%) saturate(2634%) hue-rotate(215deg) brightness(95%) contrast(94%);
        """
    else:
        vars_block = """
        --bg-base:          #0B1120;
        --bg-surface:       #111827;
        --bg-elevated:      #1E293B;
        --bg-hover:         rgba(37, 99, 235, 0.14);
        --bg-active-nav:    rgba(59, 130, 246, 0.18);
        --accent:           #2563EB;
        --accent-hover:     #1D4ED8;
        --accent-active:    #1E40AF;
        --accent-ring:      rgba(59, 130, 246, 0.28);
        --text-primary:     #F8FAFC;
        --text-secondary:   #CBD5E1;
        --text-muted:       #94A3B8;
        --border:           #1F2937;
        --border-strong:    #334155;
        --shadow-sm:        0 1px 3px rgba(0, 0, 0, 0.25);
        --shadow:           0 6px 22px rgba(0, 0, 0, 0.36);
        --shadow-pop:       0 14px 36px rgba(0, 0, 0, 0.55);
        --cite-header:      #93C5FD;
        --cite-text:        #CBD5E1;
        --nav-icon-filter:  brightness(0) saturate(100%) invert(85%) sepia(10%) saturate(420%) hue-rotate(180deg) brightness(96%) contrast(90%);
        --nav-icon-active:  brightness(0) saturate(100%) invert(68%) sepia(60%) saturate(2000%) hue-rotate(196deg) brightness(102%) contrast(98%);
        """

    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {{
    {vars_block}
    --radius:       12px;
    --radius-md:    10px;
    --radius-sm:    8px;
}}

html, body, [class*="css"], .stApp {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
}}

/* ── Hide default Streamlit toolbar/deploy chrome, keep sidebar toggle visible ── */
#MainMenu,
[data-testid="stAppDeployButton"],
[data-testid="stDecoration"],
[data-testid="stStatusWidget"],
[data-testid="stToolbarActions"],
footer {{
    visibility: hidden !important;
    display: none !important;
}}

header[data-testid="stHeader"] {{
    background: transparent !important;
    height: 2.75rem !important;
}}

[data-testid="stSidebarCollapsedControl"] {{
    visibility: visible !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    background-color: var(--bg-surface) !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text-primary) !important;
    box-shadow: var(--shadow-sm) !important;
    margin: 0.45rem !important;
    transition: border-color 0.15s ease, background-color 0.15s ease !important;
}}

[data-testid="stSidebarCollapsedControl"]:hover {{
    border-color: var(--accent) !important;
    background-color: var(--bg-hover) !important;
}}

/* ── Base App & Main Layout ──────────────────────────────────── */
.stApp {{
    background-color: var(--bg-base) !important;
    color: var(--text-primary) !important;
}}

.main .block-container {{
    padding: 1.25rem 2.25rem 3.25rem 2.25rem !important;
    max-width: 1140px !important;
}}

/* ── Typography ──────────────────────────────────────────────── */
h1, h2, h3, h4, h5, h6 {{
    color: var(--text-primary) !important;
    font-weight: 600 !important;
    letter-spacing: -0.02em !important;
}}

p, li, span, label, div {{
    color: inherit;
}}

.stMarkdown p, .stMarkdown li, [data-testid="stCaptionContainer"] p {{
    color: var(--text-secondary) !important;
}}

.page-header {{
    margin-bottom: 1.15rem;
    padding-bottom: 0.9rem;
    border-bottom: 1px solid var(--border);
}}

.page-title {{
    font-size: 1.6rem;
    font-weight: 700;
    color: var(--text-primary);
    letter-spacing: -0.025em;
    margin: 0;
    line-height: 1.25;
}}

.page-subtitle {{
    font-size: 0.9rem;
    color: var(--text-muted);
    margin-top: 0.3rem;
}}

/* ── Hide auto-generated "Press Enter to submit" hint in forms ── */
[data-testid="InputInstructions"] {{
    display: none !important;
    visibility: hidden !important;
}}

/* ── Global Consistent Blue Buttons ──────────────────────────── */
.stButton > button,
.stFormSubmitButton > button,
.stDownloadButton > button,
.stButton > button[kind="secondary"],
.stButton > button[kind="primary"],
.stFormSubmitButton > button[kind="primary"],
.stFormSubmitButton > button[kind="secondary"] {{
    background-color: var(--accent) !important;
    color: #FFFFFF !important;
    border: 1px solid var(--accent) !important;
    border-radius: var(--radius-sm) !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
    min-height: 2.45rem !important;
    padding: 0.45rem 1.05rem !important;
    line-height: 1.2 !important;
    box-shadow: 0 1px 2px rgba(37, 99, 235, 0.22) !important;
    transition: background-color 0.16s ease, border-color 0.16s ease, box-shadow 0.16s ease, transform 0.12s ease !important;
}}

.stButton > button:hover,
.stFormSubmitButton > button:hover,
.stDownloadButton > button:hover,
.stButton > button[kind="secondary"]:hover {{
    background-color: var(--accent-hover) !important;
    border-color: var(--accent-hover) !important;
    color: #FFFFFF !important;
    box-shadow: 0 4px 12px rgba(37, 99, 235, 0.28) !important;
    transform: translateY(-1px) !important;
}}

.stButton > button:active,
.stFormSubmitButton > button:active,
.stDownloadButton > button:active {{
    background-color: var(--accent-active) !important;
    border-color: var(--accent-active) !important;
    transform: translateY(0) !important;
}}

.stButton > button:focus-visible,
.stFormSubmitButton > button:focus-visible {{
    outline: none !important;
    box-shadow: 0 0 0 3px var(--accent-ring) !important;
}}

.stButton > button p,
.stButton > button span,
.stButton > button div,
.stFormSubmitButton > button p,
.stFormSubmitButton > button span,
.stDownloadButton > button p,
.stDownloadButton > button span {{
    color: #FFFFFF !important;
    fill: #FFFFFF !important;
}}

/* ── Top-Right Clean Three-Dot Icon Trigger (no dropdown button look) ── */
[data-testid="stPopover"] {{
    display: flex !important;
    justify-content: flex-end !important;
}}

[data-testid="stPopover"] > button {{
    background: transparent !important;
    border: 1px solid transparent !important;
    box-shadow: none !important;
    color: var(--text-primary) !important;
    width: 36px !important;
    min-width: 36px !important;
    height: 36px !important;
    min-height: 36px !important;
    padding: 0 !important;
    border-radius: 999px !important;
    font-size: 1.3rem !important;
    font-weight: 700 !important;
    line-height: 1 !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    transition: background-color 0.15s ease, border-color 0.15s ease !important;
}}

[data-testid="stPopover"] > button:hover {{
    background-color: var(--bg-hover) !important;
    border-color: var(--border-strong) !important;
    color: var(--accent) !important;
}}

[data-testid="stPopover"] > button:focus-visible {{
    outline: none !important;
    box-shadow: 0 0 0 3px var(--accent-ring) !important;
}}

[data-testid="stPopover"] > button p,
[data-testid="stPopover"] > button span {{
    color: inherit !important;
    margin: 0 !important;
    line-height: 1 !important;
}}

/* Hide any dropdown chevron SVG inside the 3-dot trigger */
[data-testid="stPopover"] > button svg,
[data-testid="stPopover"] > button [data-baseweb="icon"] {{
    display: none !important;
}}

/* ── Top-Right 3-Dot Popover Card ────────────────────────────── */
[data-testid="stPopoverBody"] {{
    background-color: var(--bg-surface) !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: var(--radius) !important;
    box-shadow: var(--shadow-pop) !important;
    padding: 0.9rem 1rem !important;
    min-width: 240px !important;
    color: var(--text-primary) !important;
}}

.menu-section-title {{
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--text-muted) !important;
    margin: 0.15rem 0 0.45rem 0;
}}

.menu-divider {{
    border: none;
    border-top: 1px solid var(--border-strong);
    margin: 0.75rem 0;
}}

/* ── Premium SaaS Sidebar ────────────────────────────────────── */
[data-testid="stSidebar"] {{
    background-color: var(--bg-surface) !important;
    border-right: 1px solid var(--border-strong) !important;
}}

[data-testid="stSidebar"] > div:first-child {{
    background-color: var(--bg-surface) !important;
}}

[data-testid="stSidebar"] .block-container {{
    padding: 1.25rem 1rem 1.5rem 1rem !important;
}}

.brand-header {{
    display: flex;
    align-items: center;
    gap: 0.75rem;
    padding: 0.25rem 0.25rem 1rem 0.25rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 1rem;
}}

.brand-mark {{
    width: 36px;
    height: 36px;
    border-radius: 9px;
    background: var(--accent);
    color: #FFFFFF;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 700;
    font-size: 0.95rem;
    letter-spacing: -0.02em;
    flex-shrink: 0;
    box-shadow: 0 2px 8px rgba(37, 99, 235, 0.30);
}}

.brand-title {{
    font-size: 0.98rem;
    font-weight: 700;
    color: var(--text-primary);
    line-height: 1.2;
}}

.brand-subtitle {{
    font-size: 0.74rem;
    color: var(--text-muted);
    margin-top: 0.12rem;
}}

.user-card {{
    display: flex;
    align-items: center;
    gap: 0.7rem;
    background: var(--bg-elevated);
    border: 1px solid var(--border-strong);
    border-radius: var(--radius-md);
    padding: 0.75rem 0.85rem;
    margin-bottom: 1.1rem;
    box-shadow: var(--shadow-sm);
}}

.user-avatar {{
    width: 34px;
    height: 34px;
    border-radius: 50%;
    background: var(--bg-active-nav);
    border: 1px solid var(--accent);
    color: var(--accent);
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 700;
    font-size: 0.85rem;
    flex-shrink: 0;
}}

.user-meta {{
    min-width: 0;
    flex: 1;
}}

.user-name {{
    font-weight: 600;
    font-size: 0.88rem;
    color: var(--text-primary);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}}

.user-email {{
    font-size: 0.73rem;
    color: var(--text-muted);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    margin-bottom: 0.3rem;
}}

.sidebar-section-label {{
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: var(--text-muted);
    padding: 0 0.45rem;
    margin: 0.25rem 0 0.45rem 0;
}}

.sidebar-divider {{
    border: none;
    border-top: 1px solid var(--border);
    margin: 1rem 0;
}}

/* Sidebar Radio styled as SaaS nav list with crisp SVG icons */
[data-testid="stSidebar"] [data-testid="stRadio"] > label {{
    display: none !important;
}}

[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] {{
    gap: 0.28rem !important;
}}

[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"] {{
    width: 100% !important;
    margin: 0 !important;
    padding: 0.56rem 0.78rem !important;
    border-radius: var(--radius-sm) !important;
    border: 1px solid transparent !important;
    transition: background-color 0.15s ease, border-color 0.15s ease, color 0.15s ease !important;
    cursor: pointer !important;
    display: flex !important;
    align-items: center !important;
}}

/* Hide the default radio circle */
[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"] > div:first-child {{
    display: none !important;
}}

[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"] p {{
    color: var(--text-secondary) !important;
    font-size: 0.87rem !important;
    font-weight: 500 !important;
    margin: 0 !important;
    display: flex !important;
    align-items: center !important;
    gap: 0.62rem !important;
}}

[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:hover {{
    background-color: var(--bg-hover) !important;
    border-color: var(--border) !important;
}}

[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:hover p {{
    color: var(--text-primary) !important;
}}

[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) {{
    background-color: var(--bg-active-nav) !important;
    border-color: rgba(37, 99, 235, 0.35) !important;
    box-shadow: inset 3px 0 0 var(--accent) !important;
}}

[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) p {{
    color: var(--accent) !important;
    font-weight: 600 !important;
}}

/* Monochrome SVG icons prepended per nav item order */
[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"] p::before {{
    content: "";
    width: 16px;
    height: 16px;
    flex-shrink: 0;
    background-size: contain;
    background-repeat: no-repeat;
    background-position: center;
    filter: var(--nav-icon-filter);
}}

[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) p::before {{
    filter: var(--nav-icon-active);
}}

/* 1: Knowledge Assistant (message square) */
[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:nth-of-type(1) p::before {{
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' fill='none' viewBox='0 0 24 24' stroke='black' stroke-width='2'%3E%3Cpath stroke-linecap='round' stroke-linejoin='round' d='M8 10h8m-8 4h5m-7 6l-3 2V5a2 2 0 012-2h14a2 2 0 012 2v11a2 2 0 01-2 2H6z'/%3E%3C/svg%3E");
}}
/* 2: Knowledge Base (folder/documents) */
[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:nth-of-type(2) p::before {{
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' fill='none' viewBox='0 0 24 24' stroke='black' stroke-width='2'%3E%3Cpath stroke-linecap='round' stroke-linejoin='round' d='M4 19.5A2.5 2.5 0 016.5 17H20M6.5 2H20v20H6.5A2.5 2.5 0 014 19.5v-15A2.5 2.5 0 016.5 2z'/%3E%3C/svg%3E");
}}
/* 3: Chat History (clock) */
[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:nth-of-type(3) p::before {{
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' fill='none' viewBox='0 0 24 24' stroke='black' stroke-width='2'%3E%3Ccircle cx='12' cy='12' r='9'/%3E%3Cpath stroke-linecap='round' stroke-linejoin='round' d='M12 7v5l3 2'/%3E%3C/svg%3E");
}}
/* 4: Benchmark Leaderboard (bar chart) */
[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:nth-of-type(4) p::before {{
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' fill='none' viewBox='0 0 24 24' stroke='black' stroke-width='2'%3E%3Cpath stroke-linecap='round' stroke-linejoin='round' d='M18 20V10M12 20V4M6 20v-6'/%3E%3C/svg%3E");
}}
/* 5: Administration (shield) */
[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:nth-of-type(5) p::before {{
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' fill='none' viewBox='0 0 24 24' stroke='black' stroke-width='2'%3E%3Cpath stroke-linecap='round' stroke-linejoin='round' d='M12 3l7 3v6c0 5-3.5 8-7 9-3.5-1-7-4-7-9V6l7-3z'/%3E%3C/svg%3E");
}}

/* ── Inputs, Selectboxes & Forms ─────────────────────────────── */
.stTextInput label p,
.stSelectbox label p,
.stFileUploader label p,
.stSlider label p,
.stTextArea label p {{
    color: var(--text-secondary) !important;
    font-weight: 500 !important;
    font-size: 0.84rem !important;
}}

.stTextInput input,
.stTextArea textarea {{
    background-color: var(--bg-surface) !important;
    border: 1px solid var(--border-strong) !important;
    color: var(--text-primary) !important;
    border-radius: var(--radius-sm) !important;
    padding: 0.55rem 0.78rem !important;
    font-size: 0.9rem !important;
    transition: border-color 0.15s ease, box-shadow 0.15s ease !important;
}}

.stTextInput input::placeholder,
.stTextArea textarea::placeholder {{
    color: var(--text-muted) !important;
    opacity: 0.85 !important;
}}

.stTextInput input:focus,
.stTextArea textarea:focus {{
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px var(--accent-ring) !important;
}}

.stSelectbox [data-baseweb="select"] > div {{
    background-color: var(--bg-surface) !important;
    border: 1px solid var(--border-strong) !important;
    color: var(--text-primary) !important;
    border-radius: var(--radius-sm) !important;
}}

.stSelectbox [data-baseweb="select"] span,
.stSelectbox [data-baseweb="select"] div {{
    color: var(--text-primary) !important;
}}

[data-baseweb="menu"] {{
    background-color: var(--bg-surface) !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: var(--radius-sm) !important;
    box-shadow: var(--shadow-pop) !important;
}}

[data-baseweb="menu"] li {{
    color: var(--text-primary) !important;
}}

[data-baseweb="menu"] li:hover {{
    background-color: var(--bg-hover) !important;
}}

/* File uploader */
[data-testid="stFileUploaderDropzone"] {{
    background-color: var(--bg-surface) !important;
    border: 1.5px dashed var(--border-strong) !important;
    border-radius: var(--radius) !important;
    padding: 1.15rem !important;
    color: var(--text-secondary) !important;
}}

[data-testid="stFileUploaderDropzone"] button {{
    background-color: var(--accent) !important;
    color: #FFFFFF !important;
    border: 1px solid var(--accent) !important;
    border-radius: var(--radius-sm) !important;
}}

/* ── Tabs & Expanders ────────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {{
    gap: 0.4rem;
    border-bottom: 1px solid var(--border-strong);
    padding-bottom: 0.2rem;
}}

.stTabs [data-baseweb="tab"] {{
    color: var(--text-muted) !important;
    font-weight: 500 !important;
    border-radius: var(--radius-sm) var(--radius-sm) 0 0 !important;
    padding: 0.45rem 0.9rem !important;
}}

.stTabs [aria-selected="true"] {{
    color: var(--accent) !important;
    font-weight: 600 !important;
}}

.stTabs [data-baseweb="tab-highlight"] {{
    background-color: var(--accent) !important;
}}

[data-testid="stExpander"] {{
    background-color: var(--bg-surface) !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: var(--radius-md) !important;
    box-shadow: var(--shadow-sm) !important;
    margin-bottom: 0.65rem !important;
}}

[data-testid="stExpander"] summary {{
    color: var(--text-primary) !important;
    font-weight: 600 !important;
}}

[data-testid="stExpander"] summary p {{
    color: var(--text-primary) !important;
}}

/* ── Auth Shell ──────────────────────────────────────────────── */
.auth-hero {{
    text-align: center;
    margin: 2.25rem 0 1.4rem 0;
}}

.auth-logo {{
    width: 48px;
    height: 48px;
    margin: 0 auto 0.85rem auto;
    border-radius: 12px;
    background: var(--accent);
    color: #FFFFFF;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 700;
    font-size: 1.2rem;
    box-shadow: 0 6px 18px rgba(37, 99, 235, 0.30);
}}

.auth-title {{
    font-size: 1.75rem;
    font-weight: 700;
    color: var(--text-primary);
    letter-spacing: -0.025em;
    margin: 0;
}}

.auth-subtitle {{
    color: var(--text-muted);
    font-size: 0.92rem;
    margin-top: 0.35rem;
}}

/* ── Content Cards, Metrics & Citations ──────────────────────── */
.surface-card {{
    background: var(--bg-surface);
    border: 1px solid var(--border-strong);
    border-radius: var(--radius);
    padding: 1rem 1.2rem;
    box-shadow: var(--shadow-sm);
    margin-bottom: 0.75rem;
}}

.empty-state {{
    background: var(--bg-surface);
    border: 1px dashed var(--border-strong);
    border-radius: var(--radius);
    padding: 1.85rem 1.5rem;
    text-align: center;
    color: var(--text-muted);
    font-size: 0.92rem;
    margin: 0.75rem 0;
}}

.question-card {{
    background: var(--bg-elevated);
    border: 1px solid var(--border-strong);
    border-bottom: none;
    border-radius: var(--radius) var(--radius) 0 0;
    padding: 0.95rem 1.25rem;
    color: var(--text-primary) !important;
    font-weight: 600;
    font-size: 0.96rem;
}}

.answer-card {{
    background: var(--bg-surface);
    border: 1px solid var(--border-strong);
    border-left: 4px solid var(--accent);
    border-radius: 0 0 var(--radius) var(--radius);
    padding: 1.2rem 1.35rem;
    margin-bottom: 0.6rem;
    box-shadow: var(--shadow);
    color: var(--text-primary) !important;
    line-height: 1.65;
    font-size: 0.95rem;
}}

.answer-card-standalone {{
    background: var(--bg-surface);
    border: 1px solid var(--border-strong);
    border-left: 4px solid var(--accent);
    border-radius: var(--radius-md);
    padding: 1.1rem 1.3rem;
    margin: 0.5rem 0;
    color: var(--text-primary) !important;
    line-height: 1.62;
}}

.citation-box {{
    background: var(--bg-elevated);
    border: 1px solid var(--border-strong);
    border-radius: var(--radius-sm);
    padding: 0.85rem 1rem;
    margin: 0.45rem 0;
    font-size: 0.85rem;
}}

.citation-box .cite-header {{
    font-weight: 600;
    color: var(--cite-header);
    font-size: 0.82rem;
}}

.citation-box .cite-body {{
    margin-top: 0.42rem;
    color: var(--cite-text);
    font-size: 0.84rem;
    line-height: 1.5;
}}

.citation-box .cite-score {{
    float: right;
    color: var(--text-muted);
    font-size: 0.76rem;
    font-weight: 500;
}}

.doc-row-card {{
    background: var(--bg-surface);
    border: 1px solid var(--border-strong);
    border-radius: var(--radius-md);
    padding: 0.85rem 1.05rem;
    box-shadow: var(--shadow-sm);
}}

.doc-title {{
    font-weight: 600;
    font-size: 0.96rem;
    color: var(--text-primary);
}}

.doc-meta {{
    font-size: 0.78rem;
    color: var(--text-muted);
    margin-top: 0.2rem;
}}

[data-testid="stMetric"] {{
    background: var(--bg-surface) !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: var(--radius-md) !important;
    padding: 0.85rem 1rem !important;
    box-shadow: var(--shadow-sm) !important;
}}

[data-testid="stMetricLabel"] p {{
    color: var(--text-muted) !important;
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.04em !important;
}}

[data-testid="stMetricValue"] {{
    color: var(--text-primary) !important;
    font-weight: 700 !important;
}}

.badge {{
    display: inline-block;
    padding: 0.16rem 0.55rem;
    border-radius: 999px;
    font-size: 0.69rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    vertical-align: middle;
}}
.badge-admin   {{ background: rgba(239,68,68,0.14);  color: #EF4444; border: 1px solid rgba(239,68,68,0.35); }}
.badge-user    {{ background: rgba(37,99,235,0.14);  color: #3B82F6; border: 1px solid rgba(37,99,235,0.35); }}
.badge-viewer  {{ background: rgba(100,116,139,0.14); color: #64748B; border: 1px solid rgba(100,116,139,0.35); }}
.badge-shared  {{ background: rgba(16,185,129,0.14); color: #10B981; border: 1px solid rgba(16,185,129,0.35); }}
.badge-private {{ background: rgba(245,158,11,0.14); color: #D97706; border: 1px solid rgba(245,158,11,0.35); }}
.badge-rerank  {{ background: rgba(139,92,246,0.14); color: #8B5CF6; border: 1px solid rgba(139,92,246,0.35); }}

.latency-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 1.4rem;
    padding: 0.45rem 0 0.75rem 0;
    font-size: 0.8rem;
    color: var(--text-muted);
}}
.latency-row span {{
    font-weight: 600;
    color: var(--text-primary);
}}

/* ── Status & Tables ─────────────────────────────────────────── */
[data-testid="stStatusWidget"],
[data-testid="stExpander"] div[data-testid="stStatus"] {{
    border-radius: var(--radius-md) !important;
}}

[data-testid="stDataFrame"] {{
    border: 1px solid var(--border-strong) !important;
    border-radius: var(--radius-md) !important;
    overflow: hidden !important;
}}

/* ── Responsive Adjustments ──────────────────────────────────── */
@media (max-width: 768px) {{
    .main .block-container {{
        padding: 1rem 1rem 2.5rem 1rem !important;
    }}
    .page-title {{
        font-size: 1.35rem;
    }}
    .latency-row {{
        gap: 0.75rem;
    }}
}}

/* ── Print support ───────────────────────────────────────────── */
@media print {{
    [data-testid="stSidebar"],
    [data-testid="stSidebarCollapsedControl"],
    header[data-testid="stHeader"],
    [data-testid="stPopover"],
    .stButton,
    .stForm,
    .no-print {{
        display: none !important;
    }}
    .stApp, .answer-card, .question-card, .citation-box {{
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
    return f'<span class="badge {css}">{html.escape(role)}</span>'


def visibility_badge(vis: str) -> str:
    css = "badge-shared" if vis == "shared" else "badge-private"
    return f'<span class="badge {css}">{html.escape(vis)}</span>'
