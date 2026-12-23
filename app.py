import json
import os
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

import streamlit as st
from deepface import DeepFace

# ============================================================
# FaceIQ | Facial Recognition & Expression Analysis
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
FACES_DIR = BASE_DIR / "known_faces"
DATABASE_DIR = BASE_DIR / "database"
USERS_FILE = DATABASE_DIR / "users.json"

FACES_DIR.mkdir(parents=True, exist_ok=True)
DATABASE_DIR.mkdir(parents=True, exist_ok=True)

if not USERS_FILE.exists():
    USERS_FILE.write_text("{}", encoding="utf-8")


def load_users():
    """Read both the original dictionary format and the newer list format."""
    try:
        data = json.loads(USERS_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}

    if isinstance(data, dict):
        return data
    if isinstance(data, list):
        converted = {}
        for user in data:
            if isinstance(user, dict) and user.get("user_id"):
                converted[user["user_id"]] = user
        return converted
    return {}


def save_users(users):
    """Keep the original FaceIQ database dictionary structure."""
    USERS_FILE.write_text(json.dumps(users, indent=4), encoding="utf-8")


def get_user_image(user_id):
    folder = FACES_DIR / user_id
    if not folder.exists():
        return None
    for file in folder.iterdir():
        if file.is_file() and file.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            return file
    return None


def temp_image(uploaded_image):
    suffix = Path(uploaded_image.name or "capture.jpg").suffix or ".jpg"
    handle = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    handle.write(uploaded_image.getvalue())
    handle.close()
    return handle.name


def remove_user(user_id):
    users = load_users()
    users.pop(user_id, None)
    save_users(users)
    folder = FACES_DIR / user_id
    if folder.exists():
        shutil.rmtree(folder)


# ----------------------------- Page configuration -----------------------------

st.set_page_config(
    page_title="FaceIQ | Facial Analysis",
    page_icon="F",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------- Styling (one stylesheet) -----------------------------
# Palette: deep teal #1F4A4F / teal #2B5E62 / soft teal #4C8A86 / sand #E8C9A0
#          cream #FBF8F3 / warm line #EADFD2 / warm grey text #6F675E

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
        color-scheme: light;
    }

    /* ---------- Page background ---------- */
    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    [data-testid="stMainBlockContainer"] {
        background: linear-gradient(180deg, #FBF8F3 0%, #F3EEE6 100%) !important;
        color: #33403F !important;
    }
    [data-testid="stHeader"] { background: transparent !important; }
    .block-container {
        max-width: 1280px;
        padding: 2.2rem 2.4rem 3rem 2.4rem;
        animation: pageIn 0.5s ease;
    }
    @keyframes pageIn {
        from { opacity: 0; transform: translateY(8px); }
        to   { opacity: 1; transform: none; }
    }

    /* ---------- Page headings ---------- */
    .eyebrow {
        display: inline-block;
        background: #E6EFE8;
        border: 1px solid #CFE0D6;
        color: #2E6B62 !important;
        border-radius: 999px;
        padding: 0.34rem 0.8rem;
        margin: 0 0 0.75rem 0;
        font-size: 0.7rem;
        line-height: 1.25;
        letter-spacing: 1.1px;
        font-weight: 800;
    }
    .page-title {
        font-family: 'Manrope', sans-serif;
        color: #1F4A4F;
        font-size: 2.2rem;
        line-height: 1.2;
        font-weight: 800;
        letter-spacing: -0.7px;
        margin: 0 0 0.35rem 0;
    }
    .page-subtitle {
        color: #6F675E;
        font-size: 1.02rem;
        line-height: 1.55;
        margin: 0 0 1.6rem 0;
    }
    .section-title {
        font-family: 'Manrope', sans-serif;
        color: #1F4A4F;
        font-size: 1.15rem;
        font-weight: 800;
        margin: 1.6rem 0 0.9rem;
    }

    /* ---------- Hero banner (flex layout: text and drawing can never overlap) ---------- */
    .hero {
        position: relative;
        overflow: hidden;
        display: flex;
        align-items: center;
        gap: 2rem;
        background: linear-gradient(120deg, #2B5E62 0%, #4C8A86 100%);
        border-radius: 24px;
        padding: 2.4rem 2.5rem;
        margin: 0.2rem 0 1.6rem;
    }
    .hero:after {
        content: "";
        position: absolute;
        width: 230px; height: 230px;
        border: 1px solid rgba(255,255,255,0.12);
        border-radius: 50%;
        right: -65px; top: -95px;
        box-shadow: 0 0 0 28px rgba(255,255,255,0.035),
                    0 0 0 58px rgba(255,255,255,0.025);
        pointer-events: none;
    }
    .hero-text { flex: 1 1 auto; min-width: 0; position: relative; z-index: 1; }
    .hero-kicker {
        color: #E8C9A0 !important;
        letter-spacing: 1.4px;
        font-size: 0.72rem;
        font-weight: 700;
        margin-bottom: 0.7rem;
    }
    .hero-title {
        color: #FFFFFF;
        font-family: 'Manrope', sans-serif;
        font-size: 1.95rem;
        line-height: 1.25;
        font-weight: 800;
        letter-spacing: -0.6px;
        margin-bottom: 0.7rem;
    }
    .hero-copy {
        color: #EAF2F0;
        font-size: 1rem;
        line-height: 1.65;
        margin: 0;
    }
    .hero-art {
        flex: 0 0 210px;
        width: 210px;
        padding: 0.8rem 0.9rem 0.9rem;
        background: rgba(255, 255, 255, 0.08);
        border: 1px solid rgba(255, 255, 255, 0.2);
        border-radius: 22px;
        text-align: center;
        position: relative;
        z-index: 1;
    }
    .hero-art svg { width: 100%; height: auto; display: block; }
    .art-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        margin-top: 0.35rem;
        padding: 0.34rem 0.85rem;
        background: rgba(255, 255, 255, 0.14);
        border-radius: 999px;
        color: #FFFFFF;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.3px;
    }
    .art-pill-dot {
        width: 8px; height: 8px; border-radius: 50%;
        background: #E8C9A0;
        box-shadow: 0 0 0 3px rgba(232, 201, 160, 0.25);
    }
    .scan-line { animation: scanDown 4.5s ease-in-out infinite; }
    @keyframes scanDown {
        0%   { transform: translateY(0);    opacity: 0; }
        15%  { opacity: 0.9; }
        85%  { opacity: 0.9; }
        100% { transform: translateY(76px); opacity: 0; }
    }
    @media (max-width: 900px) {
        .hero-art { display: none; }
        .hero { padding: 1.8rem 1.5rem; }
        .hero-title { font-size: 1.6rem; }
    }

    /* ---------- Cards ---------- */
    .stat-card, .feature-card, .panel,
    [data-testid="stForm"] {
        background: #FFFFFF !important;
        border: 1px solid #EADFD2 !important;
        border-radius: 20px !important;
        box-shadow: 0 6px 22px rgba(70, 55, 35, 0.06) !important;
    }
    .stat-card { padding: 1.2rem 1.35rem; min-height: 120px; }
    .feature-card { padding: 1.35rem; min-height: 150px; margin-bottom: 0.7rem; }
    .panel { padding: 1.3rem; margin-bottom: 1rem; }
    [data-testid="stForm"] { padding: 1.2rem !important; }
    .stat-card, .feature-card, .panel {
        transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
    }
    .stat-card:hover, .feature-card:hover, .panel:hover {
        transform: translateY(-3px);
        border-color: #BBD6CB !important;
        box-shadow: 0 12px 28px rgba(46, 107, 98, 0.12) !important;
    }
    .stat-top {
        color: #6F675E; font-size: 0.78rem; font-weight: 600;
        letter-spacing: 0.6px; margin-bottom: 0.55rem;
    }
    .stat-number {
        color: #1F4A4F; font-family: 'Manrope', sans-serif;
        font-size: 2.1rem; font-weight: 800; line-height: 1.1;
    }
    .stat-note { color: #8A8176; font-size: 0.8rem; margin-top: 0.4rem; }
    .feature-number {
        color: #4C8A86; font-size: 0.72rem; font-weight: 800;
        letter-spacing: 1px; margin-bottom: 0.55rem;
    }
    .feature-title, .panel-heading {
        color: #1F4A4F; font-family: 'Manrope', sans-serif;
        font-size: 1.08rem; font-weight: 800; margin-bottom: 0.4rem;
    }
    .feature-copy, .panel-copy {
        color: #6F675E; font-size: 0.93rem; line-height: 1.65;
    }
    .info-strip {
        background: #EAF1EC; border: 1px solid #D5E3DA;
        border-radius: 14px; padding: 1rem 1.15rem;
        color: #3D6669; font-size: 0.88rem; line-height: 1.6;
        margin-top: 0.8rem;
    }
    .small-muted { color: #6F675E; font-size: 0.8rem; }

    /* ---------- Form controls ---------- */
    [data-testid="stWidgetLabel"] p,
    [data-testid="stWidgetLabel"] label,
    [data-testid="stCheckbox"] label p {
        color: #34495B !important;
        font-weight: 600 !important;
        opacity: 1 !important;
    }
    [data-testid="stTextInput"] [data-baseweb="input"],
    [data-testid="stTextInput"] [data-baseweb="base-input"],
    [data-testid="stTextArea"] [data-baseweb="textarea"],
    [data-testid="stSelectbox"] div[data-baseweb="select"] > div {
        background: #FFFEFC !important;
        border: 1px solid #DCCFC0 !important;
        border-radius: 14px !important;
        overflow: hidden;
    }
    [data-testid="stTextInput"] input,
    [data-testid="stTextArea"] textarea {
        background: transparent !important;
        color: #33403F !important;
        border: none !important;
        box-shadow: none !important;
        min-height: 2.7rem;
    }
    [data-testid="stTextInput"] [data-baseweb="input"]:focus-within,
    [data-testid="stTextArea"] [data-baseweb="textarea"]:focus-within {
        border-color: #4C8A86 !important;
        box-shadow: 0 0 0 3px rgba(76, 138, 134, 0.18) !important;
    }
    [data-testid="stTextInput"] input::placeholder,
    [data-testid="stTextArea"] textarea::placeholder {
        color: #9A9184 !important;
        opacity: 1 !important;
    }
    [data-testid="stCameraInput"],
    [data-testid="stFileUploader"] {
        background: #FFFFFF !important;
        border: 1px solid #EADFD2 !important;
        border-radius: 14px !important;
        padding: 0.6rem !important;
    }
    [data-testid="stAlert"] { border-radius: 14px !important; }

    /* ---------- Buttons (main area) ---------- */
    [data-testid="stMain"] button[kind="primary"],
    [data-testid="stMain"] button[kind="secondary"],
    [data-testid="stMain"] button[kind="primaryFormSubmit"],
    [data-testid="stMain"] button[kind="secondaryFormSubmit"],
    [data-testid="stMain"] button[data-testid="stBaseButton-primary"],
    [data-testid="stMain"] button[data-testid="stBaseButton-secondary"],
    [data-testid="stMain"] button[data-testid="stBaseButton-primaryFormSubmit"],
    [data-testid="stMain"] button[data-testid="stBaseButton-secondaryFormSubmit"] {
        background: #2B5E62 !important;
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
        border: 1px solid #2B5E62 !important;
        border-radius: 12px !important;
        min-height: 2.7rem !important;
        font-weight: 700 !important;
        box-shadow: none !important;
        transition: background 0.2s ease, transform 0.2s ease;
    }
    [data-testid="stMain"] button[kind="primary"] *,
    [data-testid="stMain"] button[kind="secondary"] *,
    [data-testid="stMain"] button[kind="primaryFormSubmit"] *,
    [data-testid="stMain"] button[kind="secondaryFormSubmit"] * {
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
    }
    [data-testid="stMain"] button[kind="primary"]:hover,
    [data-testid="stMain"] button[kind="secondary"]:hover,
    [data-testid="stMain"] button[kind="primaryFormSubmit"]:hover,
    [data-testid="stMain"] button[kind="secondaryFormSubmit"]:hover {
        background: #3A7479 !important;
        border-color: #3A7479 !important;
        transform: translateY(-1px);
    }

    /* ---------- Sidebar ---------- */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1F4A4F 0%, #2B5E62 100%) !important;
        border-right: none !important;
    }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.4rem; }
    [data-testid="stSidebar"] * { color: #EAF1F0; }
    .brand-wrap { padding: 0.2rem 0.65rem 1.35rem 0.65rem; }
    .brand-mark {
        width: 42px; height: 42px; border-radius: 12px;
        display: inline-flex; align-items: center; justify-content: center;
        background: #E8C9A0; color: #1F4A4F !important;
        font-family: 'Manrope', sans-serif;
        font-size: 1.25rem; font-weight: 800; margin-right: 10px;
        vertical-align: middle;
    }
    .brand-name {
        display: inline-block; vertical-align: middle;
        font-family: 'Manrope', sans-serif; color: #FFFFFF !important;
        font-size: 1.45rem; font-weight: 800; letter-spacing: -0.6px;
    }
    .brand-caption {
        margin: 8px 0 0 2px; color: #B9CFCB !important;
        font-size: 0.72rem; letter-spacing: 0.7px;
    }
    .sidebar-label {
        color: #A9C2BE !important; font-size: 0.68rem; font-weight: 700;
        letter-spacing: 1.3px; padding: 0.9rem 0.7rem 0.85rem; line-height: 1.4;
    }
    [data-testid="stSidebar"] [role="radiogroup"] { gap: 0.3rem; }
    [data-testid="stSidebar"] [role="radiogroup"] label {
        display: flex !important;
        align-items: center !important;
        width: 100% !important;
        padding: 0.8rem 1rem !important;
        border-radius: 14px;
        border: 1px solid transparent;
        background: transparent;
        transition: background 0.2s ease;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label * {
        color: #EAF1F0 !important;
        font-weight: 600 !important;
        font-size: 0.97rem !important;
        opacity: 1 !important;
        visibility: visible !important;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label:hover {
        background: rgba(255, 255, 255, 0.10);
    }
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
        background: rgba(255, 255, 255, 0.18);
        border-color: rgba(255, 255, 255, 0.28);
    }
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) * {
        color: #FFFFFF !important;
    }
    /* Hide the round radio dots: only the highlighted name shows */
    [data-testid="stSidebar"] [role="radiogroup"] label > :first-child:not([data-testid="stMarkdownContainer"]) {
        display: none !important;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label > span:first-child,
    [data-testid="stSidebar"] [role="radiogroup"] label > div:first-child:not(:has(p)) {
        display: none !important;
    }
    .sidebar-bottom {
        margin: 2rem 0.6rem 0;
        padding: 0.95rem;
        border: 1px solid rgba(255, 255, 255, 0.18);
        border-radius: 14px;
        background: rgba(255, 255, 255, 0.08);
        color: #D3E2DF; font-size: 0.8rem; line-height: 1.55;
    }
    .sidebar-bottom strong { color: #FFFFFF; }

    /* Sidebar open / close buttons: clear and easy to find */
    [data-testid="stSidebarCollapseButton"] button,
    [data-testid="stExpandSidebarButton"],
    [data-testid="stSidebarCollapsedControl"] button {
        background: #2B5E62 !important;
        border-radius: 10px !important;
        padding: 0.5rem 0.7rem !important;
        opacity: 1 !important;
        visibility: visible !important;
        box-shadow: 0 3px 10px rgba(31, 74, 79, 0.25) !important;
    }
    [data-testid="stSidebarCollapseButton"] button *,
    [data-testid="stExpandSidebarButton"] *,
    [data-testid="stSidebarCollapsedControl"] button * {
        color: #FFFFFF !important;
        fill: #FFFFFF !important;
        opacity: 1 !important;
    }
    [data-testid="stExpandSidebarButton"],
    [data-testid="stSidebarCollapsedControl"] button { margin: 0.6rem !important; }

    /* ---------- Sidebar menu buttons (no dots) ---------- */
    [data-testid="stSidebar"] [class*="st-key-nav_"] button {
        width: 100%;
        justify-content: flex-start !important;
        background: transparent !important;
        border: 1px solid transparent !important;
        border-radius: 14px !important;
        padding: 0.55rem 1rem !important;
        min-height: 2.7rem !important;
        box-shadow: none !important;
        transition: background 0.2s ease;
    }
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
        gap: 0.35rem !important;
    }
    [data-testid="stSidebar"] [class*="st-key-nav_"] button * {
        color: #EAF1F0 !important;
        -webkit-text-fill-color: #EAF1F0 !important;
        font-weight: 600 !important;
        font-size: 0.97rem !important;
        text-align: left !important;
        justify-content: flex-start !important;
    }
    [data-testid="stSidebar"] [class*="st-key-nav_"] [data-testid="stMarkdownContainer"] {
        width: 100%;
        text-align: left;
    }
    [data-testid="stSidebar"] [class*="st-key-nav_"] button:hover {
        background: rgba(255, 255, 255, 0.10) !important;
    }
    [data-testid="stSidebar"] [class*="st-key-nav_"] button[kind="primary"] {
        background: rgba(255, 255, 255, 0.18) !important;
        border-color: rgba(255, 255, 255, 0.28) !important;
    }
    [data-testid="stSidebar"] [class*="st-key-nav_"] button[kind="primary"] * {
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
    }

    /* ---------- Hide Deploy button and the three-dots menu ---------- */
    [data-testid="stAppDeployButton"],
    [data-testid="stMainMenu"],
    [data-testid="stToolbarActions"],
    .stDeployButton,
    #MainMenu { display: none !important; }

    /* ---------- User record cards ---------- */
    [class*="st-key-record_"] {
        background: #FFFFFF;
        border: 1px solid #EADFD2;
        border-radius: 20px;
        box-shadow: 0 6px 22px rgba(70, 55, 35, 0.06);
        padding: 1rem 1.25rem;
        margin-bottom: 0.9rem;
    }

    /* ---------- Delete buttons: soft red so they look different ---------- */
    [data-testid="stMain"] [class*="st-key-delete_"] button[kind] {
        background: #FFF1EE !important;
        border: 1px solid #F0C9C0 !important;
    }
    [data-testid="stMain"] [class*="st-key-delete_"] button[kind] * {
        color: #B4432F !important;
        -webkit-text-fill-color: #B4432F !important;
    }
    [data-testid="stMain"] [class*="st-key-delete_"] button[kind]:hover {
        background: #FADBD3 !important;
        border-color: #E7B1A5 !important;
    }
    [data-testid="stMain"] [class*="st-key-yes_"] button[kind] {
        background: #B4432F !important;
        border: 1px solid #B4432F !important;
    }
    [data-testid="stMain"] [class*="st-key-yes_"] button[kind]:hover {
        background: #9B3624 !important;
        border-color: #9B3624 !important;
    }
    [data-testid="stMain"] [class*="st-key-no_"] button[kind] {
        background: #FFFFFF !important;
        border: 1px solid #CFE0D6 !important;
    }
    [data-testid="stMain"] [class*="st-key-no_"] button[kind] * {
        color: #2B5E62 !important;
        -webkit-text-fill-color: #2B5E62 !important;
    }

    /* ---------- Menu: hide the round radio dots ---------- */
    [data-testid="stSidebar"] [role="radiogroup"] label > div:not([data-testid="stMarkdownContainer"]):not(:has([data-testid="stMarkdownContainer"])) {
        display: none !important;
    }

    @media (max-width: 800px) {
        .block-container { padding-left: 1rem; padding-right: 1rem; }
        .page-title { font-size: 1.7rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Calm face-in-scan-frame drawing shown on the right of the Overview banner
HERO_ART = (
    '<div class="hero-art"><svg viewBox="0 0 200 170" xmlns="http://www.w3.org/2000/svg">'
    '<circle cx="100" cy="82" r="68" fill="none" stroke="#FFFFFF" stroke-opacity="0.26" '
    'stroke-width="1.5" stroke-dasharray="2 6" stroke-linecap="round"/>'
    # soft neck and shoulders so it reads as a person
    '<path d="M87 112 V128 C62 132 38 142 32 170 H168 C162 142 138 132 113 128 V112 Z" '
    'fill="#FFFFFF" fill-opacity="0.08"/>'
    # scan frame corners
    '<g fill="none" stroke="#FFFFFF" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" opacity="0.9">'
    '<path d="M36 40 V22 H54"/><path d="M146 22 H164 V40"/>'
    '<path d="M164 112 V130 H146"/><path d="M54 130 H36 V112"/></g>'
    # head and ears
    '<path d="M100 36 C122 36 132 54 132 76 C132 100 120 118 100 118 '
    'C80 118 68 100 68 76 C68 54 78 36 100 36 Z" fill="#FFFFFF" fill-opacity="0.07" '
    'stroke="#FFFFFF" stroke-width="2" stroke-linejoin="round"/>'
    '<g fill="none" stroke="#FFFFFF" stroke-opacity="0.45" stroke-width="1.8" stroke-linecap="round">'
    '<path d="M68 72 C61 70 61 88 69 90"/><path d="M132 72 C139 70 139 88 131 90"/></g>'
    # brows, closed eyes, nose, smile
    '<g fill="none" stroke="#FFFFFF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M79 65 Q87 60 95 63" stroke-opacity="0.7"/><path d="M105 63 Q113 60 121 65" stroke-opacity="0.7"/>'
    '<path d="M81 77 Q87 82 93 77"/><path d="M107 77 Q113 82 119 77"/>'
    '<path d="M100 80 Q98 89 96 91 Q100 93 104 91" stroke-opacity="0.6" stroke-width="1.6"/>'
    '<path d="M89 101 Q100 109 111 101"/></g>'
    # slow scan line
    '<g class="scan-line"><line x1="30" x2="170" y1="40" y2="40" stroke="#E8C9A0" '
    'stroke-width="2.2" stroke-linecap="round"/></g>'
    '</svg><div class="art-pill"><span class="art-pill-dot"></span>Expression: Calm</div></div>'
)


def page_heading(kicker, title, subtitle):
    st.markdown(
        f'<div class="eyebrow">{kicker}</div>'
        f'<div class="page-title">{title}</div>'
        f'<div class="page-subtitle">{subtitle}</div>',
        unsafe_allow_html=True,
    )


users = load_users()
user_count = len(users)

with st.sidebar:
    st.markdown(
        '<div class="brand-wrap">'
        '<span class="brand-mark">F</span><span class="brand-name">FaceIQ</span>'
        '<div class="brand-caption">FACIAL RECOGNITION & ANALYSIS</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="sidebar-label">WORKSPACE</div>', unsafe_allow_html=True)
    NAV_PAGES = ["Overview", "Register a person", "Recognise a face", "User records", "About FaceIQ"]
    if "page" not in st.session_state:
        st.session_state["page"] = "Overview"

    def go_to_page(name):
        st.session_state["page"] = name

    for index, name in enumerate(NAV_PAGES):
        st.button(
            name,
            key=f"nav_{index}",
            on_click=go_to_page,
            args=(name,),
            type="primary" if st.session_state["page"] == name else "secondary",
            use_container_width=True,
        )
    page = st.session_state["page"]
    st.markdown(
        '<div class="sidebar-bottom"><strong>Academic project</strong><br>'
        'A demonstration of computer vision, facial recognition and expression analysis.</div>',
        unsafe_allow_html=True,
    )


# ============================================================
# OVERVIEW
# ============================================================

if page == "Overview":
    page_heading(
        "FACEIQ WORKSPACE",
        "Overview",
        "Your facial analysis workspace at a glance.",
    )

    st.markdown(
        '<div class="hero">'
        '<div class="hero-text">'
        '<div class="hero-kicker">FACIAL ANALYSIS PLATFORM</div>'
        '<div class="hero-title">Understand the face. Explore the technology.</div>'
        '<div class="hero-copy">FaceIQ brings facial recognition and facial expression '
        'analysis together in one simple workspace. Register participants, compare '
        'captured faces and review model predictions.</div>'
        '</div>'
        + HERO_ART +
        '</div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            f'<div class="stat-card"><div class="stat-top">REGISTERED PEOPLE</div>'
            f'<div class="stat-number">{user_count:02d}</div>'
            '<div class="stat-note">Saved in your local database</div></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            '<div class="stat-card"><div class="stat-top">FACE RECOGNITION</div>'
            '<div class="stat-number">Active</div>'
            '<div class="stat-note">DeepFace recognition engine</div></div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            '<div class="stat-card"><div class="stat-top">EXPRESSION ANALYSIS</div>'
            '<div class="stat-number">Active</div>'
            '<div class="stat-note">Facial expression estimation</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-title">Explore FaceIQ</div>', unsafe_allow_html=True)
    left, right = st.columns(2)
    with left:
        st.markdown(
            '<div class="feature-card"><div class="feature-number">01 / REGISTRATION</div>'
            '<div class="feature-title">Build your face database</div>'
            '<div class="feature-copy">Register a participant with their name, unique ID, '
            'consent confirmation and a clear face image.</div></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="feature-card"><div class="feature-number">02 / RECORDS</div>'
            '<div class="feature-title">Manage registered people</div>'
            '<div class="feature-copy">Review saved participant records and remove records '
            'and associated face images when needed.</div></div>',
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            '<div class="feature-card"><div class="feature-number">03 / RECOGNITION</div>'
            '<div class="feature-title">Identify a registered face</div>'
            '<div class="feature-copy">Compare a captured image with the local database '
            'and return a matching identity or Unknown Person.</div></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="feature-card"><div class="feature-number">04 / ANALYSIS</div>'
            '<div class="feature-title">Estimate facial expression</div>'
            '<div class="feature-copy">Run the expression model and view its predicted '
            'expression and confidence score.</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="info-strip"><strong>Privacy & responsible use</strong><br>'
        'Face images are biometric information. Only register people who have given '
        'informed permission. Expression predictions are model estimates and do not '
        'reveal a person’s true internal feelings.</div>',
        unsafe_allow_html=True,
    )


# ============================================================
# REGISTER
# ============================================================

elif page == "Register a person":
    page_heading(
        "PARTICIPANT MANAGEMENT",
        "Register a person",
        "Add a participant to the FaceIQ database with their permission.",
    )

    left, right = st.columns([1.15, 0.85], gap="large")
    with left:
        st.markdown(
            '<div class="panel"><div class="panel-heading">Participant details</div>'
            '<div class="panel-copy">Complete the details below, capture a face image and confirm consent.</div></div>',
            unsafe_allow_html=True,
        )
        with st.form("registration_form", clear_on_submit=False):
            full_name = st.text_input("Full name", placeholder="Enter the participant's full name")
            user_id = st.text_input("Unique user ID", placeholder="Example: LIV003")
            st.markdown("**Face photograph**")
            photo = st.camera_input("Capture a clear, front-facing image")
            consent = st.checkbox(
                "I confirm that this person has given informed permission for "
                "their face image to be stored and used in this academic project."
            )
            submitted = st.form_submit_button("Save registration", use_container_width=True)

        if submitted:
            latest_users = load_users()
            clean_id = user_id.strip().upper()
            if not full_name.strip() or not clean_id:
                st.error("Enter the participant's full name and a unique user ID.")
            elif not consent:
                st.error("Consent must be confirmed before registration.")
            elif photo is None:
                st.error("Capture a face photograph before saving.")
            elif clean_id in latest_users:
                st.error("That user ID is already in use. Choose a different ID.")
            else:
                participant_folder = FACES_DIR / clean_id
                if participant_folder.exists():
                    # Leftover folder from an unfinished registration: clear it first
                    shutil.rmtree(participant_folder, ignore_errors=True)
                participant_folder.mkdir(parents=True, exist_ok=True)
                image_path = participant_folder / "photo.jpg"
                image_path.write_bytes(photo.getvalue())

                latest_users[clean_id] = {
                    "full_name": full_name.strip(),
                    "user_id": clean_id,
                    "consent": True,
                    "registration_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "image_path": str(image_path.relative_to(BASE_DIR)),
                }
                save_users(latest_users)
                st.success(f"{full_name.strip()} has been registered successfully.")
                st.rerun()

    with right:
        st.markdown(
            '<div class="panel"><div class="panel-heading">Before you register</div>'
            '<div class="panel-copy">For a reliable reference image:</div>'
            '<ul class="panel-copy"><li>Use a clear, well-lit image.</li>'
            '<li>Ask the participant to face the camera.</li>'
            '<li>Keep only one face in the frame.</li>'
            '<li>Obtain permission before saving the image.</li></ul></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="info-strip"><strong>Data storage</strong><br>'
            'Participant details are stored in database/users.json. Face images are '
            'stored in the matching folder inside known_faces.</div>',
            unsafe_allow_html=True,
        )


# ============================================================
# RECOGNITION
# ============================================================

elif page == "Recognise a face":
    page_heading(
        "ANALYSIS WORKSPACE",
        "Recognise a face",
        "Compare a captured face with registered participants and analyse its visible expression.",
    )

    left, right = st.columns([1, 1], gap="large")
    with left:
        st.markdown('<div class="panel-heading">Capture image</div>', unsafe_allow_html=True)
        captured = st.camera_input("Take a photo for analysis")
    with right:
        st.markdown('<div class="panel-heading">How it works</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="panel-copy">FaceIQ performs two separate tasks:</div>'
            '<div class="panel"><strong>01 · Face recognition</strong><br>'
            '<span class="panel-copy">Compares the captured face with registered face images.</span></div>'
            '<div class="panel"><strong>02 · Expression analysis</strong><br>'
            '<span class="panel-copy">Estimates the facial expression visible in the image.</span></div>',
            unsafe_allow_html=True,
        )

    if captured is not None:
        st.image(captured, caption="Captured image", width=300)
        if st.button("Run face analysis", type="primary"):
            current_users = load_users()
            if not current_users:
                st.warning("The database is empty. Register a participant first.")
            elif not any(get_user_image(uid) for uid in current_users):
                st.warning("No registered face photographs were found in known_faces.")
            else:
                image_path = None
                try:
                    image_path = temp_image(captured)

                    st.markdown('<div class="section-title">Analysis results</div>', unsafe_allow_html=True)
                    with st.spinner("Comparing face with the registered database..."):
                        matches = DeepFace.find(
                            img_path=image_path,
                            db_path=str(FACES_DIR),
                            model_name="VGG-Face",
                            enforce_detection=True,
                            silent=True,
                        )

                    matched_user = None
                    if matches and not matches[0].empty:
                        identity_path = str(matches[0].iloc[0].get("identity", ""))
                        matched_folder = Path(identity_path).parent.name
                        matched_user = current_users.get(matched_folder)

                    result_col1, result_col2 = st.columns(2)
                    with result_col1:
                        st.markdown('<div class="panel-heading">Identity result</div>', unsafe_allow_html=True)
                        if matched_user:
                            st.success("Registered person recognised")
                            st.write(f"**Name:** {matched_user.get('full_name', 'Not available')}")
                            st.write(f"**User ID:** {matched_user.get('user_id', 'Not available')}")
                        else:
                            st.warning("Unknown Person")
                            st.caption("No registered identity match was returned.")

                    with result_col2:
                        st.markdown('<div class="panel-heading">Expression result</div>', unsafe_allow_html=True)
                        with st.spinner("Estimating visible facial expression..."):
                            analysis = DeepFace.analyze(
                                img_path=image_path,
                                actions=["emotion"],
                                enforce_detection=True,
                                silent=True,
                            )
                        result = analysis[0] if isinstance(analysis, list) else analysis
                        emotion_scores = result.get("emotion", {})
                        dominant = result.get("dominant_emotion", "Not available")
                        confidence = emotion_scores.get(dominant)
                        st.success(f"Estimated expression: {str(dominant).title()}")
                        if confidence is not None:
                            st.metric("Model score", f"{float(confidence):.1f}%")

                    st.markdown(
                        '<div class="info-strip">Expression analysis estimates visible facial '
                        'patterns. It cannot determine a person’s actual emotional state.</div>',
                        unsafe_allow_html=True,
                    )
                except Exception as error:
                    st.error("Face analysis could not be completed.")
                    st.caption(f"Technical detail: {error}")
                finally:
                    if image_path and os.path.exists(image_path):
                        os.remove(image_path)


# ============================================================
# USER RECORDS
# ============================================================

elif page == "User records":
    page_heading(
        "PARTICIPANT MANAGEMENT",
        "User records",
        "Review the people currently registered in your local FaceIQ database.",
    )

    current_users = load_users()
    st.markdown(
        f'<div class="stat-card"><div class="stat-top">TOTAL REGISTERED PEOPLE</div>'
        f'<div class="stat-number">{len(current_users):02d}</div>'
        '<div class="stat-note">Participant records in your local database</div></div>',
        unsafe_allow_html=True,
    )
    st.write("")

    if not current_users:
        st.info("There are no registered participants yet.")
    else:
        for uid, user in current_users.items():
            with st.container(key=f"record_{uid}"):
                col1, col2, col3 = st.columns([1, 3, 1.2], vertical_alignment="center")
                image_file = get_user_image(uid)
                with col1:
                    if image_file:
                        st.image(str(image_file), width=85)
                    else:
                        st.markdown("**No image**")
                with col2:
                    st.markdown(f"**{user.get('full_name', 'Unnamed participant')}**")
                    st.caption(f"ID: {uid}")
                    st.caption(f"Registered: {user.get('registration_date', 'Date not recorded')}")
                with col3:
                    if st.button("Delete record", key=f"delete_{uid}", use_container_width=True, type="primary"):
                        st.session_state[f"confirm_delete_{uid}"] = True

                if st.session_state.get(f"confirm_delete_{uid}", False):
                    st.warning(f"Delete {user.get('full_name', uid)} and their saved face image?")
                    yes_col, no_col = st.columns(2)
                    with yes_col:
                        if st.button("Yes, delete", key=f"yes_{uid}"):
                            remove_user(uid)
                            st.session_state.pop(f"confirm_delete_{uid}", None)
                            st.success("Participant record and face image deleted.")
                            st.rerun()
                    with no_col:
                        if st.button("Cancel", key=f"no_{uid}"):
                            st.session_state.pop(f"confirm_delete_{uid}", None)
                            st.rerun()


# ============================================================
# ABOUT
# ============================================================

elif page == "About FaceIQ":
    page_heading(
        "PROJECT INFORMATION",
        "About FaceIQ",
        "A student project exploring practical applications of artificial intelligence and computer vision.",
    )

    st.markdown(
        '<div class="panel"><div class="panel-heading">What is FaceIQ?</div>'
        '<div class="panel-copy">FaceIQ is an academic demonstration of two computer '
        'vision tasks: matching a captured face against a locally registered set of '
        'participants, and estimating the facial expression visible in an image. '
        'The application brings both tasks together in one web interface.</div></div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-title">How the application works</div>', unsafe_allow_html=True)
    step1, step2, step3 = st.columns(3)
    for col, number, title, detail in [
        (step1, "01", "Register", "A participant provides consent, enters their details and has a reference image saved."),
        (step2, "02", "Recognise", "A new image is compared with the face images stored in the local database."),
        (step3, "03", "Analyse", "The expression model estimates the visible expression in the captured image."),
    ]:
        with col:
            st.markdown(
                f'<div class="feature-card"><div class="feature-number">{number} / PROCESS</div>'
                f'<div class="feature-title">{title}</div>'
                f'<div class="feature-copy">{detail}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown('<div class="section-title">Core components</div>', unsafe_allow_html=True)
    a, b = st.columns(2)
    with a:
        st.markdown(
            '<div class="panel"><div class="panel-heading">Face recognition</div>'
            '<div class="panel-copy">The application compares a captured face against '
            'registered face images and attempts to identify a matching participant. '
            'If no suitable match is found, it reports Unknown Person.</div></div>',
            unsafe_allow_html=True,
        )
    with b:
        st.markdown(
            '<div class="panel"><div class="panel-heading">Expression analysis</div>'
            '<div class="panel-copy">The application uses a deep-learning model to estimate '
            'the facial expression visible in an image and report the model score.</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-title">Technology stack</div>', unsafe_allow_html=True)
    tech1, tech2, tech3, tech4 = st.columns(4)
    for col, title, detail in [
        (tech1, "Python", "Core programming"),
        (tech2, "Streamlit", "Web interface"),
        (tech3, "DeepFace", "Face analysis"),
        (tech4, "OpenCV", "Computer vision"),
    ]:
        with col:
            st.markdown(
                f'<div class="stat-card"><div class="stat-top">{title.upper()}</div>'
                f'<div class="panel-copy">{detail}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown(
        '<div class="info-strip"><strong>Limitations & responsible use</strong><br>'
        'Model results may be affected by lighting, image quality, pose and other factors. '
        'Recognition can be incorrect. Expression labels should not be treated as proof '
        'of a person’s feelings, personality or intentions. Obtain informed consent before '
        'collecting or using face images.</div>',
        unsafe_allow_html=True,
    )
