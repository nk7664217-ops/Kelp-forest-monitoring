"""
Streamlit Web Dashboard for Kelp Forest Extent Monitoring.

VISUAL CONCEPT: OLD MONEY x QUIET LUXURY x BURGUNDY EDITORIAL x MARINE SCIENCE
Palette:
  Deep burgundy:   #351018
  Oxblood:         #571522
  Wine red:        #702333
  Champagne beige: #D8C4A8
  Warm ivory:      #F3EBDD
  Espresso:        #29201F
  Antique gold:    #B69A68
  Muted sage:      #77816B
  Forest green:    #344C3D
Fonts: Cormorant Garamond (editorial serif) + DM Sans (clean body) + Space Grotesk (labels)

ML pipeline, model weights, evaluation metrics, thresholds: UNCHANGED.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
from PIL import Image

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from model import UNet
from baseline import classical_kelp_baseline

# ---------------------------------------------------------------------------
# Page config — sidebar hidden via CSS, top-nav driven by session_state
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Kelp Forest Extent Monitoring | Research Edition",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# LUXURY EDITORIAL CSS — Burgundy × Champagne × Antique Gold
# ---------------------------------------------------------------------------
LUXURY_CSS = """
<style>
/* ── Google Fonts ───────────────────────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,400;0,500;0,600;0,700;1,400;1,600;1,700&family=DM+Sans:wght@300;400;500;600&family=Space+Grotesk:wght@400;500;600;700&display=swap');

/* ── Global Reset ───────────────────────────────────────────────────────── */
html, body, [class*="css"] {
    font-family: 'DM Sans', system-ui, sans-serif !important;
    color: #29201F !important;
}

/* ── App Canvas ─────────────────────────────────────────────────────────── */
.stApp {
    background: #F3EBDD !important;
}

/* ── Hide Streamlit chrome ──────────────────────────────────────────────── */
[data-testid="stSidebar"]            { display: none !important; }
[data-testid="stSidebarNavCollapseButton"] { display: none !important; }
header[data-testid="stHeader"]       { background: transparent !important; }
#MainMenu                            { display: none !important; }
footer                               { display: none !important; }

/* Remove default top padding so hero touches the top */
.block-container {
    padding-top: 0 !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
    max-width: 1400px !important;
}

/* ── Typography ─────────────────────────────────────────────────────────── */
h1, h2, h3 {
    font-family: 'Cormorant Garamond', Georgia, serif !important;
    color: #351018 !important;
    letter-spacing: -0.01em !important;
}
h1 { font-size: 2.6rem !important; font-weight: 700 !important; }
h2 { font-size: 1.9rem !important; font-weight: 600 !important; border-bottom: 1px solid #D8C4A8 !important; padding-bottom: 0.5rem !important; margin-top: 2rem !important; }
h3 { font-size: 1.3rem !important; font-weight: 600 !important; }

p, li, label { color: #3A2C2A !important; line-height: 1.72 !important; }

/* ── Top Navigation Bar ─────────────────────────────────────────────────── */
.lux-nav {
    background: linear-gradient(135deg, #351018 0%, #571522 60%, #702333 100%);
    padding: 0 2.5rem;
    display: flex;
    align-items: center;
    gap: 0;
    position: sticky;
    top: 0;
    z-index: 999;
    box-shadow: 0 2px 20px rgba(53,16,24,0.5);
    border-bottom: 1px solid rgba(182,154,104,0.35);
    min-height: 58px;
    margin: 0 -2rem 0 -2rem;
}

.lux-nav-brand {
    font-family: 'Cormorant Garamond', serif;
    font-size: 1.1rem;
    font-weight: 700;
    color: #D8C4A8;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-right: auto;
    white-space: nowrap;
    padding-right: 2rem;
}

.lux-nav-link {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: rgba(216,196,168,0.75);
    padding: 0 1.1rem;
    height: 58px;
    display: flex;
    align-items: center;
    border-bottom: 3px solid transparent;
    white-space: nowrap;
    cursor: pointer;
    transition: color 0.2s, border-color 0.2s;
    text-decoration: none;
}
.lux-nav-link:hover { color: #D8C4A8; border-bottom-color: rgba(182,154,104,0.5); }
.lux-nav-link.active { color: #B69A68; border-bottom-color: #B69A68; }

/* ── Hero Section ───────────────────────────────────────────────────────── */
.lux-hero {
    background: linear-gradient(160deg, #351018 0%, #571522 55%, #702333 100%);
    padding: 4.5rem 3.5rem 3.5rem 3.5rem;
    margin: 0 -2rem 2.5rem -2rem;
    position: relative;
    overflow: hidden;
}
.lux-hero::after {
    content: '';
    position: absolute;
    top: 0; right: 0; bottom: 0;
    width: 38%;
    background: linear-gradient(180deg, rgba(182,154,104,0.08) 0%, transparent 100%);
    pointer-events: none;
}
.lux-hero-eyebrow {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.22em;
    text-transform: uppercase;
    color: #B69A68;
    margin-bottom: 1rem;
}
.lux-hero-title {
    font-family: 'Cormorant Garamond', Georgia, serif;
    font-size: 3.6rem;
    font-weight: 700;
    line-height: 1.08;
    color: #F3EBDD;
    margin: 0 0 0.6rem 0;
}
.lux-hero-title em {
    font-style: italic;
    color: #D8C4A8;
    font-weight: 400;
}
.lux-hero-rule {
    width: 72px;
    height: 2px;
    background: linear-gradient(90deg, #B69A68, transparent);
    margin: 1.2rem 0;
}
.lux-hero-sub {
    font-size: 1.08rem;
    color: rgba(243,235,221,0.80);
    max-width: 740px;
    line-height: 1.65;
    margin-bottom: 1.8rem;
    font-weight: 300;
}
.lux-hero-tags {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
}
.lux-tag {
    background: rgba(243,235,221,0.08);
    border: 1px solid rgba(182,154,104,0.40);
    border-radius: 3px;
    padding: 5px 14px;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 0.70rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #D8C4A8;
}

/* ── Section Label ──────────────────────────────────────────────────────── */
.lux-section-label {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 0.65rem;
    font-weight: 700;
    letter-spacing: 0.22em;
    text-transform: uppercase;
    color: #B69A68;
    margin-bottom: 0.4rem;
}

/* ── Divider ────────────────────────────────────────────────────────────── */
.lux-divider {
    height: 1px;
    background: linear-gradient(90deg, #B69A68, rgba(182,154,104,0.15), transparent);
    border: none;
    margin: 2rem 0;
}

/* ── Metric Cards ───────────────────────────────────────────────────────── */
[data-testid="stMetric"] {
    background: #FDFAF5 !important;
    border: 1px solid #E8DFD0 !important;
    border-top: 3px solid #B69A68 !important;
    border-radius: 4px !important;
    padding: 18px 20px !important;
    box-shadow: 0 2px 12px rgba(53,16,24,0.08) !important;
    transition: box-shadow 0.2s ease !important;
}
[data-testid="stMetric"]:hover {
    box-shadow: 0 6px 20px rgba(53,16,24,0.14) !important;
}
[data-testid="stMetricLabel"] {
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 0.68rem !important;
    font-weight: 700 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.14em !important;
    color: #77816B !important;
}
[data-testid="stMetricValue"] {
    font-family: 'Cormorant Garamond', Georgia, serif !important;
    font-size: 2rem !important;
    font-weight: 700 !important;
    color: #351018 !important;
}
[data-testid="stMetricDelta"] {
    font-size: 0.78rem !important;
    font-family: 'DM Sans', sans-serif !important;
    color: #77816B !important;
}

/* ── Callout Box ────────────────────────────────────────────────────────── */
.lux-callout {
    background: #FDFAF5;
    border-left: 4px solid #B69A68;
    border-radius: 0 4px 4px 0;
    padding: 14px 20px;
    margin: 1rem 0;
    font-size: 0.93rem;
    color: #3A2C2A;
    box-shadow: 0 2px 10px rgba(53,16,24,0.06);
}
.lux-callout strong { color: #571522; }
.lux-callout em { color: #77816B; font-style: normal; font-weight: 500; }

/* ── Settings Panel (inline model/threshold controls) ───────────────────── */
.lux-settings-panel {
    background: #FDFAF5;
    border: 1px solid #E8DFD0;
    border-top: 3px solid #702333;
    border-radius: 4px;
    padding: 20px 24px;
    margin-bottom: 1.6rem;
    box-shadow: 0 2px 12px rgba(53,16,24,0.07);
}
.lux-settings-panel-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 0.65rem;
    font-weight: 700;
    letter-spacing: 0.20em;
    text-transform: uppercase;
    color: #B69A68;
    margin-bottom: 0.6rem;
}

/* ── Buttons ────────────────────────────────────────────────────────────── */
.stButton > button {
    background: linear-gradient(135deg, #702333 0%, #571522 100%) !important;
    color: #F3EBDD !important;
    border: 1px solid rgba(182,154,104,0.35) !important;
    border-radius: 3px !important;
    padding: 0.55rem 1.6rem !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 0.72rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.14em !important;
    text-transform: uppercase !important;
    box-shadow: 0 4px 14px rgba(53,16,24,0.3) !important;
    transition: all 0.2s ease !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #571522 0%, #351018 100%) !important;
    box-shadow: 0 6px 20px rgba(53,16,24,0.45) !important;
    transform: translateY(-1px);
}

/* Nav buttons — style them as text links */
.stButton[data-nav="true"] > button {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    color: #702333 !important;
    padding: 0 0.5rem !important;
    font-size: 0.75rem !important;
    letter-spacing: 0.10em !important;
    text-transform: uppercase !important;
    font-family: 'Space Grotesk', sans-serif !important;
}

/* ── Expanders ──────────────────────────────────────────────────────────── */
.streamlit-expanderHeader {
    background: #FDFAF5 !important;
    border: 1px solid #E8DFD0 !important;
    border-radius: 4px !important;
    color: #571522 !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 0.80rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.08em !important;
    padding: 14px 18px !important;
}
.streamlit-expanderHeader:hover {
    background: #F5EEE5 !important;
    border-color: #B69A68 !important;
}
div[data-testid="stExpander"] div[role="region"] {
    background: #FDFAF5 !important;
    border: 1px solid #E8DFD0 !important;
    border-top: none !important;
    border-bottom-left-radius: 4px !important;
    border-bottom-right-radius: 4px !important;
    padding: 18px !important;
}

/* ── Tables ─────────────────────────────────────────────────────────────── */
table {
    border-collapse: separate !important;
    border-spacing: 0 !important;
    border-radius: 4px !important;
    overflow: hidden !important;
    border: 1px solid #E8DFD0 !important;
    width: 100% !important;
    box-shadow: 0 2px 10px rgba(53,16,24,0.07) !important;
}
thead tr th {
    background: #D8C4A8 !important;
    color: #351018 !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.72rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.10em !important;
    padding: 12px 18px !important;
    border-bottom: 2px solid #B69A68 !important;
}
tbody tr td {
    padding: 11px 18px !important;
    border-bottom: 1px solid #EDE5D8 !important;
    color: #3A2C2A !important;
    font-size: 0.88rem !important;
    background: #FDFAF5 !important;
}
tbody tr:hover td { background: #F5EEE5 !important; }
tbody tr:last-child td { border-bottom: none !important; }

/* ── Selectbox / Dropdowns ───────────────────────────────────────────────── */
div[data-baseweb="select"] > div {
    background: #FDFAF5 !important;
    border: 1px solid #D8C4A8 !important;
    border-radius: 4px !important;
    color: #3A2C2A !important;
    font-family: 'DM Sans', sans-serif !important;
}
div[data-baseweb="select"] > div:hover {
    border-color: #B69A68 !important;
}

/* ── Slider ─────────────────────────────────────────────────────────────── */
div[data-testid="stSlider"] div[role="slider"] {
    background: #702333 !important;
    border: 2px solid #D8C4A8 !important;
    box-shadow: 0 0 8px rgba(112,35,51,0.5) !important;
}

/* ── File Uploader ───────────────────────────────────────────────────────── */
[data-testid="stFileUploader"] {
    background: #FDFAF5;
    border: 2px dashed #D8C4A8;
    border-radius: 4px;
    padding: 16px;
    transition: all 0.2s;
}
[data-testid="stFileUploader"]:hover {
    border-color: #B69A68;
    background: #F5EEE5;
}

/* ── Radio buttons ───────────────────────────────────────────────────────── */
div[role="radiogroup"] label {
    font-family: 'DM Sans', sans-serif !important;
    color: #3A2C2A !important;
}

/* ── Horizontal divider ─────────────────────────────────────────────────── */
hr {
    border: none !important;
    height: 1px !important;
    background: linear-gradient(90deg, #B69A68, rgba(182,154,104,0.15), transparent) !important;
    margin: 2rem 0 !important;
}

/* ── Dataframe ───────────────────────────────────────────────────────────── */
[data-testid="stDataFrame"] {
    border: 1px solid #E8DFD0 !important;
    border-radius: 4px !important;
}
</style>
"""
st.markdown(LUXURY_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Session state — navigation
# ---------------------------------------------------------------------------
TABS = [
    "AI Kelp Detector",
    "Model Comparison",
    "Scientific Evaluation",
    "Successes & Failure Modes",
    "Geography Map",
    "Extent Trends",
    "Documentation",
]

if "active_tab" not in st.session_state:
    st.session_state["active_tab"] = TABS[0]

# ---------------------------------------------------------------------------
# Constants / paths
# ---------------------------------------------------------------------------
DEVICE = torch.device("cpu")

ORIG_MODEL_PATH = ROOT_DIR / "models" / "kelp_unet_best.pth"
if not ORIG_MODEL_PATH.exists():
    ORIG_MODEL_PATH = ROOT_DIR / "models" / "kelp_unet.pth"

CONS_MODEL_PATH = ROOT_DIR / "models" / "kelp_unet_consensus_best.pth"
if not CONS_MODEL_PATH.exists():
    CONS_MODEL_PATH = ROOT_DIR / "models" / "kelp_unet_consensus.pth"

COMP_METRICS_FILE = ROOT_DIR / "outputs" / "model_comparison_metrics.json"
opt_cons_threshold = 0.37
opt_orig_threshold = 0.27
if COMP_METRICS_FILE.exists():
    try:
        with open(COMP_METRICS_FILE) as f:
            _comp_data = json.load(f)
            opt_cons_threshold = float(_comp_data.get("consensus_validation_optimal_threshold", 0.37))
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Model loading (cached)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_models():
    models = {}
    if ORIG_MODEL_PATH.exists():
        m = UNet(in_channels=3, out_channels=1)
        m.load_state_dict(torch.load(ORIG_MODEL_PATH, map_location=DEVICE))
        m.eval()
        models["original"] = m
    else:
        models["original"] = None

    if CONS_MODEL_PATH.exists():
        m = UNet(in_channels=3, out_channels=1)
        m.load_state_dict(torch.load(CONS_MODEL_PATH, map_location=DEVICE))
        m.eval()
        models["consensus"] = m
    else:
        models["consensus"] = None

    return models


models_dict = load_models()


def run_inference(model_obj, img_tensor, threshold):
    if model_obj is None:
        return np.zeros((256, 256), dtype=np.uint8), np.zeros((256, 256), dtype=np.float32)
    with torch.no_grad():
        logits = model_obj(img_tensor)
        probs = torch.sigmoid(logits)[0, 0].cpu().numpy()
        bin_mask = (probs > threshold).astype(np.uint8)
    return bin_mask, probs


# ===========================================================================
# TOP NAVIGATION BAR (pure HTML — not Streamlit buttons)
# ===========================================================================
active = st.session_state["active_tab"]

nav_links = ""
for tab in TABS:
    cls = "lux-nav-link active" if tab == active else "lux-nav-link"
    nav_links += f'<a class="{cls}" href="?tab={tab}" id="nav-{tab}">{tab}</a>'

st.markdown(
    f"""
    <div class="lux-nav">
        <div class="lux-nav-brand">🌿 Kelp Monitor</div>
        {nav_links}
    </div>
    <script>
    // Intercept nav link clicks and use st query params instead of full reload
    document.querySelectorAll('.lux-nav-link').forEach(function(el) {{
        el.addEventListener('click', function(e) {{
            e.preventDefault();
            var tab = el.getAttribute('href').replace('?tab=', '');
            var url = new URL(window.location.href);
            url.searchParams.set('tab', tab);
            window.location.href = url.toString();
        }});
    }});
    </script>
    """,
    unsafe_allow_html=True,
)

# Read tab from query params (populated by nav clicks)
qp = st.query_params
if "tab" in qp:
    requested = qp["tab"]
    if requested in TABS:
        st.session_state["active_tab"] = requested

active_tab = st.session_state["active_tab"]

# ===========================================================================
# HERO SECTION
# ===========================================================================
st.markdown(
    """
    <div class="lux-hero">
        <div class="lux-hero-eyebrow">Marine Conservation Research &nbsp;·&nbsp; California Central Coast</div>
        <h1 class="lux-hero-title">
            Kelp Forest<br><em>Extent Monitoring</em>
        </h1>
        <div class="lux-hero-rule"></div>
        <p class="lux-hero-sub">
            Automated deep-learning segmentation of giant kelp (<em>Macrocystis pyrifera</em>) surface canopy
            from Landsat satellite imagery. Benchmarking citizen-science annotations against
            high-confidence consensus polygons using a lightweight U-Net CNN.
        </p>
        <div class="lux-hero-tags">
            <span class="lux-tag">Remote Sensing AI</span>
            <span class="lux-tag">U-Net · 480K Params</span>
            <span class="lux-tag">Monterey Bay</span>
            <span class="lux-tag">Consensus T ≥ 4</span>
            <span class="lux-tag">Held-Out Test Verified</span>
            <span class="lux-tag">CPU Lightweight</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Fallback nav row (Streamlit buttons — works without JS)
# ---------------------------------------------------------------------------
nav_cols = st.columns(len(TABS))
for i, tab in enumerate(TABS):
    label = tab if len(tab) <= 20 else tab[:18] + "…"
    if nav_cols[i].button(label, key=f"navbtn_{i}", use_container_width=True):
        st.session_state["active_tab"] = tab
        st.rerun()

st.markdown('<hr class="lux-divider"/>', unsafe_allow_html=True)


# ===========================================================================
# TAB 1: AI KELP DETECTOR
# ===========================================================================
if active_tab == "AI Kelp Detector":
    st.markdown('<div class="lux-section-label">Interactive Satellite Inference</div>', unsafe_allow_html=True)
    st.markdown("## AI Kelp Detector")
    st.markdown(
        "Upload any coastal satellite tile (JPG / PNG) or choose a pre-loaded scene from "
        "the California Central Coast."
    )

    # ── Inline settings panel (replaces sidebar) ─────────────────────────
    st.markdown('<div class="lux-settings-panel">', unsafe_allow_html=True)
    st.markdown('<div class="lux-settings-panel-title">Model & Threshold Settings</div>', unsafe_allow_html=True)
    ctrl_a, ctrl_b, ctrl_c = st.columns([2, 2, 1])

    with ctrl_a:
        model_option = st.selectbox(
            "Active Model:",
            [
                "Consensus Model (T ≥ 4, Recommended)",
                "Original Model (All Volunteer Marks)",
            ],
            index=0,
            key="model_selector",
        )

    is_consensus = "Consensus" in model_option
    active_model = models_dict["consensus"] if is_consensus else models_dict["original"]
    recommended_threshold = opt_cons_threshold if is_consensus else opt_orig_threshold

    with ctrl_b:
        confidence_threshold = st.slider(
            "Confidence Threshold:",
            min_value=0.10,
            max_value=0.90,
            value=recommended_threshold,
            step=0.01,
            help=f"Validation-optimal threshold: {recommended_threshold:.2f}",
            key="threshold_slider",
        )

    with ctrl_c:
        st.markdown(
            f"""
            <div style="margin-top:28px; font-size:0.80rem; color:#77816B;">
                <strong style="color:#571522;">Val-optimal:</strong> {recommended_threshold:.2f}<br>
                <span style="font-size:0.72rem;">
                    {'12 consensus val scenes' if is_consensus else '15 noisy val scenes'}
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.markdown("</div>", unsafe_allow_html=True)

    # ── Image source ──────────────────────────────────────────────────────
    col_input, _ = st.columns([2, 1])
    with col_input:
        input_mode = st.radio(
            "Image Source:",
            ["Pre-loaded Test Scenes", "Upload Custom Satellite Image"],
            horizontal=True,
        )

    test_samples = {
        "[Test] Coastal Fringe Habitat (AKP000050q)": "AKP000050q",
        "[Test] High-Density Canopy (AKP00005fe)": "AKP00005fe",
        "[Test] Offshore Reef Habitat (AKP000053z)": "AKP000053z",
        "[Test] Sheltered Embayment (AKP00005o9)": "AKP00005o9",
        "[Test] Southern Coastline Fringe (AKP000051x)": "AKP000051x",
        "[Train] Carmel Highlands Bed (AKP000050o)": "AKP000050o",
        "[Train] Point Lobos Reserve (AKP000050d)": "AKP000050d",
        "[Val] Monterey Bay Zone (AKP00004zp)": "AKP00004zp",
    }

    selected_image = None
    ground_truth_mask = None
    consensus_mask = None
    scene_name = ""

    if input_mode == "Pre-loaded Test Scenes":
        chosen_sample_name = st.selectbox("Choose a coastal scene:", list(test_samples.keys()))
        sample_id = test_samples[chosen_sample_name]
        scene_name = chosen_sample_name

        img_p = ROOT_DIR / "data" / "images" / f"{sample_id}.jpg"
        msk_p = ROOT_DIR / "data" / "masks" / f"{sample_id}.png"
        c_msk_p = ROOT_DIR / "data" / "masks_consensus" / f"{sample_id}.png"

        if img_p.exists():
            selected_image = Image.open(img_p).convert("RGB")
        if msk_p.exists():
            ground_truth_mask = Image.open(msk_p).convert("L")
        if c_msk_p.exists():
            consensus_mask = Image.open(c_msk_p).convert("L")

    else:
        uploaded_file = st.file_uploader(
            "Upload satellite tile (JPG or PNG):",
            type=["jpg", "jpeg", "png"],
        )
        if uploaded_file is not None:
            selected_image = Image.open(uploaded_file).convert("RGB")
            scene_name = uploaded_file.name

    if selected_image is not None:
        # ── Preprocessing ─────────────────────────────────────────────────
        resized_img = selected_image.resize((256, 256), Image.BILINEAR)
        img_arr = np.array(resized_img, dtype=np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        norm_img = (img_arr - mean) / std
        tensor_in = (
            torch.tensor(norm_img, dtype=torch.float32)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(DEVICE)
        )

        ai_binary_mask, probs = run_inference(active_model, tensor_in, confidence_threshold)
        baseline_binary_mask = classical_kelp_baseline(img_arr, threshold_pct=88.0)

        disp_img = np.array(resized_img)
        overlay = disp_img.copy()
        overlay[ai_binary_mask == 1] = [52, 183, 102]
        blended = cv2.addWeighted(disp_img, 0.60, overlay, 0.40, 0)

        total_pixels = 256 * 256
        kelp_pixels = int(ai_binary_mask.sum())
        kelp_percentage = (kelp_pixels / total_pixels) * 100.0
        nominal_area_ha = (kelp_pixels * 900.0) / 10000.0
        nominal_area_km2 = (kelp_pixels * 900.0) / 1_000_000.0
        calibrated_area_ha = (kelp_pixels * 1984.0) / 10000.0
        calibrated_area_km2 = (kelp_pixels * 1984.0) / 1_000_000.0

        st.markdown('<hr class="lux-divider"/>', unsafe_allow_html=True)
        st.markdown(f"### Live Extent Analysis — *{scene_name}*")
        st.caption(f"**{model_option}** · threshold **{confidence_threshold:.2f}**")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Kelp Pixels (AI)", f"{kelp_pixels:,} px")
        m2.metric("Canopy Coverage", f"{kelp_percentage:.2f}%")
        m3.metric("Estimated Extent (Approx)", f"{calibrated_area_ha:.2f} ha", f"Nominal 30m: {nominal_area_ha:.2f} ha")
        m4.metric("Estimated Area (Approx)", f"{calibrated_area_km2:.4f} km²", f"Nominal: {nominal_area_km2:.4f} km²")

        with st.expander("ⓘ Scientific Disclosure: Spatial Resolution & Area Approximations"):
            st.markdown(
                """
                > [!WARNING]
                > **Approximation Notice (Not Calibrated Ecological Measurements):**
                > All surface area figures are **geometric grid approximations**, NOT in-situ ecological biomass measurements.
                >
                > - **Nominal Landsat 30m grid**: $900\\text{ m}^2/\\text{px}$.
                > - **Resampled model input (256×256)**: each pixel represents $\\approx 1{,}984\\text{ m}^2$ (aspect-ratio distortion ~10%).
                > - Both estimates are displayed for methodological transparency.
                """
            )

        st.markdown('<hr class="lux-divider"/>', unsafe_allow_html=True)
        st.markdown("### Comparative Segmentation Views")

        active_gt = consensus_mask if consensus_mask is not None else ground_truth_mask
        gt_label = "Consensus Mask (T ≥ 4)" if consensus_mask is not None else "Original Mask (T ≥ 1)"

        if active_gt is not None:
            c1, c2, c3, c4 = st.columns(4)
            c1.image(resized_img, caption="1. Satellite RGB", use_container_width=True)
            c2.image(
                active_gt.resize((256, 256), Image.NEAREST),
                caption=f"2. {gt_label}",
                use_container_width=True,
            )
            c3.image(
                (ai_binary_mask * 255),
                caption=f"3. AI Prediction (T = {confidence_threshold:.2f})",
                use_container_width=True,
            )
            c4.image(blended, caption="4. AI Overlay (green = kelp)", use_container_width=True)

            gt_arr = (np.array(active_gt.resize((256, 256), Image.NEAREST)) > 127).astype(np.uint8)
            inter = int(np.logical_and(ai_binary_mask == 1, gt_arr == 1).sum())
            union = int(np.logical_or(ai_binary_mask == 1, gt_arr == 1).sum())
            gt_sum = int(gt_arr.sum())

            sample_dice = (2.0 * inter + 1e-7) / (kelp_pixels + gt_sum + 1e-7)
            sample_iou = (inter + 1e-7) / (union + 1e-7)
            sample_prec = (inter + 1e-7) / (kelp_pixels + 1e-7)
            sample_rec = (inter + 1e-7) / (gt_sum + 1e-7)
            sample_extent_err = abs(kelp_pixels - gt_sum) / (gt_sum + 1e-7) * 100.0

            st.markdown(
                f"""
                <div class="lux-callout">
                    <strong>Verification vs. {gt_label}</strong><br>
                    Dice = <strong>{sample_dice:.3f}</strong> &nbsp;|&nbsp;
                    IoU = <strong>{sample_iou:.3f}</strong> &nbsp;|&nbsp;
                    Precision = <strong>{sample_prec:.3f}</strong> &nbsp;|&nbsp;
                    Recall = <strong>{sample_rec:.3f}</strong> &nbsp;|&nbsp;
                    Extent Delta = <strong>{sample_extent_err:.1f}%</strong>
                    <em>&nbsp;(GT: {gt_sum:,} px · AI: {kelp_pixels:,} px)</em>
                </div>
                """,
                unsafe_allow_html=True,
            )

            with st.expander("🔍 Pixel Error Diagnostic Map (TP / FP / FN)"):
                diag_img = disp_img.copy()
                tp = np.logical_and(ai_binary_mask == 1, gt_arr == 1)
                fp = np.logical_and(ai_binary_mask == 1, gt_arr == 0)
                fn = np.logical_and(ai_binary_mask == 0, gt_arr == 1)
                diag_img[tp] = [52, 183, 102]
                diag_img[fp] = [220, 60, 60]
                diag_img[fn] = [60, 130, 220]
                diag_blend = cv2.addWeighted(disp_img, 0.55, diag_img, 0.45, 0)

                col_dl, col_dr = st.columns([1, 1])
                col_dl.image(diag_blend, caption="Pixel Error Map", use_container_width=True)
                col_dr.markdown(
                    f"""
                    **Diagnostic Legend:**
                    - 🟩 **Green (True Positives):** {int(tp.sum()):,} px correctly identified as kelp.
                    - 🟥 **Red (False Alarms / FP):** {int(fp.sum()):,} px predicted kelp but not in ground truth.
                    - 🟦 **Blue (Missed Kelp / FN):** {int(fn.sum()):,} px of annotated kelp missed by model.
                    """
                )

        else:
            c1, c2, c3 = st.columns(3)
            c1.image(resized_img, caption="1. Original Satellite Scene", use_container_width=True)
            c2.image((ai_binary_mask * 255), caption=f"2. AI Prediction (T = {confidence_threshold:.2f})", use_container_width=True)
            c3.image(blended, caption="3. AI Canopy Overlay", use_container_width=True)

        with st.expander("⚖️ Compare with Classical Baseline"):
            b1, b2 = st.columns(2)
            b1.image((baseline_binary_mask * 255), caption="Classical Water-Reflectance Baseline", use_container_width=True)
            base_pixels = int(baseline_binary_mask.sum())
            b2.markdown(
                f"""
                **Comparative Summary:**
                - **Classical Baseline:** {base_pixels:,} px ({base_pixels * 1984 / 10000:.2f} ha)
                - **U-Net AI:** {kelp_pixels:,} px ({calibrated_area_ha:.2f} ha)
                - **Pixel Difference:** {abs(kelp_pixels - base_pixels):,} px

                *The classical baseline uses in-water color contrast thresholding and tends to under-predict
                thin canopies while triggering false alarms on bright shoreline surf.*
                """
            )


# ===========================================================================
# TAB 2: MODEL COMPARISON
# ===========================================================================
elif active_tab == "Model Comparison":
    st.markdown('<div class="lux-section-label">Scientific Benchmark</div>', unsafe_allow_html=True)
    st.markdown("## Original vs. Consensus Model")
    st.markdown(
        """
        <div class="lux-callout">
            <strong>Core Research Question</strong><br>
            Does training on higher-confidence volunteer consensus annotations (T ≥ 4) improve spatial segmentation
            accuracy compared to uncurated annotations (T ≥ 1)?
        </div>
        """,
        unsafe_allow_html=True,
    )

    if COMP_METRICS_FILE.exists():
        with open(COMP_METRICS_FILE) as f:
            comp_data = json.load(f)

        eval_consensus = comp_data.get("eval_against_consensus_ground_truth", {})
        m_orig = eval_consensus.get("original_model_threshold_0.27", {})
        m_cons = eval_consensus.get("consensus_model_threshold_0.37", {})

        d1, d2, d3, d4, d5 = st.columns(5)
        d1.metric("Mean Dice", f"{m_cons.get('mean_dice', 0):.4f}", f"{m_cons.get('mean_dice', 0) - m_orig.get('mean_dice', 0):+.4f} vs Original")
        d2.metric("Mean IoU", f"{m_cons.get('mean_iou', 0):.4f}", f"{m_cons.get('mean_iou', 0) - m_orig.get('mean_iou', 0):+.4f} vs Original")
        d3.metric("Precision", f"{m_cons.get('mean_precision', 0):.4f}", f"{m_cons.get('mean_precision', 0) - m_orig.get('mean_precision', 0):+.4f} vs Original")
        d4.metric("False Positive Rate", f"{m_cons.get('mean_fpr', 0):.4f}", f"{m_cons.get('mean_fpr', 0) - m_orig.get('mean_fpr', 0):.4f} (10× lower)", delta_color="inverse")
        d5.metric("Extent Error", f"{m_cons.get('aggregate_extent_error_pct', 0):.1f}%", f"{m_cons.get('aggregate_extent_error_pct', 0) - m_orig.get('aggregate_extent_error_pct', 0):.1f}%", delta_color="inverse")

        st.markdown('<hr class="lux-divider"/>', unsafe_allow_html=True)
        st.markdown("### Empirical Results — 13 Held-Out Test Scenes")

        df_bench = pd.DataFrame({
            "Metric": [
                "Decision Threshold (Validation-Tuned)",
                "Training Annotation Ground Truth",
                "Mean Dice Similarity Coefficient",
                "Mean IoU",
                "Mean Precision",
                "Mean Recall",
                "False Positive Rate (FPR)",
                "False Negative Rate (FNR)",
                "Mean Abs. Extent Error (px/tile)",
                "Aggregate Extent Error (%)",
            ],
            "Original Model": [
                "0.27",
                "All Volunteer Markings (T ≥ 1)",
                f"{m_orig.get('mean_dice', 0):.4f}",
                f"{m_orig.get('mean_iou', 0):.4f}",
                f"{m_orig.get('mean_precision', 0):.4f}",
                f"{m_orig.get('mean_recall', 0):.4f}",
                f"{m_orig.get('mean_fpr', 0):.6f}",
                f"{m_orig.get('mean_fnr', 0):.6f}",
                f"{m_orig.get('mean_abs_extent_error_px', 0):.1f} px",
                f"{m_orig.get('aggregate_extent_error_pct', 0):.2f}%",
            ],
            "Consensus Model (T ≥ 4)": [
                "0.37",
                "Consensus Markings (T ≥ 4) + Quality Filtering",
                f"{m_cons.get('mean_dice', 0):.4f} (+84% gain)",
                f"{m_cons.get('mean_iou', 0):.4f} (2× overlap)",
                f"{m_cons.get('mean_precision', 0):.4f} (2.1× gain)",
                f"{m_cons.get('mean_recall', 0):.4f} (+15% sensitivity)",
                f"{m_cons.get('mean_fpr', 0):.6f} (10× fewer false alarms)",
                f"{m_cons.get('mean_fnr', 0):.6f}",
                f"{m_cons.get('mean_abs_extent_error_px', 0):.1f} px (8.5× lower)",
                f"{m_cons.get('aggregate_extent_error_pct', 0):.2f}%",
            ],
        })
        st.table(df_bench)

    comp_img_path = ROOT_DIR / "outputs" / "model_comparison_predictions.png"
    if comp_img_path.exists():
        st.markdown("### Visual Predictions Comparison Grid")
        st.image(str(comp_img_path), caption="Satellite RGB | Original Mask | Consensus Mask | Original Prediction | Consensus Prediction", use_container_width=True)

    mask_comp_path = ROOT_DIR / "outputs" / "mask_consensus_comparison.png"
    if mask_comp_path.exists():
        st.markdown("### Annotation Quality: Volunteer Noise vs. Consensus Masks")
        st.image(str(mask_comp_path), caption="Raw Volunteer Markings (T≥1) vs High-Confidence Consensus Polygons (T≥4)", use_container_width=True)

    c_left, c_right = st.columns(2)
    orig_curve = ROOT_DIR / "outputs" / "training_curves.png"
    cons_curve = ROOT_DIR / "outputs" / "training_curves_consensus.png"
    with c_left:
        if orig_curve.exists():
            st.image(str(orig_curve), caption="Original Model Training Convergence (Best Val Dice: 0.4475)", use_container_width=True)
    with c_right:
        if cons_curve.exists():
            st.image(str(cons_curve), caption="Consensus Model Training Convergence (Best Val Dice: 0.5879)", use_container_width=True)


# ===========================================================================
# TAB 3: SCIENTIFIC EVALUATION
# ===========================================================================
elif active_tab == "Scientific Evaluation":
    st.markdown('<div class="lux-section-label">Rigorous Verification</div>', unsafe_allow_html=True)
    st.markdown("## Scientific Evaluation on Held-Out Test Set")
    st.markdown(
        "All models benchmarked on a **strictly held-out test split** (never seen during training or threshold tuning). "
        "Threshold selection was performed exclusively on the separate validation split."
    )

    METRICS_FILE = ROOT_DIR / "outputs" / "model_metrics.json"
    if METRICS_FILE.exists():
        with open(METRICS_FILE) as f:
            metrics_data = json.load(f)

        base_m = metrics_data.get("classical_baseline", {})
        unet_def = metrics_data.get("unet_default_threshold_0.50", {})
        unet_tune = metrics_data.get("unet_validation_tuned_threshold", {})
        opt_t = metrics_data.get("optimal_validation_threshold", 0.27)

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Dice Overlap", f"{unet_tune.get('dice', 0):.4f}", f"Baseline: {base_m.get('dice', 0):.4f}")
        k2.metric("IoU Score", f"{unet_tune.get('iou', 0):.4f}", f"Baseline: {base_m.get('iou', 0):.4f}")
        k3.metric("Precision", f"{unet_tune.get('precision', 0):.4f}", f"Baseline: {base_m.get('precision', 0):.4f}")
        k4.metric("Recall", f"{unet_tune.get('recall', 0):.4f}", f"Baseline: {base_m.get('recall', 0):.4f}")
        k5.metric("Area Error (T=0.50)", f"{unet_def.get('aggregate_extent_error_percent', 0):.1f}%", f"Baseline: {base_m.get('aggregate_extent_error_percent', 0):.1f}%", delta_color="inverse")

        st.markdown('<hr class="lux-divider"/>', unsafe_allow_html=True)
        st.markdown("### Comprehensive Comparison Table (Original Model Evaluation)")

        df_comparison = pd.DataFrame({
            "Metric": [
                "Decision Threshold (T)",
                "Dice Similarity Coefficient",
                "Intersection-over-Union (IoU)",
                "Precision",
                "Recall",
                "Mean Extent Error (px/tile)",
                "Total Area Extent Error",
                "Total Predicted Kelp Pixels",
                "True Kelp Pixels (Ground Truth)",
            ],
            "Classical Baseline": [
                "N/A (P88 Contrast)",
                f"{base_m.get('dice', 0):.4f}",
                f"{base_m.get('iou', 0):.4f}",
                f"{base_m.get('precision', 0):.4f}",
                f"{base_m.get('recall', 0):.4f}",
                f"{base_m.get('mean_absolute_extent_error_pixels', 0):.1f} px",
                f"{base_m.get('aggregate_extent_error_percent', 0):.2f}% (Under-predicted)",
                f"{base_m.get('total_predicted_pixels', 0):,} px",
                f"{unet_def.get('total_ground_truth_pixels', 81321):,} px",
            ],
            f"Original U-Net (T = 0.50)": [
                "0.50",
                f"{unet_def.get('dice', 0):.4f}",
                f"{unet_def.get('iou', 0):.4f}",
                f"{unet_def.get('precision', 0):.4f}",
                f"{unet_def.get('recall', 0):.4f}",
                f"{unet_def.get('mean_absolute_extent_error_pixels', 0):.1f} px",
                f"{unet_def.get('aggregate_extent_error_percent', 0):.2f}%",
                f"{unet_def.get('total_predicted_pixels', 0):,} px",
                f"{unet_def.get('total_ground_truth_pixels', 81321):,} px",
            ],
            f"Original U-Net (Val-Tuned T = {opt_t:.2f})": [
                f"{opt_t:.2f}",
                f"{unet_tune.get('dice', 0):.4f}",
                f"{unet_tune.get('iou', 0):.4f}",
                f"{unet_tune.get('precision', 0):.4f}",
                f"{unet_tune.get('recall', 0):.4f}",
                f"{unet_tune.get('mean_absolute_extent_error_pixels', 0):.1f} px",
                f"{unet_tune.get('aggregate_extent_error_percent', 0):.2f}%",
                f"{unet_tune.get('total_predicted_pixels', 0):,} px",
                f"{unet_tune.get('total_ground_truth_pixels', 81321):,} px",
            ],
        })
        st.table(df_comparison)

    comp_fig = ROOT_DIR / "outputs" / "test_predictions_comparison.png"
    if comp_fig.exists():
        st.markdown("### Held-Out Test Set Qualitative Comparison Grid")
        st.image(str(comp_fig), caption="Test Split: Satellite Scene | Ground Truth | Baseline | U-Net | AI Overlay", use_container_width=True)


# ===========================================================================
# TAB 4: SUCCESSES & FAILURE MODES
# ===========================================================================
elif active_tab == "Successes & Failure Modes":
    st.markdown('<div class="lux-section-label">Field Notes & Diagnostics</div>', unsafe_allow_html=True)
    st.markdown("## Diagnostic Analysis: Successes & Failure Modes")
    st.markdown(
        "Scientific integrity requires examining not just average metrics, but the exact conditions "
        "under which the AI model succeeds or fails in real-world satellite observations."
    )

    case_fig = ROOT_DIR / "outputs" / "prediction_analysis_cases.png"
    if case_fig.exists():
        st.image(
            str(case_fig),
            caption="Satellite Scene | Ground Truth | AI Prediction | Diagnostic Overlay (Green=TP, Red=FP, Blue=FN)",
            use_container_width=True,
        )

    st.markdown(
        """
        ### Case Breakdown

        **Case A — High Success: Continuous Coastal Canopy**
        The model excels along sheltered coastal embayments where kelp beds form contiguous,
        dense surface fronds. The U-Net encoder recognises the strong spatial continuity and
        contrast between dark deep water and coastal fronds.

        **Case B — Moderate Performance: Fragmented Offshore Beds**
        Small isolated kelp patches (1–3 Landsat pixels wide) are partially detected, with slight
        boundary smoothing. Landsat's 30-metre resolution means a pixel is often mixed between
        water and kelp.

        **Case C — Challenging Failure Mode: White Surf & Breaking Waves**
        Near shallow rocky reefs where swell breaks into white sea foam, the model occasionally
        produces false-positive detections. Without the raw NIR band, breaking-wave foam and kelp
        fronds both exhibit elevated brightness in the green/red spectrum.
        """
    )


# ===========================================================================
# TAB 5: GEOGRAPHY MAP
# ===========================================================================
elif active_tab == "Geography Map":
    st.markdown('<div class="lux-section-label">Geographic Spatial Domain</div>', unsafe_allow_html=True)
    st.markdown("## California Central Coast Study Area")
    st.markdown(
        "Giant kelp (*Macrocystis pyrifera*) forms extensive underwater forests along the cold, "
        "nutrient-rich coastal waters of the California Current System."
    )

    map_path = ROOT_DIR / "outputs" / "kelp_coastline_map.png"
    if map_path.exists():
        st.image(
            str(map_path),
            caption="Geographic distribution of Floating Forests monitoring scenes along the Central California Coast.",
            use_container_width=True,
        )

    st.markdown(
        """
        ### Study Region & Marine Ecology

        - **Geographic Bounds:** Central California Coast (~36.41° N to 36.51° N, ~-121.96° W to -121.82° W).
        - **Key Locations:** Monterey Bay, Carmel Bay, and Point Lobos State Marine Reserve.
        - **Ecological Role:** Giant kelp can grow up to 30 cm per day, anchoring to rocky reefs via
          holdfasts. It dampens wave action, buffers coastal erosion, and sequesters marine carbon.
        """
    )


# ===========================================================================
# TAB 6: EXTENT TRENDS
# ===========================================================================
elif active_tab == "Extent Trends":
    st.markdown('<div class="lux-section-label">Temporal Climate Trajectory</div>', unsafe_allow_html=True)
    st.markdown("## Multi-Year Kelp Canopy Extent Trends")
    st.markdown(
        "Tracking canopy extent over multiple years provides vital signals on kelp resilience, "
        "sea urchin grazing pressure, and ocean temperature anomalies."
    )

    csv_path = ROOT_DIR / "outputs" / "kelp_extent_by_year.csv"
    if csv_path.exists():
        df_extent = pd.read_csv(csv_path)

        col_chart, col_stat = st.columns([2, 1])

        with col_chart:
            st.markdown("### Annual Kelp Canopy Extent (km²)")

            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=df_extent["year"],
                    y=df_extent["area_km2"],
                    mode="lines+markers",
                    name="Canopy Extent",
                    line=dict(color="#702333", width=3.5, shape="spline"),
                    marker=dict(size=11, color="#B69A68", line=dict(color="#351018", width=2)),
                    fill="tozeroy",
                    fillcolor="rgba(112, 35, 51, 0.12)",
                    hovertemplate="<b>Year %{x}</b><br>Canopy Extent: <b>%{y:.2f} km²</b><extra></extra>",
                )
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(243, 235, 221, 0.8)",
                margin=dict(l=40, r=20, t=20, b=40),
                height=360,
                font=dict(family="DM Sans, sans-serif", color="#3A2C2A"),
                xaxis=dict(
                    title="Observation Year",
                    title_font=dict(family="Space Grotesk", size=11, color="#77816B"),
                    tickfont=dict(family="Space Grotesk", size=11, color="#3A2C2A"),
                    tickmode="array",
                    tickvals=df_extent["year"],
                    gridcolor="rgba(182,154,104,0.18)",
                    gridwidth=1,
                    zeroline=False,
                    linecolor="#D8C4A8",
                ),
                yaxis=dict(
                    title="Surface Area (km²)",
                    title_font=dict(family="Space Grotesk", size=11, color="#77816B"),
                    tickfont=dict(family="Space Grotesk", size=11, color="#3A2C2A"),
                    gridcolor="rgba(182,154,104,0.18)",
                    gridwidth=1,
                    zeroline=False,
                    linecolor="#D8C4A8",
                ),
            )
            st.plotly_chart(fig, use_container_width=True)

        with col_stat:
            st.markdown("### Historical Records")
            st.dataframe(df_extent.style.format({"area_km2": "{:.2f} km²"}), use_container_width=True)

            max_yr = df_extent.loc[df_extent["area_km2"].idxmax()]
            min_yr = df_extent.loc[df_extent["area_km2"].idxmin()]
            st.markdown(
                f"""
                <div class="lux-callout" style="margin-top:14px; font-size:0.85rem;">
                    <strong>Peak Extent:</strong> Year {int(max_yr['year'])}
                    — <strong>{max_yr['area_km2']:.1f} km²</strong><br>
                    <strong>Lowest Extent:</strong> Year {int(min_yr['year'])}
                    — <strong>{min_yr['area_km2']:.1f} km²</strong>
                </div>
                """,
                unsafe_allow_html=True,
            )

        trend_png = ROOT_DIR / "outputs" / "kelp_extent_trend.png"
        if trend_png.exists():
            st.image(str(trend_png), caption="Published Kelp Forest Extent Trajectory (Central Coast Region)", use_container_width=True)

    st.markdown(
        """
        > [!WARNING]
        > **Incomplete Temporal Coverage Notice:**
        > The historical dataset contains records for 1999, 2000, 2001, 2002, and 2013.
        > The 10-year gap between 2002 and 2013 represents unmonitored years in this subset.
        > In actual marine conservation studies, continuous annual or seasonal time series are
        > necessary to prevent misinterpreting natural seasonal fluctuations as long-term climate trends.
        """
    )


# ===========================================================================
# TAB 7: DOCUMENTATION
# ===========================================================================
elif active_tab == "Documentation":
    st.markdown('<div class="lux-section-label">Methodology & Disclosures</div>', unsafe_allow_html=True)
    st.markdown("## Scientific Documentation & Project Report")

    st.markdown(
        """
        ### 1. Research Objectives & Conservation Need

        Giant kelp forests (*Macrocystis pyrifera*) are rapid-growth biogenic marine habitats facing global
        decline due to marine heatwaves (e.g., the 2014–2016 Northeast Pacific "Warm Blob"), sea urchin
        barrens caused by trophic cascades (loss of predatory sea otters and sunflower sea stars), and
        coastal pollution.

        Traditional boat-based surveys are cost-prohibitive and geographically restricted. Automated
        satellite image segmentation provides regular, regional-scale tracking to guide Marine Protected
        Area (MPA) management and active kelp restoration.

        ### 2. Spectral Band Reality: RGB vs. Multispectral Landsat

        - **Academic Remote Sensing Gold Standard:**
          Peer-reviewed studies using raw Landsat data (Cavanaugh et al., 2011; Bell et al., 2015)
          rely on Near-Infrared (NIR) Band 4/5 to compute the Normalised Difference Vegetation Index:

          $$\\text{NDVI} = \\frac{\\text{NIR} - \\text{Red}}{\\text{NIR} + \\text{Red}}$$

          Water absorbs nearly 100% of NIR radiation, while emergent kelp canopies reflect strongly.

        - **Dataset Reality in This Project:**
          The Zooniverse *Floating Forests* project distributed pre-processed **3-channel RGB JPEG tiles**
          for citizen-science annotation. The original multispectral NIR band is **NOT present** in these tiles.

        - **Scientific Honesty:**
          Our baseline is an **RGB in-water color contrast / reflectance threshold**, not a true
          multispectral NDVI. The U-Net overcomes this limitation by learning **spatial context**
          (coastal geometry, texture, and patch continuity).

        ### 3. Annotation Quality Experiment: Volunteer Noise vs. Consensus (T ≥ 4)

        - **Hypothesis:** Uncurated single-click markings (T ≥ 1) contain significant false positives
          from breaking waves, sun glint, and turbid water. Training on high-confidence consensus
          polygons (T ≥ 4) will reduce false alarms and improve spatial precision.

        - **Exclusion Criteria:** 23 compromised scenes systematically removed:
          - 1 scene with extreme cloud contamination (`AKP00024fs`, mean brightness > 180).
          - 6 scenes with near-zero contrast / sensor saturation (std dev < 5.0).
          - 16 scenes lacking any consensus annotations at T ≥ 4.

        - **Empirical Results (13 Held-Out Test Scenes):**
          - Test Dice: **0.2456 → 0.4522** (+84% relative gain).
          - Test IoU: **0.1616 → 0.3227** (2× spatial overlap).
          - False Positive Rate: **0.1467 → 0.0144** (10× reduction).
          - Aggregate Extent Over-prediction: **835% → 58.6%**.

        ### 4. Spatial Pixel Area Approximations & Resampling Distortion

        - **Nominal Landsat 30m grid:** $30\\text{ m} \\times 30\\text{ m} = 900\\text{ m}^2/\\text{px}$.
        - **Raw Floating Forests tiles:** $532 \\times 484$ pixels, ~$11{,}931\\text{ m} \\times 10{,}896\\text{ m}$,
          giving ~$22.4\\text{ m} \\times 22.5\\text{ m} \\approx 505\\text{ m}^2/\\text{px}$.
        - **Model input (256×256):** Bilinear downsampling results in
          ~$46.6\\text{ m} \\times 42.6\\text{ m} \\approx 1{,}984\\text{ m}^2/\\text{px}$ (~10% aspect-ratio distortion).
        - **Approximation Disclaimer:** All area estimates are geometric approximations, NOT
          ground-calibrated ecological biomass measurements. Both estimates are displayed for
          methodological transparency.

        ### 5. Conservation Limitations

        1. **Surface Canopy Only:** Satellite sensors detect only floating surface fronds. Subsurface
           kelp and understory species cannot be observed from space.
        2. **Citizen-Science Labels:** Annotations represent polygon consensus from Zooniverse volunteers,
           introducing slight human annotation variance.
        3. **Experimental Nature:** All AI predictions are research models. They should not be used as
           the sole basis for regulatory marine conservation decisions without ground-truth verification.
        """
    )
