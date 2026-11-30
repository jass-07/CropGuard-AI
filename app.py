# ============================================================
# CROPGUARD AI
# Consistent crop damage classification for insurance and relief
# Upload an image -> damage %, severity, estimated claim, report
# ============================================================

import html
import json
import os
from datetime import datetime

import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd

from PIL import Image
from tensorflow.keras import layers
from tensorflow.keras.models import load_model


# ============================================================
# SETTINGS (edit these to match your policy)
# ============================================================

INSURED_AMOUNT = 100000   # sum insured in rupees used for the claim estimate
MIN_DAMAGE = 25           # minimum damage % needed before a claim applies
MIN_CONFIDENCE = 60       # below this confidence the result is "Uncertain"


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="CropGuard AI",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ============================================================
# CUSTOM CBAM LAYERS (must match the training code)
# ============================================================

@tf.keras.utils.register_keras_serializable()
class ChannelAverage(layers.Layer):

    def call(self, inputs):
        return tf.reduce_mean(inputs, axis=-1, keepdims=True)


@tf.keras.utils.register_keras_serializable()
class ChannelMaximum(layers.Layer):

    def call(self, inputs):
        return tf.reduce_max(inputs, axis=-1, keepdims=True)


# ============================================================
# MODEL
# ============================================================

@st.cache_resource
def load_crop_model():

    return load_model(
        "crop_damage_model.keras",
        custom_objects={
            "ChannelAverage": ChannelAverage,
            "ChannelMaximum": ChannelMaximum
        }
    )


# ============================================================
# GRAD-CAM  (finds WHERE the model sees damage)
# ============================================================

def find_last_feature_layer(model):
    """Last layer that outputs a spatial feature map (H, W, C>8)."""

    for layer in reversed(model.layers):

        try:
            shape = layer.output.shape
        except Exception:
            continue

        if len(shape) == 4 and shape[-1] is not None and shape[-1] > 8:
            return layer.name

    return None


def make_damage_heatmap(model, image_batch, layer_name):
    """
    Grad-CAM for the DAMAGED class.
    The model outputs P(non-damaged), so damaged score = 1 - output.
    Returns a small heatmap scaled to 0..1.
    """

    grad_model = tf.keras.models.Model(
        model.inputs,
        [model.get_layer(layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:

        feature_map, output = grad_model(image_batch)
        damaged_score = 1.0 - output[:, 0]

    grads = tape.gradient(damaged_score, feature_map)

    weights = tf.reduce_mean(grads, axis=(1, 2))

    cam = tf.reduce_sum(
        feature_map * weights[:, tf.newaxis, tf.newaxis, :],
        axis=-1
    )[0]

    cam = tf.nn.relu(cam).numpy()

    if cam.max() > 0:
        cam = cam / cam.max()

    return cam


def damaged_area_and_overlay(image, cam, sensitivity):
    """
    Upsample the heatmap to the photo size, mark the hot area in red
    and return (damaged area %, overlay image).
    """

    heat = Image.fromarray(np.uint8(cam * 255)).resize(
        image.size,
        Image.BILINEAR
    )

    heat = np.array(heat, dtype=np.float32) / 255.0

    mask = heat >= sensitivity

    area_percent = float(mask.mean() * 100)

    base = np.array(image, dtype=np.float32)
    red = np.array([220, 38, 38], dtype=np.float32)

    blended = base.copy()
    blended[mask] = 0.55 * base[mask] + 0.45 * red

    overlay = Image.fromarray(blended.astype(np.uint8))

    return area_percent, overlay


# ============================================================
# HELPERS
# ============================================================

def severity_label(damage_percent):

    if damage_percent < 25:
        return "Low"
    if damage_percent < 50:
        return "Moderate"
    if damage_percent < 75:
        return "Severe"
    return "Critical"


def build_report(data):
    """Standard assessment report as a downloadable HTML file."""

    rows = [
        ("Image", html.escape(data["file"])),
        ("Date", data["date"]),
        ("Prediction", data["status"]),
        ("Model confidence", f'{data["confidence"]:.2f}%'),
        ("Estimated damaged area", f'{data["damage"]:.1f}%'),
        ("Severity", data["severity"]),
        ("Insured amount", f'₹{data["insured"]:,.0f}'),
        ("Minimum damage to qualify", f'{data["minimum"]}%'),
        ("Estimated claim (demo)", f'₹{data["claim"]:,.0f}'),
    ]

    table_rows = "".join(
        f'<tr><td style="padding:8px 14px;border:1px solid #ddd;'
        f'color:#55655c;">{k}</td>'
        f'<td style="padding:8px 14px;border:1px solid #ddd;'
        f'font-weight:600;color:#17261f;">{v}</td></tr>'
        for k, v in rows
    )

    return (
        '<html><body style="font-family:Arial,sans-serif;'
        'max-width:680px;margin:40px auto;color:#17261f;">'
        '<h1 style="color:#14342a;">CropGuard AI - Crop Damage '
        'Assessment Report</h1>'
        f'<table style="border-collapse:collapse;width:100%;">'
        f'{table_rows}</table>'
        '<p style="margin-top:24px;font-size:13px;color:#55655c;">'
        'Prototype disclaimer: the damaged area is estimated from the '
        'model\'s attention map (Grad-CAM) and is not a measured field '
        'survey. The claim amount is a demonstration estimate, not an '
        'official insurance settlement.</p></body></html>'
    )


# ============================================================
# STYLING
# ============================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Inter:wght@400;500;600&display=swap');

    [data-testid="stSidebar"],
    [data-testid="stSidebarCollapsedControl"],
    [data-testid="collapsedControl"],
    [data-testid="stSidebarNav"] { display: none !important; }

    .stApp { background-color: #f7f5ee; }

    .block-container {
        max-width: 1100px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    header[data-testid="stHeader"] { background: transparent; }

    .stApp {
        font-family: 'Inter', sans-serif;
    }

    .stApp p, .stApp li, .stApp label,
    .stApp span:not([data-testid="stIconMaterial"]),
    .stApp div[data-testid="stMarkdownContainer"],
    .stApp [data-testid="stWidgetLabel"] p {
        color: #17261f;
    }

    /* Keep Streamlit's icon font so icons do not show as text */
    [data-testid="stIconMaterial"],
    .material-symbols-rounded,
    .material-icons {
        font-family: 'Material Symbols Rounded', 'Material Icons' !important;
    }

    .stApp h1, .stApp h2, .stApp h3, .stApp h4 {
        font-family: 'Fraunces', serif;
        color: #14342a;
        letter-spacing: -0.01em;
    }

    .stApp [data-testid="stCaptionContainer"],
    .stApp [data-testid="stCaptionContainer"] p { color: #55655c; }

    .hero {
        background: #14342a;
        border-radius: 20px;
        padding: 44px 48px;
        margin-bottom: 28px;
        border-bottom: 6px solid #e0a93b;
    }
    .hero h1, .hero p {
        color: #ffffff !important;
        font-family: 'Fraunces', serif;
    }
    .hero h1 { font-size: 44px; font-weight: 700; margin: 0 0 8px 0; padding: 0; }
    .hero p {
        font-family: 'Inter', sans-serif;
        font-size: 17px;
        color: #d6e3da !important;
        margin: 0;
        max-width: 640px;
        line-height: 1.55;
    }

    [data-testid="stVerticalBlockBorderWrapper"] {
        background: #ffffff;
        border: 1px solid #e3e0d4 !important;
        border-radius: 16px !important;
        box-shadow: 0 1px 2px rgba(20, 52, 42, 0.05);
    }

    .stNumberInput input { color: #17261f !important; background: #ffffff !important; }

    [data-testid="stFileUploaderDropzone"] {
        background: #f7f5ee;
        border: 1.5px dashed #14342a;
        border-radius: 12px;
    }
    [data-testid="stFileUploaderDropzone"] * { color: #17261f !important; }
    [data-testid="stFileUploaderDropzone"] button {
        background: #14342a !important;
        border: none;
    }
    [data-testid="stFileUploaderDropzone"] button * { color: #ffffff !important; }

    .stDownloadButton button {
        background: #14342a;
        border: none;
        border-radius: 10px;
        padding: 10px 22px;
    }
    .stDownloadButton button * { color: #ffffff !important; }

    .verdict { border-radius: 14px; padding: 20px 24px; margin-bottom: 18px; }
    .verdict .title {
        font-family: 'Fraunces', serif;
        font-size: 28px;
        font-weight: 700;
        margin: 0;
    }
    .verdict .sub { margin: 4px 0 0 0; font-size: 15px; }
    .verdict.bad { background: #fbe9e7; border-left: 6px solid #b3261e; }
    .verdict.bad .title, .verdict.bad .sub { color: #8c1d18 !important; }
    .verdict.warn { background: #fdf3dc; border-left: 6px solid #b7791f; }
    .verdict.warn .title, .verdict.warn .sub { color: #7a4f0e !important; }
    .verdict.good { background: #e5f2e9; border-left: 6px solid #2e7d4f; }
    .verdict.good .title, .verdict.good .sub { color: #1d5535 !important; }

    .tile {
        background: #f7f5ee;
        border: 1px solid #e3e0d4;
        border-radius: 12px;
        padding: 16px 18px;
        margin-bottom: 12px;
    }
    .tile .tile-label { font-size: 13px; color: #55655c !important; margin: 0 0 2px 0; }
    .tile .tile-value {
        font-family: 'Fraunces', serif;
        font-size: 26px;
        font-weight: 700;
        color: #14342a !important;
        margin: 0;
    }
    .tile.claim { background: #14342a; border-color: #14342a; }
    .tile.claim .tile-label { color: #d6e3da !important; }
    .tile.claim .tile-value { color: #e0a93b !important; }

    .bar-track {
        background: #e3e0d4;
        border-radius: 999px;
        height: 12px;
        overflow: hidden;
        margin: 8px 0 6px 0;
    }
    .bar-fill { height: 100%; border-radius: 999px; }

    .step h4 { margin: 0 0 6px 0; font-size: 19px; }
    .step p { margin: 0; color: #55655c !important; line-height: 1.55; }

    hr { border-color: #e3e0d4 !important; }
    .stAlert p { color: #17261f !important; }
    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# HEADER
# ============================================================

st.markdown(
    """
    <div class="hero">
        <h1>🌾 CropGuard AI</h1>
        <p>Upload a photo of a crop to see how much of it is damaged
        and the insurance claim that could apply.</p>
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# INPUTS
# ============================================================

with st.container(border=True):

    st.subheader("Upload crop image")

    uploaded_file = st.file_uploader(
        "Choose a crop image",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed"
    )

    with st.expander("Advanced settings"):

        sensitivity = st.slider(
            "Heatmap sensitivity",
            min_value=0.30,
            max_value=0.80,
            value=0.50,
            step=0.05,
            help="Lower values mark a larger area as damaged."
        )

        layer_override = st.text_input(
            "Grad-CAM layer name (leave empty to detect automatically)",
            value=""
        )


insured_amount = INSURED_AMOUNT
min_damage = MIN_DAMAGE

st.write("")


# ============================================================
# MAIN APPLICATION
# ============================================================

if uploaded_file is None:

    st.subheader("How it works")

    col1, col2, col3 = st.columns(3, gap="medium")

    steps = [
        ("📷 Upload", "Add a clear, well-lit photo of the crop."),
        ("🤖 Analyze", "The model classifies the crop and highlights the damaged area."),
        ("📊 Claim", "See the damage percentage, severity, estimated claim and a report."),
    ]

    for column, (title, text) in zip((col1, col2, col3), steps):

        with column:

            with st.container(border=True):

                st.markdown(
                    f'<div class="step"><h4>{title}</h4>'
                    f'<p>{text}</p></div>',
                    unsafe_allow_html=True
                )

else:

    image = Image.open(uploaded_file).convert("RGB")

    try:

        with st.spinner("Analyzing crop image..."):

            model = load_crop_model()

            # ---- Preprocess (same as training pipeline) ----
            resized = image.resize((224, 224))

            batch = np.expand_dims(
                np.array(resized, dtype=np.float32),
                axis=0
            )

            # ---- Classify ----
            # Average the original with flipped copies so one odd
            # angle cannot flip the result (test-time augmentation).
            views = np.concatenate(
                [batch, batch[:, :, ::-1, :], batch[:, ::-1, :, :]],
                axis=0
            )

            prediction = float(
                np.mean(model.predict(views, verbose=0)[:, 0])
            )

            if prediction >= 0.5:
                status = "Non-Damaged"
                confidence = prediction * 100
            else:
                status = "Damaged"
                confidence = (1 - prediction) * 100

            # Low-confidence images are sent for manual inspection
            if confidence < MIN_CONFIDENCE:
                status = "Uncertain"

            # ---- Locate and measure the damage ----
            overlay = None
            method_note = None

            if status == "Damaged":

                try:

                    layer_name = (
                        layer_override.strip()
                        or find_last_feature_layer(model)
                    )

                    cam = make_damage_heatmap(model, batch, layer_name)

                    damage_percent, overlay = damaged_area_and_overlay(
                        image, cam, sensitivity
                    )

                except Exception:

                    # Fallback: use model confidence as the damage estimate
                    damage_percent = confidence
                    method_note = (
                        "The damaged-area map could not be generated for this "
                        "model, so the damage figure is based on model "
                        "confidence instead."
                    )

            else:

                damage_percent = 0.0

            severity = (
                severity_label(damage_percent)
                if status == "Damaged" else "None"
            )

            # ---- Claim ----
            qualifies = (
                status == "Damaged" and damage_percent >= min_damage
            )

            claim = (
                insured_amount * damage_percent / 100
                if qualifies else 0
            )

    except Exception as error:

        st.error("Unable to process the image.")
        st.exception(error)
        st.stop()

    # --------------------------------------------------------
    # IMAGES
    # --------------------------------------------------------

    left, right = st.columns(2, gap="large")

    with left:

        with st.container(border=True):

            st.subheader("Uploaded image")
            st.image(image, use_container_width=True)
            st.caption(f"File: {uploaded_file.name}")

    with right:

        with st.container(border=True):

            st.subheader("Damaged areas")

            if overlay is not None:
                st.image(overlay, use_container_width=True)
                st.caption("Red marks the regions the model links to damage.")
            elif status == "Non-Damaged":
                st.image(image, use_container_width=True)
                st.caption("No damaged regions found.")
            elif status == "Uncertain":
                st.image(image, use_container_width=True)
                st.caption("No damage map: the model is not confident enough.")
            else:
                st.image(image, use_container_width=True)
                st.caption("Damage map unavailable for this image.")

    st.write("")

    # --------------------------------------------------------
    # RESULT
    # --------------------------------------------------------

    with st.container(border=True):

        st.subheader("Assessment result")

        if status == "Damaged":

            st.markdown(
                f'<div class="verdict bad">'
                f'<p class="title">⚠️ Crop damage detected</p>'
                f'<p class="sub">{damage_percent:.1f}% of the crop appears '
                f'damaged. Severity: {severity}.</p></div>',
                unsafe_allow_html=True
            )
            bar_color = "#b3261e"

        elif status == "Non-Damaged":

            st.markdown(
                '<div class="verdict good">'
                '<p class="title">✅ Crop appears healthy</p>'
                '<p class="sub">No damage detected, so no claim applies.</p>'
                '</div>',
                unsafe_allow_html=True
            )
            bar_color = "#2e7d4f"

        else:

            st.markdown(
                '<div class="verdict warn">'
                '<p class="title">❓ Result unclear</p>'
                '<p class="sub">The model is not confident enough. Please '
                'retake the photo or arrange a manual inspection.</p>'
                '</div>',
                unsafe_allow_html=True
            )
            bar_color = "#b7791f"

        if method_note:
            st.warning(method_note)

        t1, t2, t3, t4 = st.columns(4)

        tiles = [
            (t1, "Prediction", status, ""),
            (t2, "Confidence", f"{confidence:.1f}%", ""),
            (t3, "Damage", f"{damage_percent:.1f}%", ""),
            (t4, "Estimated claim", f"₹{claim:,.0f}", "claim"),
        ]

        for column, label, value, extra in tiles:

            with column:

                st.markdown(
                    f'<div class="tile {extra}">'
                    f'<p class="tile-label">{label}</p>'
                    f'<p class="tile-value">{value}</p></div>',
                    unsafe_allow_html=True
                )

        st.markdown(
            f'<p class="tile-label" style="margin-bottom:0;">'
            f'Damage level</p>'
            f'<div class="bar-track"><div class="bar-fill" '
            f'style="width:{min(max(damage_percent, 0), 100):.1f}%;'
            f'background:{bar_color};"></div></div>',
            unsafe_allow_html=True
        )

        # ---- Plain-language claim explanation ----
        if status == "Non-Damaged":

            st.write("The model found no crop damage in this image.")

        elif status == "Uncertain":

            st.write(
                f"Confidence is {confidence:.1f}%, below the "
                f"{MIN_CONFIDENCE}% needed, so no claim is estimated."
            )

        elif qualifies:

            st.write(
                f"Estimated claim = ₹{insured_amount:,.0f} × "
                f"{damage_percent:.1f}% = **₹{claim:,.0f}**."
            )

        else:

            st.write(
                f"Estimated damage ({damage_percent:.1f}%) is below the "
                f"{min_damage}% minimum, so no claim is estimated."
            )

        # ---- Report download ----
        report = build_report({
            "file": uploaded_file.name,
            "date": datetime.now().strftime("%d %b %Y, %H:%M"),
            "status": status,
            "confidence": confidence,
            "damage": damage_percent,
            "severity": severity,
            "insured": insured_amount,
            "minimum": min_damage,
            "claim": claim,
        })

        st.download_button(
            "Download assessment report",
            data=report,
            file_name="cropguard_report.html",
            mime="text/html"
        )


# ============================================================
# MODEL PERFORMANCE (from metrics.json made by evaluate_model.py)
# ============================================================

st.write("")

st.subheader("Model performance")

if os.path.exists("metrics.json"):

    with open("metrics.json") as f:
        m = json.load(f)

    perf = [
        ("Accuracy", f"{m['accuracy'] * 100:.2f}%"),
        ("Precision", f"{m['precision'] * 100:.2f}%"),
        ("Recall", f"{m['recall'] * 100:.2f}%"),
        ("F1-score", f"{m['f1'] * 100:.2f}%"),
        ("ROC-AUC", f"{m['roc_auc']:.4f}"),
    ]

    for column, (label, value) in zip(st.columns(5, gap="small"), perf):

        with column:

            st.markdown(
                f'<div class="tile"><p class="tile-label">{label}</p>'
                f'<p class="tile-value">{value}</p></div>',
                unsafe_allow_html=True
            )

    cm_col, roc_col = st.columns(2, gap="large")

    with cm_col:

        with st.container(border=True):

            st.markdown("#### Confusion matrix")

            cell = (
                "padding:14px;border:1px solid #e3e0d4;"
                "text-align:center;color:#17261f;"
            )

            head = cell + "background:#f7f5ee;color:#55655c;font-size:13px;"

            good = cell + (
                "background:#e5f2e9;font-weight:700;font-size:22px;"
            )

            bad = cell + (
                "background:#fbe9e7;font-weight:700;font-size:22px;"
            )

            st.markdown(
                f'<table style="border-collapse:collapse;width:100%;">'
                f'<tr><td style="{head}"></td>'
                f'<td style="{head}">Predicted Damaged</td>'
                f'<td style="{head}">Predicted Non-Damaged</td></tr>'
                f'<tr><td style="{head}">Actual Damaged</td>'
                f'<td style="{good}">{m["tp"]:,}</td>'
                f'<td style="{bad}">{m["fn"]:,}</td></tr>'
                f'<tr><td style="{head}">Actual Non-Damaged</td>'
                f'<td style="{bad}">{m["fp"]:,}</td>'
                f'<td style="{good}">{m["tn"]:,}</td></tr></table>',
                unsafe_allow_html=True
            )

            st.caption(
                f"Evaluated on {m['images']:,} test images. "
                "Damaged is the positive class."
            )

    with roc_col:

        with st.container(border=True):

            st.markdown("#### ROC curve")

            roc = pd.DataFrame(
                {"True positive rate": m["tpr"]},
                index=pd.Index(m["fpr"], name="False positive rate")
            )

            st.line_chart(roc, height=230)

            st.caption(f"Area under the curve (AUC): {m['roc_auc']:.4f}")

else:

    st.info(
        "Performance metrics are not available yet. Run "
        "`python evaluate_model.py path/to/test_folder` next to this file "
        "to create metrics.json, then refresh this page."
    )


# ============================================================
# MODEL INFORMATION
# ============================================================

st.write("")

st.subheader("About the model")

info = [
    ("Backbone", "EfficientNet-B0"),
    ("Attention", "CBAM"),
    ("Task", "Binary classification"),
    ("Explainability", "Grad-CAM"),
]

for column, (label, value) in zip(st.columns(4, gap="medium"), info):

    with column:

        st.markdown(
            f'<div class="tile"><p class="tile-label">{label}</p>'
            f'<p class="tile-value" style="font-size:18px;">{value}</p></div>',
            unsafe_allow_html=True
        )


# ============================================================
# DISCLAIMER
# ============================================================

st.divider()

st.caption(
    "Prototype disclaimer: the model classifies each image as damaged or "
    "non-damaged. The damage percentage is estimated from the area the "
    "model's Grad-CAM attention map links to damage, so it is an indicator, "
    "not a measured field survey. The claim amount is a demonstration "
    "estimate, not an official insurance settlement."
)

st.caption(
    "🌾 CropGuard AI | Consistent Crop Damage Classification "
    "for Insurance and Relief"
)