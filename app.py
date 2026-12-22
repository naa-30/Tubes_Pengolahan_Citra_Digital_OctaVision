"""Aplikasi demo (Streamlit): unggah foto makanan -> pra-pengolahan -> segmentasi -> prediksi.

Jalankan (setelah train_eval.py menghasilkan models/proposed_svm.joblib):
    streamlit run app.py
"""
import time

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from config import MODELS_DIR
from features import compose, extract_blocks
from preprocessing import Variant, apply_mask_white, preprocess

st.set_page_config(
    page_title="OctaVision — Pengenalan Makanan Indonesia",
    page_icon="🍜",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Minimal, clean styling ---
st.markdown(
    """
    <style>
        .block-container { padding-top: 1.8rem; padding-bottom: 2rem; }
        .hero-card {
            padding: 1.25rem 1.5rem;
            border-radius: 14px;
            border: 1px solid rgba(128, 128, 128, 0.25);
            background: linear-gradient(135deg, rgba(255, 140, 66, 0.12), rgba(255, 140, 66, 0.02));
            margin-bottom: 1rem;
        }
        .hero-label {
            font-size: 0.85rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            opacity: 0.75;
            margin-bottom: 0.2rem;
        }
        .hero-title {
            font-size: 2rem;
            font-weight: 700;
            margin: 0;
            line-height: 1.2;
        }
        .pill {
            display: inline-block;
            padding: 0.2rem 0.65rem;
            margin: 0.15rem 0.2rem 0.15rem 0;
            border-radius: 999px;
            font-size: 0.8rem;
            border: 1px solid rgba(128, 128, 128, 0.3);
            background: rgba(128, 128, 128, 0.08);
        }
        .stImage img { border-radius: 10px; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_bundle():
    path = MODELS_DIR / "proposed_svm.joblib"
    if not path.exists():
        return None
    return joblib.load(path)


def bgr2rgb(x):
    return cv2.cvtColor(x, cv2.COLOR_BGR2RGB)


def fmt_class(name):
    return name.replace("_", " ").title()


bundle = load_bundle()
if bundle is None:
    st.error("Model belum ada. Jalankan `python train_eval.py` terlebih dahulu.")
    st.stop()

model = bundle["model"]
variant = Variant(**bundle["variant"])
blocks = bundle["blocks"]
class_names = bundle["class_names"]

# --- Sidebar ---
with st.sidebar:
    st.markdown("## 🍜 OctaVision")
    st.caption("Tugas Besar Pengolahan Citra Digital (IF25-40410) — Kelas RB")
    st.divider()

    st.markdown("**Alur Pipeline**")
    st.markdown(
        "1. Resize (`256×256`)\n"
        "2. Gaussian Blur (`5×5`)\n"
        "3. CLAHE (kanal **L** pada LAB)\n"
        "4. GrabCut + Morfologi\n"
        "5. Ekstraksi **HSV + GLCM + LBP**\n"
        "6. Klasifikasi **SVM (RBF)**"
    )
    st.divider()

    topk = st.slider("Jumlah top-k prediksi", 1, min(10, len(class_names)), 3)
    conf_thresh = st.slider("Batas peringatan keyakinan (%)", 20, 80, 40, step=5) / 100.0
    st.divider()

    st.markdown(f"**Daftar Kelas ({len(class_names)})**")
    pills = "".join(f'<span class="pill">{fmt_class(c)}</span>' for c in class_names)
    st.markdown(pills, unsafe_allow_html=True)

# --- Header ---
st.title("🍜 Pengenalan Jenis Makanan Indonesia")
st.caption("Klasifikasi berbasis fitur warna (HSV) dan tekstur (GLCM + LBP) menggunakan SVM")

up = st.file_uploader(
    "Unggah foto makanan untuk dianalisis (JPG / PNG / WebP)",
    type=["jpg", "jpeg", "png", "webp", "bmp"],
)

if up is None:
    st.info("Unggah sebuah foto makanan di atas untuk melihat proses segmentasi, ekstraksi fitur, dan prediksi.")
    st.stop()

img = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_COLOR)
if img is None:
    st.error("Berkas tidak dapat dibaca sebagai citra.")
    st.stop()

# --- Inference ---
with st.spinner("Menjalankan pipeline pengolahan citra..."):
    t0 = time.perf_counter()
    proc, mask, steps = preprocess(img, variant)
    feat_blocks = extract_blocks(proc, mask)
    x = compose(feat_blocks, blocks).reshape(1, -1)
    proba = model.predict_proba(x)[0]
    elapsed = time.perf_counter() - t0

classes = model.classes_
order = np.argsort(proba)[::-1][:topk]
top_class = fmt_class(classes[order[0]])
top_conf = float(proba[order[0]])
fg_ratio = float(mask.mean() * 100.0)

# --- Hero Result + Metrics ---
col_hero, col_m1, col_m2, col_m3 = st.columns([2.2, 1, 1, 1])

with col_hero:
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-label">Prediksi Teratas</div>
            <div class="hero-title">{top_class}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

col_m1.metric("Keyakinan", f"{top_conf * 100:.1f}%")
col_m2.metric("Waktu Proses", f"{elapsed:.3f} dtk")
col_m3.metric("Area Makanan", f"{fg_ratio:.1f}%")

if top_conf < conf_thresh:
    st.warning(
        f"Tingkat keyakinan di bawah **{conf_thresh * 100:.0f}%** — hasil mungkin kurang akurat "
        "(latar ramai, pencahayaan ekstrem, atau makanan di luar 10 kelas)."
    )

# --- Organized Tabs ---
tab_pipe, tab_pred, tab_feat = st.tabs(
    ["🖼️ Tahapan Pipeline", "📊 Hasil Klasifikasi", "🔬 Analisis Fitur"]
)

with tab_pipe:
    c1, c2, c3, c4 = st.columns(4)
    c1.image(bgr2rgb(steps["resized"]), caption="1. Masukan (256×256)", use_container_width=True)
    c2.image(bgr2rgb(steps["enhanced"]), caption="2. Denoise + CLAHE", use_container_width=True)
    c3.image(mask * 255, caption="3. Mask GrabCut + Morfologi", use_container_width=True)
    c4.image(bgr2rgb(apply_mask_white(proc, mask)), caption="4. Region of Interest (ROI)", use_container_width=True)

with tab_pred:
    df = pd.DataFrame(
        {
            "Kelas": [fmt_class(classes[i]) for i in order],
            "Probabilitas (%)": np.round(proba[order] * 100, 2),
        }
    )
    left, right = st.columns([1.1, 1.4])
    with left:
        st.dataframe(
            df,
            hide_index=True,
            use_container_width=True,
            column_config={
                "Probabilitas (%)": st.column_config.ProgressColumn(
                    "Probabilitas (%)",
                    format="%.2f%%",
                    min_value=0.0,
                    max_value=100.0,
                )
            },
        )
    with right:
        st.bar_chart(df.set_index("Kelas"))

with tab_feat:
    st.caption(f"Total dimensi fitur yang masuk ke SVM: **{x.shape[1]}** (diekstrak hanya dari area mask makanan)")
    f1, f2 = st.columns(2)
    with f1:
        st.markdown("**Histogram Hue (8 bin)**")
        h = feat_blocks["color_hsv"][:128].reshape(8, 4, 4).sum(axis=(1, 2))
        st.bar_chart(pd.DataFrame({"Hue": h}))
    with f2:
        st.markdown("**Histogram LBP Uniform (P=8, R=1)**")
        st.bar_chart(pd.DataFrame({"LBP": feat_blocks["lbp"][:10]}))