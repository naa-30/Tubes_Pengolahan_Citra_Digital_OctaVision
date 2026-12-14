"""Aplikasi demo (Streamlit): unggah foto makanan -> pra-pengolahan -> segmentasi -> prediksi.

Jalankan (setelah train_eval.py menghasilkan models/proposed_svm.joblib):
    streamlit run app.py
"""
import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from config import MODELS_DIR
from features import compose, extract_blocks
from preprocessing import Variant, apply_mask_white, preprocess

st.set_page_config(page_title="Pengenalan Makanan Indonesia", page_icon="🍜", layout="wide")


@st.cache_resource
def load_bundle():
    path = MODELS_DIR / "proposed_svm.joblib"
    if not path.exists():
        return None
    return joblib.load(path)


def bgr2rgb(x):
    return cv2.cvtColor(x, cv2.COLOR_BGR2RGB)


st.title("🍜 Pengenalan Jenis Makanan Indonesia")
st.caption("Pengolahan Citra Digital — fitur warna (HSV) dan tekstur (GLCM, LBP) + SVM")

bundle = load_bundle()
if bundle is None:
    st.error("Model belum ada. Jalankan `python train_eval.py` terlebih dahulu.")
    st.stop()

model = bundle["model"]
variant = Variant(**bundle["variant"])
blocks = bundle["blocks"]

with st.sidebar:
    st.header("Tentang")
    st.write("Alur: resize → denoise (Gaussian) → CLAHE → segmentasi GrabCut + morfologi → "
             "ekstraksi fitur warna & tekstur pada area makanan → klasifikasi SVM.")
    st.write("Kelas: " + ", ".join(bundle["class_names"]))
    topk = st.slider("Tampilkan top-k prediksi", 1, 5, 3)

up = st.file_uploader("Unggah foto makanan (JPG/PNG)", type=["jpg", "jpeg", "png", "webp", "bmp"])
if up is None:
    st.info("Unggah sebuah foto makanan untuk memulai.")
    st.stop()

img = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_COLOR)
if img is None:
    st.error("Berkas tidak dapat dibaca sebagai citra.")
    st.stop()

with st.spinner("Memproses..."):
    proc, mask, steps = preprocess(img, variant)
    x = compose(extract_blocks(proc, mask), blocks).reshape(1, -1)
    proba = model.predict_proba(x)[0]
    classes = model.classes_

order = np.argsort(proba)[::-1][:topk]

c1, c2, c3, c4 = st.columns(4)
c1.image(bgr2rgb(steps["resized"]), caption="1. Citra masukan (256x256)", use_container_width=True)
c2.image(bgr2rgb(steps["enhanced"]), caption="2. Denoise + CLAHE", use_container_width=True)
c3.image(mask * 255, caption="3. Mask segmentasi", use_container_width=True)
c4.image(bgr2rgb(apply_mask_white(proc, mask)), caption="4. Area makanan", use_container_width=True)

st.subheader(f"Prediksi: **{classes[order[0]]}** ({proba[order[0]] * 100:.1f}%)")
if proba[order[0]] < 0.4:
    st.warning("Tingkat keyakinan rendah — hasil mungkin kurang tepat "
               "(latar ramai, pencahayaan ekstrem, atau jenis makanan di luar 10 kelas).")
df = pd.DataFrame({"Kelas": classes[order], "Probabilitas (%)": np.round(proba[order] * 100, 2)})
col_a, col_b = st.columns([1, 2])
col_a.dataframe(df, hide_index=True, use_container_width=True)
col_b.bar_chart(df.set_index("Kelas"))

with st.expander("Lihat histogram fitur"):
    b = extract_blocks(proc, mask)
    h = b["color_hsv"][:128].reshape(8, 4, 4).sum(axis=(1, 2))
    st.write("Histogram Hue (8 bin)")
    st.bar_chart(pd.DataFrame({"Hue": h}))
    st.write("Histogram LBP uniform (P=8, R=1)")
    st.bar_chart(pd.DataFrame({"LBP": b["lbp"][:10]}))
