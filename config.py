"""Konfigurasi global proyek: Pengenalan Jenis Makanan Indonesia
berdasarkan Warna dan Tekstur (Tugas Besar PCD, IF25-40410).

Jika Anda mengubah parameter di bawah ini, HAPUS folder `cache/`
agar fitur dihitung ulang.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"          # taruh dataset hasil unduhan/ekstrak di sini
CACHE_DIR = ROOT / "cache"        # mask segmentasi & fitur (otomatis dibuat)
RESULTS_DIR = ROOT / "results"    # tabel, grafik, laporan metrik
MODELS_DIR = ROOT / "models"      # model terlatih untuk aplikasi demo

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
RANDOM_STATE = 42

# --- Pra-pengolahan ---
IMG_SIZE = 256                    # semua citra di-resize ke IMG_SIZE x IMG_SIZE
DENOISE_KSIZE = 5                 # kernel Gaussian blur (ganjil)
CLAHE_CLIP = 2.0
CLAHE_TILE = (8, 8)

# --- Segmentasi (GrabCut) ---
GRABCUT_ITERS = 3
GRABCUT_MARGIN = 0.08             # kotak awal GrabCut = citra dikurangi margin 8%
MIN_FG_RATIO = 0.10               # jika mask < 10% luas citra -> dianggap gagal, pakai seluruh citra

# --- Fitur warna ---
HSV_BINS = (8, 4, 4)              # H, S, V  -> 128 dimensi
RGB_BINS = (8, 8, 8)              # dipakai baseline -> 512 dimensi

# --- Fitur tekstur ---
GLCM_LEVELS = 32                  # kuantisasi tingkat keabuan sebelum GLCM
GLCM_DISTANCES = [1, 3]
GLCM_CROP_SIZE = 128              # area makanan di-resize ke ukuran ini sebelum GLCM
LBP_CONFIGS = [(8, 1), (16, 2)]   # (jumlah titik P, radius R)

for _d in (CACHE_DIR, RESULTS_DIR, MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)
