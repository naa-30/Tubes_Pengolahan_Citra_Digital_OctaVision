"""Pra-pengolahan & segmentasi citra makanan.

Urutan tahap (masing-masing bisa dimatikan untuk ablasi):
  1. resize                      (selalu)
  2. denoise  : Gaussian blur    (Variant.denoise)
  3. CLAHE    : kontras (kanal L pada ruang warna LAB)   (Variant.clahe)
  4. segmentasi: GrabCut + morfologi (opening, closing) + komponen terbesar + isi lubang
                 (Variant.segment)
"""
import hashlib
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from config import (CACHE_DIR, CLAHE_CLIP, CLAHE_TILE, DENOISE_KSIZE,
                    GRABCUT_ITERS, GRABCUT_MARGIN, IMG_SIZE, MIN_FG_RATIO)


@dataclass(frozen=True)
class Variant:
    """Kombinasi tahap pra-pengolahan yang aktif."""
    denoise: bool = True
    clahe: bool = True
    segment: bool = True

    @property
    def name(self):
        return f"d{int(self.denoise)}c{int(self.clahe)}s{int(self.segment)}"

    def astuple(self):
        return (self.denoise, self.clahe, self.segment)


def resize(img):
    return cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)


def denoise(img):
    return cv2.GaussianBlur(img, (DENOISE_KSIZE, DENOISE_KSIZE), 0)


def apply_clahe(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_TILE)
    return cv2.cvtColor(cv2.merge((clahe.apply(l), a, b)), cv2.COLOR_LAB2BGR)


def grabcut_mask(img):
    """GrabCut dengan kotak awal di tengah citra. Mengembalikan mask biner (0/1)."""
    h, w = img.shape[:2]
    mx, my = int(w * GRABCUT_MARGIN), int(h * GRABCUT_MARGIN)
    rect = (mx, my, w - 2 * mx, h - 2 * my)
    mask = np.zeros((h, w), np.uint8)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(img, mask, rect, bgd, fgd, GRABCUT_ITERS, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return np.ones((h, w), np.uint8)
    return np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)


def clean_mask(fg):
    """Morfologi: opening (buang bintik), closing (tutup celah), komponen terbesar, isi lubang."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        m = (lab == largest).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(m)
    cv2.drawContours(filled, cnts, -1, 1, thickness=cv2.FILLED)
    return filled


def mask_cache_path(path):
    key = hashlib.md5(str(path).encode("utf-8")).hexdigest()
    d = CACHE_DIR / "masks"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{key}.png"


def get_mask(img_resized, cache_path=None):
    """Mask makanan (0/1). Hasil di-cache ke disk agar ablasi tidak mengulang GrabCut."""
    if cache_path is not None and Path(cache_path).exists():
        m = cv2.imread(str(cache_path), cv2.IMREAD_GRAYSCALE)
        if m is not None and m.shape == img_resized.shape[:2]:
            return (m > 0).astype(np.uint8)
    m = clean_mask(grabcut_mask(img_resized))
    if m.mean() < MIN_FG_RATIO:          # segmentasi gagal -> pakai seluruh citra
        m = np.ones_like(m)
    if cache_path is not None:
        cv2.imwrite(str(cache_path), m * 255)
    return m


def preprocess(img_bgr, variant, mask_cache=None):
    """Jalankan pra-pengolahan.

    Mengembalikan (citra_akhir, mask, steps) dengan steps = dict citra tiap tahap
    (berguna untuk visualisasi laporan & aplikasi demo).
    """
    resized = resize(img_bgr)
    mask = get_mask(resized, mask_cache) if variant.segment else np.ones(resized.shape[:2], np.uint8)
    cur = resized
    steps = {"resized": resized}
    if variant.denoise:
        cur = denoise(cur)
    steps["denoised"] = cur
    if variant.clahe:
        cur = apply_clahe(cur)
    steps["enhanced"] = cur
    steps["mask"] = mask
    return cur, mask, steps


def apply_mask_white(img, mask):
    """Tampilan visual: latar di luar mask diputihkan."""
    return np.where(mask[..., None] > 0, img, 255).astype(np.uint8)
