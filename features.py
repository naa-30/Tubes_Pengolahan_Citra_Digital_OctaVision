"""Ekstraksi fitur WARNA dan TEKSTUR.

Blok fitur:
  color_hsv : histogram HSV 8x4x4 (128) + color moments mean/std/skew per kanal (9)  = 137
  color_rgb : histogram RGB 8x8x8 (512)  -> dipakai BASELINE
  glcm      : 6 properti GLCM x 2 jarak (rerata 4 arah)                              = 12
  lbp       : histogram LBP uniform (P=8,R=1)=10  +  (P=16,R=2)=18                   = 28
Semua statistik dihitung HANYA pada area makanan (mask).
"""
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

from config import (GLCM_CROP_SIZE, GLCM_DISTANCES, GLCM_LEVELS, HSV_BINS,
                    LBP_CONFIGS, RGB_BINS)

BLOCKS = ["color_hsv", "color_rgb", "glcm", "lbp"]
GLCM_PROPS = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]


def color_hsv(img_bgr, mask):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    m = (mask > 0).astype(np.uint8) * 255
    hist = cv2.calcHist([hsv], [0, 1, 2], m, list(HSV_BINS),
                        [0, 180, 0, 256, 0, 256]).flatten()
    hist = hist / (hist.sum() + 1e-8)
    px = hsv[mask > 0].astype(np.float64) / np.array([180.0, 255.0, 255.0])
    mean = px.mean(axis=0)
    std = px.std(axis=0)
    skew = np.cbrt(((px - mean) ** 3).mean(axis=0))
    return np.hstack([hist, mean, std, skew]).astype(np.float32)


def color_rgb(img_bgr, mask):
    m = (mask > 0).astype(np.uint8) * 255
    hist = cv2.calcHist([img_bgr], [0, 1, 2], m, list(RGB_BINS),
                        [0, 256, 0, 256, 0, 256]).flatten()
    return (hist / (hist.sum() + 1e-8)).astype(np.float32)


def _food_crop(gray, mask):
    """Crop bounding box makanan; piksel di luar mask diisi rerata abu-abu makanan
    (agar tidak muncul tepi buatan pada GLCM)."""
    ys, xs = np.where(mask > 0)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop = gray[y0:y1, x0:x1].copy()
    m = mask[y0:y1, x0:x1] > 0
    crop[~m] = int(crop[m].mean())
    return cv2.resize(crop, (GLCM_CROP_SIZE, GLCM_CROP_SIZE), interpolation=cv2.INTER_AREA)


def glcm_feats(gray, mask):
    crop = _food_crop(gray, mask)
    q = (crop // (256 // GLCM_LEVELS)).astype(np.uint8)
    glcm = graycomatrix(q, GLCM_DISTANCES, [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=GLCM_LEVELS, symmetric=True, normed=True)
    feats = [graycoprops(glcm, p).mean(axis=1) for p in GLCM_PROPS]   # rerata atas 4 arah
    return np.nan_to_num(np.hstack(feats)).astype(np.float32)


def lbp_feats(gray, mask):
    out = []
    sel = mask > 0
    for P, R in LBP_CONFIGS:
        lbp = local_binary_pattern(gray, P, R, method="uniform")
        hist = np.bincount(lbp[sel].astype(np.int64), minlength=P + 2).astype(np.float64)
        out.append(hist / (hist.sum() + 1e-8))
    return np.hstack(out).astype(np.float32)


def extract_blocks(img_proc, mask):
    """Hitung semua blok fitur dari citra hasil pra-pengolahan + mask."""
    gray = cv2.cvtColor(img_proc, cv2.COLOR_BGR2GRAY)
    return {
        "color_hsv": color_hsv(img_proc, mask),
        "color_rgb": color_rgb(img_proc, mask),
        "glcm": glcm_feats(gray, mask),
        "lbp": lbp_feats(gray, mask),
    }


def compose(blocks_dict, names):
    """Gabungkan blok fitur terpilih menjadi satu vektor."""
    return np.hstack([blocks_dict[n] for n in names])
