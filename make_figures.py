"""Membuat gambar untuk laporan & slide.

  fig_class_distribution.png   jumlah citra per kelas (train/test)
  fig_samples.png              contoh satu citra per kelas
  fig_preprocessing.png        asli -> denoise -> CLAHE -> mask -> hasil segmentasi
  fig_class_profiles.png       profil rata-rata hue & LBP per kelas (alasan warna+tekstur membantu)
"""
import argparse
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import DATA_DIR, RANDOM_STATE, RESULTS_DIR
from data_utils import imread, load_dataset
from extract_features import extract_split
from preprocessing import Variant, apply_mask_white, mask_cache_path, preprocess

V_FULL = Variant(True, True, True)


def bgr2rgb(x):
    return x[..., ::-1]


def fig_distribution(ds):
    cls = ds["class_names"]
    ctr, cte = Counter(ds["train"][1]), Counter(ds["test"][1])
    x = np.arange(len(cls))
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(x - 0.2, [ctr[c] for c in cls], 0.4, label="Train")
    ax.bar(x + 0.2, [cte[c] for c in cls], 0.4, label="Test")
    ax.set_xticks(x, cls, rotation=45, ha="right")
    ax.set_ylabel("Jumlah citra")
    ax.legend()
    ax.set_title("Distribusi citra per kelas")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig_class_distribution.png", dpi=150)
    plt.close(fig)


def fig_samples(ds):
    paths, labels = ds["train"]
    cls = ds["class_names"]
    cols = 5
    rows = int(np.ceil(len(cls) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, c in zip(axes, cls):
        for p, l in zip(paths, labels):
            if l == c:
                img = imread(p)
                if img is not None:
                    ax.imshow(bgr2rgb(img))
                    ax.set_title(c, fontsize=10)
                    break
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig_samples.png", dpi=130)
    plt.close(fig)


def fig_preprocessing(ds, n):
    paths, labels = ds["test"]
    rng = np.random.RandomState(RANDOM_STATE)
    idx = rng.choice(len(paths), size=min(n, len(paths)), replace=False)
    titles = ["Asli (256x256)", "Denoise (Gaussian)", "CLAHE", "Mask GrabCut+morfologi", "Hasil segmentasi"]
    fig, axes = plt.subplots(len(idx), 5, figsize=(13, 2.7 * len(idx)))
    axes = np.atleast_2d(axes)
    for r, i in enumerate(idx):
        img = imread(paths[i])
        if img is None:
            continue
        proc, mask, st = preprocess(img, V_FULL, mask_cache=mask_cache_path(paths[i]))
        panels = [bgr2rgb(st["resized"]), bgr2rgb(st["denoised"]), bgr2rgb(st["enhanced"]),
                  mask * 255, bgr2rgb(apply_mask_white(proc, mask))]
        for c, pnl in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(pnl, cmap="gray" if pnl.ndim == 2 else None)
            ax.axis("off")
            if r == 0:
                ax.set_title(titles[c], fontsize=10)
        axes[r, 0].text(-0.05, 0.5, labels[i], transform=axes[r, 0].transAxes,
                        rotation=90, va="center", ha="right", fontsize=10)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig_preprocessing.png", dpi=130)
    plt.close(fig)


def fig_profiles(ds, n_jobs):
    paths, labels = ds["train"]
    valid, fb = extract_split(paths, "train", V_FULL, n_jobs=n_jobs)
    y = np.array([l for l, v in zip(labels, valid) if v])
    hue = fb["color_hsv"][:, :128].reshape(-1, 8, 4, 4).sum(axis=(2, 3))   # marginal hue (8 bin)
    lbp = fb["lbp"][:, :10]                                                 # LBP (P=8,R=1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for c in ds["class_names"]:
        axes[0].plot(hue[y == c].mean(axis=0), marker="o", label=c)
        axes[1].plot(lbp[y == c].mean(axis=0), marker="o", label=c)
    axes[0].set_title("Rata-rata histogram Hue per kelas (8 bin)")
    axes[0].set_xlabel("Bin hue")
    axes[1].set_title("Rata-rata histogram LBP uniform (P=8, R=1) per kelas")
    axes[1].set_xlabel("Pola LBP")
    axes[1].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig_class_profiles.png", dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--n-examples", type=int, default=5)
    args = ap.parse_args()
    ds = load_dataset(args.data_dir)
    fig_distribution(ds)
    fig_samples(ds)
    fig_preprocessing(ds, args.n_examples)
    fig_profiles(ds, args.n_jobs)
    print(f"Gambar tersimpan di {RESULTS_DIR}")


if __name__ == "__main__":
    main()
