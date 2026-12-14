"""Pelatihan + evaluasi: BASELINE, METODE USULAN, dan ABLASI.

Jalankan:  python train_eval.py
Opsi    :  --drop-leaks   keluarkan citra test yang duplikat dengan train (lihat check_dataset.py)
           --skip-grid    lewati GridSearch (pakai C=10, gamma='scale') -> lebih cepat
           --n-jobs N     jumlah proses paralel (default semua core)

Prinsip: data TEST hanya dipakai untuk evaluasi akhir. Tuning hiperparameter
memakai cross-validation pada data TRAIN.

Keluaran (folder results/ dan models/):
  ablation_results.csv / .md     tabel perbandingan semua eksperimen (masuk ke bab Hasil)
  ablation_chart.png             grafik batang akurasi & F1
  confusion_<eksperimen>.png     confusion matrix baseline & usulan
  report_<eksperimen>.txt        precision/recall/F1 per kelas
  predictions_proposed.csv       prediksi tiap citra test
  failure_cases_proposed.png     contoh kasus gagal (untuk analisis)
  models/proposed_svm.joblib     model untuk aplikasi demo
"""
import argparse
import time
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import DATA_DIR, IMG_SIZE, MODELS_DIR, RANDOM_STATE, RESULTS_DIR
from data_utils import imread, load_dataset
from extract_features import extract_split
from preprocessing import Variant, resize

# SVC(probability=True) memunculkan FutureWarning di scikit-learn >= 1.9; fungsinya tetap berjalan.
warnings.filterwarnings("ignore", category=FutureWarning)

V_FULL = Variant(True, True, True)
V_NONE = Variant(False, False, False)
PROPOSED_BLOCKS = ["color_hsv", "glcm", "lbp"]

# (nama, variant, blok fitur, classifier)
EXPERIMENTS = [
    ("Baseline: histogram RGB + kNN",          V_NONE,                      ["color_rgb"],  "knn"),
    ("Baseline: histogram RGB + SVM",          V_NONE,                      ["color_rgb"],  "svm"),
    ("Usulan (lengkap)",                       V_FULL,                      PROPOSED_BLOCKS, "svm"),
    ("Ablasi: tanpa denoise",                  Variant(False, True, True),  PROPOSED_BLOCKS, "svm"),
    ("Ablasi: tanpa CLAHE",                    Variant(True, False, True),  PROPOSED_BLOCKS, "svm"),
    ("Ablasi: tanpa segmentasi",               Variant(True, True, False),  PROPOSED_BLOCKS, "svm"),
    ("Ablasi: warna saja (HSV)",               V_FULL,                      ["color_hsv"],  "svm"),
    ("Ablasi: tekstur saja (GLCM+LBP)",        V_FULL,                      ["glcm", "lbp"], "svm"),
    ("Ablasi: GLCM saja",                      V_FULL,                      ["glcm"],       "svm"),
    ("Ablasi: LBP saja",                       V_FULL,                      ["lbp"],        "svm"),
    ("Ablasi: RGB menggantikan HSV",           V_FULL,                      ["color_rgb", "glcm", "lbp"], "svm"),
]
MAIN_NAME = "Usulan (lengkap)"
BASELINE_NAME = "Baseline: histogram RGB + kNN"


def slug(name):
    return "".join(c if c.isalnum() else "_" for c in name.lower()).strip("_")


def load_xy(ds, split, variant, blocks, n_jobs, drop=None):
    paths, labels = ds[split]
    valid, fb = extract_split(paths, split, variant, n_jobs=n_jobs)
    kept = [p for p, v in zip(paths, valid) if v]
    y = np.array([l for l, v in zip(labels, valid) if v])
    X = np.hstack([fb[b] for b in blocks])
    if drop:
        keep = np.array([str(p) not in drop for p in kept])
        X, y, kept = X[keep], y[keep], [p for p, k in zip(kept, keep) if k]
    return X, y, kept


def make_clf(kind, C=10, gamma="scale", probability=False):
    if kind == "knn":
        return KNeighborsClassifier(n_neighbors=5)
    return Pipeline([("scaler", StandardScaler()),
                     ("clf", SVC(kernel="rbf", C=C, gamma=gamma,
                                 probability=probability, random_state=RANDOM_STATE))])


def metrics(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return dict(accuracy=accuracy_score(y_true, y_pred), precision_macro=p,
                recall_macro=r, f1_macro=f)


def plot_confusion(y_true, y_pred, classes, title, out):
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    cmn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center",
                    color="white" if cmn[i, j] > 0.5 else "black", fontsize=8)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Label sebenarnya")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def save_failure_grid(paths, y_true, y_pred, out, n=12):
    wrong = [i for i in range(len(y_true)) if y_true[i] != y_pred[i]]
    if not wrong:
        return
    rng = np.random.RandomState(RANDOM_STATE)
    pick = rng.choice(wrong, size=min(n, len(wrong)), replace=False)
    cols = 4
    rows = int(np.ceil(len(pick) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3.3 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, i in zip(axes, pick):
        img = imread(paths[i])
        if img is not None:
            ax.imshow(resize(img)[..., ::-1])
        ax.set_title(f"Asli: {y_true[i]}\nPrediksi: {y_pred[i]}", fontsize=9)
    fig.suptitle("Contoh kasus gagal (metode usulan)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--skip-grid", action="store_true")
    ap.add_argument("--drop-leaks", action="store_true")
    args = ap.parse_args()

    ds = load_dataset(args.data_dir)
    classes = ds["class_names"]
    print(f"Kelas ({len(classes)}): {classes}")
    print(f"Train={len(ds['train'][0])}  Test={len(ds['test'][0])}")

    drop = None
    if args.drop_leaks:
        f = RESULTS_DIR / "test_leak_files.txt"
        if f.exists():
            drop = set(l.strip() for l in f.read_text(encoding="utf-8").splitlines() if l.strip())
            print(f"Mengeluarkan {len(drop)} citra test yang bocor dari train.")
        else:
            print("PERINGATAN: results/test_leak_files.txt tidak ada; jalankan check_dataset.py dulu.")

    # ---- Tuning SVM untuk metode usulan (CV pada TRAIN saja) ----
    Xtr, ytr, _ = load_xy(ds, "train", V_FULL, PROPOSED_BLOCKS, args.n_jobs)
    best = dict(C=10, gamma="scale")
    if not args.skip_grid:
        print("GridSearchCV (3-fold) untuk SVM metode usulan ...")
        gs = GridSearchCV(
            make_clf("svm"),
            {"clf__C": [1, 10, 100], "clf__gamma": ["scale", 0.01, 0.001]},
            scoring="f1_macro", cv=StratifiedKFold(3, shuffle=True, random_state=RANDOM_STATE),
            n_jobs=args.n_jobs)
        gs.fit(Xtr, ytr)
        best = dict(C=gs.best_params_["clf__C"], gamma=gs.best_params_["clf__gamma"])
        print(f"Parameter terbaik: {best}  (F1 makro CV={gs.best_score_:.4f})")
    (RESULTS_DIR / "best_params.txt").write_text(str(best), encoding="utf-8")

    # ---- Semua eksperimen ----
    rows = []
    for name, variant, blocks, kind in EXPERIMENTS:
        t0 = time.time()
        Xtr, ytr, _ = load_xy(ds, "train", variant, blocks, args.n_jobs)
        Xte, yte, pte = load_xy(ds, "test", variant, blocks, args.n_jobs, drop)
        is_main = name == MAIN_NAME
        clf = make_clf(kind, probability=is_main, **best)
        clf.fit(Xtr, ytr)
        yp = clf.predict(Xte)
        m = metrics(yte, yp)
        m.update(eksperimen=name, jumlah_fitur=Xtr.shape[1], n_test=len(yte),
                 waktu_detik=round(time.time() - t0, 1))
        rows.append(m)
        print(f"{name:40s} acc={m['accuracy']:.4f}  F1={m['f1_macro']:.4f}  dim={Xtr.shape[1]}")

        if is_main or name == BASELINE_NAME:
            s = slug(name)
            (RESULTS_DIR / f"report_{s}.txt").write_text(
                classification_report(yte, yp, digits=3, zero_division=0), encoding="utf-8")
            plot_confusion(yte, yp, classes, name, RESULTS_DIR / f"confusion_{s}.png")
        if is_main:
            pd.DataFrame({"path": [str(p) for p in pte], "label": yte, "prediksi": yp}) \
                .to_csv(RESULTS_DIR / "predictions_proposed.csv", index=False)
            save_failure_grid(pte, yte, yp, RESULTS_DIR / "failure_cases_proposed.png")
            joblib.dump(dict(model=clf, class_names=classes, blocks=blocks,
                             variant=dict(denoise=variant.denoise, clahe=variant.clahe,
                                          segment=variant.segment),
                             img_size=IMG_SIZE, best_params=best),
                        MODELS_DIR / "proposed_svm.joblib")

    # ---- Tabel & grafik ----
    df = pd.DataFrame(rows)[["eksperimen", "jumlah_fitur", "accuracy", "precision_macro",
                             "recall_macro", "f1_macro", "n_test", "waktu_detik"]]
    df.to_csv(RESULTS_DIR / "ablation_results.csv", index=False)
    md = ["| Eksperimen | Fitur | Akurasi | Precision | Recall | F1 makro |",
          "|---|---|---|---|---|---|"]
    for r in df.itertuples():
        md.append(f"| {r.eksperimen} | {r.jumlah_fitur} | {r.accuracy:.4f} | "
                  f"{r.precision_macro:.4f} | {r.recall_macro:.4f} | {r.f1_macro:.4f} |")
    (RESULTS_DIR / "ablation_results.md").write_text("\n".join(md), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(9, 5.5))
    y = np.arange(len(df))
    ax.barh(y + 0.2, df["accuracy"], 0.4, label="Akurasi")
    ax.barh(y - 0.2, df["f1_macro"], 0.4, label="F1 makro")
    ax.set_yticks(y, df["eksperimen"])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Skor (data uji)")
    ax.legend()
    ax.set_title("Baseline vs metode usulan vs ablasi")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "ablation_chart.png", dpi=150)
    plt.close(fig)
    print(f"\nSelesai. Lihat folder: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
