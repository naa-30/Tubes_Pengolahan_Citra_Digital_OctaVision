"""Pemeriksaan kualitas dataset (jalankan SEBELUM training).

Menghasilkan:
  results/dataset_report.txt     ringkasan jumlah citra, ukuran, citra rusak
  results/duplicates.csv         daftar kelompok citra duplikat (hash visual dHash)
  results/test_leak_files.txt    citra TEST yang duplikat dengan citra TRAIN (kebocoran data)

Dataset ini di-scrape dari Google Images, jadi duplikat/label salah sangat mungkin ada.
Gunakan `python train_eval.py --drop-leaks` untuk mengeluarkan citra test yang bocor.
"""
import argparse
import hashlib
from collections import defaultdict

import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from config import DATA_DIR, RESULTS_DIR
from data_utils import imread, load_dataset


def _info(path):
    raw = open(path, "rb").read()
    md5 = hashlib.md5(raw).hexdigest()
    img = imread(path)
    if img is None:
        return dict(path=str(path), ok=False, md5=md5, dhash=None, h=0, w=0)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    r = cv2.resize(g, (13, 12), interpolation=cv2.INTER_AREA)       # dHash 12x12 = 144 bit
    bits = (r[:, 1:] > r[:, :-1]).flatten()
    dh = np.packbits(bits).tobytes().hex()
    return dict(path=str(path), ok=True, md5=md5, dhash=dh, h=img.shape[0], w=img.shape[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    ap.add_argument("--n-jobs", type=int, default=-1)
    args = ap.parse_args()

    ds = load_dataset(args.data_dir)
    lines = ["LAPORAN KUALITAS DATASET", "=" * 60,
             f"Folder train: {ds['dirs']['train']}", f"Folder test : {ds['dirs']['test']}", ""]
    rows = []
    for split in ("train", "test"):
        paths, labels = ds[split]
        infos = Parallel(n_jobs=args.n_jobs)(delayed(_info)(p) for p in paths)
        for i, l in zip(infos, labels):
            i.update(split=split, label=l)
            rows.append(i)
    df = pd.DataFrame(rows)

    # 1. jumlah per kelas
    cnt = df.pivot_table(index="label", columns="split", values="path", aggfunc="count", fill_value=0)
    lines += ["Jumlah citra per kelas:", cnt.to_string(), "",
              f"Total train={int(cnt['train'].sum())}  test={int(cnt['test'].sum())}", ""]
    ratio = cnt["train"].max() / max(1, cnt["train"].min())
    lines.append(f"Rasio kelas terbesar/terkecil (train): {ratio:.2f}"
                 + ("  -> ada ketimpangan kelas, pakai F1 makro" if ratio > 1.5 else ""))
    lines.append("")

    # 2. ukuran & citra rusak
    bad = df[~df["ok"]]
    ok = df[df["ok"]]
    lines += [f"Citra tidak terbaca: {len(bad)}"] + [f"  - {p}" for p in bad["path"]]
    if len(ok):
        lines += ["", f"Ukuran citra (px): lebar median={int(ok['w'].median())} "
                      f"[{int(ok['w'].min())}-{int(ok['w'].max())}], "
                      f"tinggi median={int(ok['h'].median())} "
                      f"[{int(ok['h'].min())}-{int(ok['h'].max())}]"]

    # 3. duplikat (dHash identik) & kebocoran train->test
    groups = defaultdict(list)
    for r in ok.itertuples():
        groups[r.dhash].append(r)
    dup_rows, leak_files, conflict = [], [], 0
    for gid, g in enumerate(v for v in groups.values() if len(v) > 1):
        splits = {r.split for r in g}
        labels = {r.label for r in g}
        if len(labels) > 1:
            conflict += 1
        for r in g:
            dup_rows.append(dict(group=gid, split=r.split, label=r.label, path=r.path))
        if "train" in splits:
            leak_files += [r.path for r in g if r.split == "test"]
    pd.DataFrame(dup_rows).to_csv(RESULTS_DIR / "duplicates.csv", index=False)
    (RESULTS_DIR / "test_leak_files.txt").write_text("\n".join(leak_files), encoding="utf-8")

    lines += ["", f"Kelompok citra duplikat (visual): {len({d['group'] for d in dup_rows})}",
              f"Kelompok duplikat dengan LABEL BERBEDA (kemungkinan label salah): {conflict}",
              f"Citra TEST yang duplikat dengan citra TRAIN (kebocoran): {len(set(leak_files))}",
              "Detail: results/duplicates.csv, results/test_leak_files.txt",
              "Catatan: dHash dapat sesekali salah menandai citra yang sangat mirip; "
              "periksa beberapa contoh secara manual."]
    report = "\n".join(lines)
    (RESULTS_DIR / "dataset_report.txt").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
