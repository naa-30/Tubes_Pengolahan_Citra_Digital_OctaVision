"""Utilitas membaca dataset (struktur: <data>/train/<kelas>/*.jpg dan <data>/test/<kelas>/*.jpg).

Folder train/test dicari otomatis di bawah DATA_DIR (kedalaman berapa pun),
jadi tidak masalah jika hasil ekstrak ZIP punya folder pembungkus.
"""
from pathlib import Path

import cv2
import numpy as np

from config import DATA_DIR, IMG_EXTS

SPLIT_ALIASES = {
    "train": ("train", "training"),
    "test": ("test", "testing", "val", "validation"),
}


def imread(path):
    """Baca citra BGR. Aman untuk path non-ASCII (Windows). Mengembalikan None jika gagal."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def list_images(folder):
    return sorted(p for p in Path(folder).iterdir()
                  if p.is_file() and p.suffix.lower() in IMG_EXTS)


def _has_class_folders(d):
    subs = [s for s in d.iterdir() if s.is_dir()]
    return len(subs) >= 2 and any(list_images(s) for s in subs)


def find_split_dirs(data_dir=DATA_DIR):
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(
            f"Folder data tidak ditemukan: {data_dir}\n"
            "Unduh dataset dari Mendeley, ekstrak, lalu letakkan di folder 'data/'.")
    dirs = [p for p in data_dir.rglob("*") if p.is_dir()]
    found = {}
    for split, aliases in SPLIT_ALIASES.items():
        cands = [p for p in dirs if p.name.lower() in aliases and _has_class_folders(p)]
        if not cands:
            raise FileNotFoundError(
                f"Folder '{split}' (berisi subfolder per kelas) tidak ditemukan di {data_dir}")
        cands.sort(key=lambda p: (len(p.relative_to(data_dir).parts), str(p)))
        found[split] = cands[0]
    return found


def load_split(split_dir):
    paths, labels = [], []
    for cls_dir in sorted(p for p in Path(split_dir).iterdir() if p.is_dir()):
        for img in list_images(cls_dir):
            paths.append(img)
            labels.append(cls_dir.name)
    return paths, labels


def load_dataset(data_dir=DATA_DIR):
    dirs = find_split_dirs(data_dir)
    ptr, ytr = load_split(dirs["train"])
    pte, yte = load_split(dirs["test"])
    class_names = sorted(set(ytr))
    lower = {c.lower(): c for c in class_names}
    yte = [lower.get(l.lower(), l) for l in yte]
    unknown = set(yte) - set(class_names)
    if unknown:
        raise ValueError(f"Kelas di test tidak ada di train: {unknown}")
    return {"train": (ptr, ytr), "test": (pte, yte),
            "class_names": class_names, "dirs": dirs}
