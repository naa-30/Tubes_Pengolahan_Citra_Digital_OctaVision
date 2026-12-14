"""Ekstraksi fitur satu split (train/test) untuk satu Variant pra-pengolahan.

Hasil di-cache di cache/feat_<split>_<variant>.npz sehingga ablasi tidak mengulang
pekerjaan berat. Hapus folder cache/ jika parameter di config.py diubah.
"""
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from config import CACHE_DIR
from data_utils import imread
from features import BLOCKS, extract_blocks
from preprocessing import Variant, mask_cache_path, preprocess


def _extract_one(path_str, variant_tuple):
    import cv2
    cv2.setNumThreads(1)
    img = imread(Path(path_str))
    if img is None:
        return None
    variant = Variant(*variant_tuple)
    cache = mask_cache_path(path_str) if variant.segment else None
    proc, mask, _ = preprocess(img, variant, mask_cache=cache)
    return extract_blocks(proc, mask)


def extract_split(paths, split, variant, n_jobs=-1, force=False):
    """Mengembalikan (valid, blocks).

    valid  : array bool sepanjang `paths` (False = citra rusak/tidak terbaca)
    blocks : dict nama_blok -> array (n_valid, dim)
    """
    cache = CACHE_DIR / f"feat_{split}_{variant.name}.npz"
    if cache.exists() and not force:
        z = np.load(cache, allow_pickle=False)
        if int(z["n"]) == len(paths):
            return z["valid"], {b: z[b] for b in BLOCKS}
    print(f"[ekstraksi] split={split} variant={variant.name} ({len(paths)} citra)")
    res = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(_extract_one)(str(p), variant.astuple()) for p in paths)
    valid = np.array([r is not None for r in res])
    if not valid.any():
        raise RuntimeError("Tidak ada citra yang terbaca. Periksa folder data.")
    blocks = {b: np.stack([r[b] for r in res if r is not None]) for b in BLOCKS}
    np.savez_compressed(cache, n=len(paths), valid=valid, **blocks)
    return valid, blocks
