# Pengenalan Jenis Makanan Indonesia Berdasarkan Warna dan Tekstur

Tugas Besar Pengolahan Citra Digital (IF25-40410) · Dataset: *Indonesian Food Image*
(Ashari, Mendeley Data, 2023, DOI 10.17632/vtjd68bmwt.1, CC BY 4.0) · 10 kelas:
bakso, bebek betutu, gado-gado, gudeg, nasi goreng, pempek, rawon, rendang, sate, soto.

## Alur metode

| Tahap | Teknik | Konsep PCD |
|---|---|---|
| Pra-pengolahan | resize 256x256 → Gaussian blur → CLAHE (kanal L pada LAB) | Perbaikan kualitas citra, filtering |
| Segmentasi | GrabCut (kotak awal di tengah) → opening/closing → komponen terbesar → isi lubang | Segmentasi, morfologi |
| Fitur warna | Histogram HSV 8x4x4 + color moments | Ekstraksi fitur (warna) |
| Fitur tekstur | GLCM (6 properti x 2 jarak) + LBP uniform (P=8,R=1 dan P=16,R=2) | Ekstraksi fitur (tekstur) |
| Klasifikasi | StandardScaler + SVM RBF (GridSearchCV 3-fold di data train) | – |
| **Baseline** | Histogram RGB 8x8x8 tanpa pra-pengolahan + kNN (k=5) | Metode klasik sederhana |

Ablasi otomatis: tanpa denoise, tanpa CLAHE, tanpa segmentasi, warna saja, tekstur saja,
GLCM saja, LBP saja, RGB menggantikan HSV (plus baseline + SVM untuk memisahkan efek fitur
dari efek classifier).

## Instalasi

```bash
python -m venv venv
venv\Scripts\activate          # Windows   (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt
```

## Menyiapkan data

Unduh dataset dari Mendeley, ekstrak, lalu letakkan di folder `data/`. Struktur yang
dikenali (folder pembungkus tambahan tidak masalah, dicari otomatis):

```
data/
  train/ bakso/ ... , bebek_betutu/ ... , ...
  test/  bakso/ ... , ...
```

Jika nama folder train/test berbeda dari `train`/`test`/`training`/`testing`/`val`, ubah
`SPLIT_ALIASES` di `data_utils.py`.

## Urutan menjalankan

```bash
python check_dataset.py        # 1. laporan kualitas data, duplikat, kebocoran train->test
python make_figures.py         # 2. gambar untuk laporan (distribusi, contoh, pra-pengolahan, profil kelas)
python train_eval.py           # 3. baseline + usulan + ablasi + model  (tambah --drop-leaks, --skip-grid)
streamlit run app.py           # 4. aplikasi demo
```

Catatan waktu: tahap terberat adalah GrabCut. Mask di-cache di `cache/masks`, jadi hanya
dihitung sekali; jalankan `train_eval.py` kedua kalinya jauh lebih cepat. Gunakan
`--skip-grid` jika ingin lebih cepat saat uji coba, tetapi untuk hasil akhir sebaiknya
tanpa opsi itu. Jika Anda mengubah parameter di `config.py`, hapus folder `cache/`.

## Keluaran → bagian laporan

| Berkas di `results/` | Dipakai untuk |
|---|---|
| `dataset_report.txt`, `fig_class_distribution.png`, `fig_samples.png` | Bab 3 (data) |
| `fig_preprocessing.png` | Bab 3 (metodologi: pra-pengolahan dan segmentasi) |
| `fig_class_profiles.png` | Bab 3/4 (alasan warna dan tekstur membedakan kelas) |
| `ablation_results.md/.csv`, `ablation_chart.png` | Bab 4 (baseline vs usulan, ablasi) |
| `confusion_*.png`, `report_*.txt` | Bab 4 (analisis per kelas) |
| `failure_cases_proposed.png`, `predictions_proposed.csv` | Bab 4 (analisis kasus gagal) |
| `best_params.txt` | Bab 3 (hiperparameter SVM) |

## Hal yang perlu Anda tulis sendiri di laporan

- Angka hasil sebenarnya (jangan memakai angka contoh di mana pun); data tiruan yang dipakai
  untuk menguji kode ini tidak mewakili dataset asli.
- Analisis: kelas mana yang sering tertukar dan kenapa (misalnya soto/rawon/bakso yang
  berkuah, atau sate/rendang yang berwarna cokelat), kapan GrabCut gagal (latar ramai,
  piring berwarna mirip makanan), dan pengaruh tiap tahap berdasarkan tabel ablasi.
- Perbedaan hasil akhir dengan rencana di proposal.
- Keterbatasan: dataset hasil scraping Google Images (label dan latar tidak terkontrol),
  dan fitur klasik terbatas dibanding deep learning.

## Struktur berkas

```
config.py            parameter global
data_utils.py        pemuatan dataset
preprocessing.py     denoise, CLAHE, GrabCut + morfologi
features.py          fitur warna (HSV/RGB) dan tekstur (GLCM, LBP)
extract_features.py  ekstraksi paralel + cache
check_dataset.py     kualitas data, duplikat, kebocoran
train_eval.py        baseline, usulan, ablasi, evaluasi, penyimpanan model
make_figures.py      gambar untuk laporan
app.py               aplikasi demo Streamlit
```
