| Eksperimen | Fitur | Akurasi | Precision | Recall | F1 makro |
|---|---|---|---|---|---|
| Baseline: histogram RGB + kNN | 512 | 0.2925 | 0.3079 | 0.2913 | 0.2880 |
| Baseline: histogram RGB + SVM | 512 | 0.4292 | 0.4361 | 0.4269 | 0.4291 |
| Usulan (lengkap) | 177 | 0.5583 | 0.5599 | 0.5488 | 0.5518 |
| Ablasi: tanpa denoise | 177 | 0.5465 | 0.5426 | 0.5360 | 0.5373 |
| Ablasi: tanpa CLAHE | 177 | 0.5490 | 0.5490 | 0.5386 | 0.5420 |
| Ablasi: tanpa segmentasi | 177 | 0.4677 | 0.4722 | 0.4664 | 0.4672 |
| Ablasi: warna saja (HSV) | 137 | 0.4778 | 0.4805 | 0.4674 | 0.4704 |
| Ablasi: tekstur saja (GLCM+LBP) | 40 | 0.4057 | 0.3992 | 0.3985 | 0.3983 |
| Ablasi: GLCM saja | 12 | 0.2775 | 0.2886 | 0.2548 | 0.2483 |
| Ablasi: LBP saja | 28 | 0.3655 | 0.3605 | 0.3575 | 0.3588 |
| Ablasi: RGB menggantikan HSV | 552 | 0.5909 | 0.5903 | 0.5796 | 0.5831 |