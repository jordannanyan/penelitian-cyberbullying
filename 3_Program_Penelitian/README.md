# Program Penelitian

**Analisis Komparatif SMOTE, Borderline-SMOTE, dan SMOTE-ENN terhadap Kinerja XGBoost
dalam Klasifikasi Cyberbullying Berbahasa Indonesia**
Evita Cahyani (213010503014), Teknik Informatika, Universitas Palangka Raya

Folder ini berisi seluruh program penelitian dalam bentuk notebook Jupyter (`.ipynb`), data yang
dibutuhkan, dan seluruh hasilnya. Setiap notebook sudah dijalankan, sehingga output (tabel, grafik,
dan angka) dapat dilihat langsung tanpa menjalankan ulang. Angkanya sama dengan yang ada di laporan.

## Urutan notebook

| No | Notebook | Isi | Bagian laporan |
|---|---|---|---|
| 00 | `00_Penyusunan_Dataset.ipynb` | Membaca dataset Kaggle, memetakan label, menggabungkan, menyaring, mengambil 7.000 teks (30:70) | 3.2.4, 4.1, Tabel 3.2, 4.1 |
| 01 | `01_Preprocessing.ipynb` | Case folding & pembersihan, normalisasi, tokenisasi, stopword removal, stemming | 3.3, 4.2, Tabel 3.4, 4.2, 4.3 |
| 02 | `02_Eksperimen_Utama.ipynb` | Pembagian data 80:20, TF-IDF, resampling, XGBoost, evaluasi, 5-fold CV | 4.3–4.6, Tabel 4.4–4.8, Gambar 4.1–4.4 |
| 03 | `03_Uji_Ablasi.ipynb` | Pengaruh setiap perbaikan preprocessing (CV pada data latih) | 4.7.4, Tabel 4.10 |
| 04 | `04_Tuning.ipynb` | Pengaturan ENN, TF-IDF, dan grid hyperparameter XGBoost (CV pada data latih) | 4.4, 4.5, Tabel 4.6 |
| 05 | `05_Analisis_Lanjutan.ipynb` | Uji McNemar, bootstrap, kinerja per platform, kata penting, analisis kesalahan | 4.6.4, 4.7, Tabel 4.9, 4.11, 4.12, Gambar 4.5 |

Notebook harus dijalankan berurutan karena setiap notebook memakai hasil notebook sebelumnya.
Notebook 03 dan 04 hanya memerlukan hasil notebook 00–02 dan boleh dilewati bila hanya ingin
mengulang hasil utama.

## Isi folder

```
Program_Penelitian/
├── 00_ … 05_ *.ipynb        notebook penelitian (sudah berisi output)
├── preprocessing.py          modul preprocessing (ditulis oleh notebook 01)
├── konfigurasi.py            konfigurasi & fungsi eksperimen (ditulis oleh notebook 02)
├── cache_stem.json           simpanan hasil stemming Sastrawi (mempercepat proses)
├── data_mentah/              dataset Kaggle yang dipakai
│   ├── hushian_cyberbullying-dataset-with-slang/       komentar TikTok & Instagram, Colloquial Indonesian Lexicon
│   └── ilhamfp31_indonesian-abusive-and-hate-speech-twitter-text/   tweet Ibrohim & Budi (2019), kamus alay, daftar kata kasar
├── kamus/kamus_tambahan.csv  kamus normalisasi tambahan susunan peneliti (315 pasangan)
├── data/                     hasil notebook 00
│   ├── dataset_gabungan.csv  13.361 teks setelah digabung
│   ├── dataset_bersih.csv    12.244 teks setelah disaring
│   ├── dataset_7000.csv      7.000 teks penelitian (2.100 cyberbullying : 4.900 non-cyberbullying)
│   └── perlu_cek_manual.csv  teks yang tidak dipakai (hanya berkata kasar / label bertentangan)
└── hasil/                    hasil notebook 01–05 (tabel .csv/.xlsx/.txt dan grafik .png 300 dpi)
```

## Cara menjalankan

**Di komputer (Jupyter Notebook / JupyterLab / VS Code)**

```
pip install -r requirements.txt
```

Buka folder `Program_Penelitian`, lalu jalankan notebook 00 sampai 05 berurutan (menu *Run All*).
Program dikembangkan dengan Python 3.10.

**Di Google Colab**

Unggah seluruh folder `Program_Penelitian` ke Google Drive, buka notebook dengan Colab, lalu jalankan
di sel paling atas:

```python
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive/Program_Penelitian
!pip install Sastrawi imbalanced-learn
```

## Waktu jalan (perkiraan)

| Notebook | Waktu |
|---|---|
| 00 | ± 30 detik |
| 01 | ± 10 detik (± 2 menit bila `cache_stem.json` dihapus) |
| 02 | ± 3 menit |
| 03 | ± 15–25 menit |
| 04 | ± 40–60 menit |
| 05 | ± 1 menit |

Seluruh proses memakai seed tetap (42), sehingga menjalankan ulang menghasilkan angka yang sama.
Versi pustaka yang berbeda (misalnya versi bawaan Google Colab) dapat menghasilkan selisih kecil pada
angka; gunakan versi di `requirements.txt` agar hasilnya sama persis.

## Hasil utama (data uji, kelas positif = cyberbullying)

| Skenario | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| Baseline | 0,8614 | 0,8363 | 0,6690 | 0,7434 | 0,8952 |
| SMOTE | 0,8514 | 0,7775 | 0,7071 | 0,7406 | 0,8932 |
| Borderline-SMOTE | 0,8529 | 0,7730 | 0,7214 | 0,7463 | 0,8946 |
| SMOTE-ENN | 0,8364 | 0,7045 | 0,7833 | 0,7418 | 0,8886 |
