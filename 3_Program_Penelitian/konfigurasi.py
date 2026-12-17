"""Konfigurasi dan fungsi bersama untuk eksperimen (dipakai notebook 02-05)."""
from pathlib import Path

import matplotlib.pyplot as plt
from imblearn.combine import SMOTEENN
from imblearn.over_sampling import SMOTE, BorderlineSMOTE
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import EditedNearestNeighbours
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import NearestNeighbors
from xgboost import XGBClassifier

DIR = Path(__file__).resolve().parent
HASIL = DIR / "hasil"
HASIL.mkdir(exist_ok=True)
INPUT = HASIL / "dataset_preprocessed.csv"
SEED = 42

# Konfigurasi identik untuk seluruh skenario agar eksperimen terkendali
PROPORSI_UJI = 0.20
TFIDF_PARAM = dict(ngram_range=(1, 1), min_df=2, max_df=0.95, sublinear_tf=False)
XGB_PARAM = dict(                      # Tabel 3.5 Konfigurasi Hyperparameter XGBoost
    n_estimators=500,                  # hasil tuning 5-fold CV pada data latih (notebook 04)
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    objective="binary:logistic",
    eval_metric="logloss",
    tree_method="hist",
    random_state=SEED,
    n_jobs=-1,
)
K_NEIGHBORS = 5                        # tetangga terdekat untuk SMOTE / Borderline-SMOTE / SMOTE-ENN
K_ENN = 3                              # tetangga yang diperiksa ENN

SKENARIO = ["Baseline", "SMOTE", "Borderline-SMOTE", "SMOTE-ENN"]
NAMA_KELAS = ["Non-Cyberbullying", "Cyberbullying"]
METRIK = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]


def smote_enn(kind="mode", metric="cosine"):
    """SMOTE-ENN. Bawaan pustaka: kind="all", metric="euclidean"; yang dipakai: aturan mayoritas + jarak kosinus.
    Dengan jarak Euclidean, vektor sintetis (panjangnya < 1) selalu tampak lebih dekat daripada vektor TF-IDF asli
    (panjangnya 1), sehingga hampir seluruh kelas non-cyberbullying terhapus."""
    enn = EditedNearestNeighbours(sampling_strategy="all", kind_sel=kind,
                                  n_neighbors=NearestNeighbors(n_neighbors=K_ENN + 1, metric=metric))
    return SMOTEENN(smote=SMOTE(k_neighbors=K_NEIGHBORS, random_state=SEED), enn=enn, random_state=SEED)


def buat_resampler(nama):
    if nama == "Baseline":
        return None
    if nama == "SMOTE":
        return SMOTE(k_neighbors=K_NEIGHBORS, random_state=SEED)
    if nama == "Borderline-SMOTE":
        return BorderlineSMOTE(k_neighbors=K_NEIGHBORS, kind="borderline-1", random_state=SEED)
    if nama == "SMOTE-ENN":
        return smote_enn()
    raise ValueError(nama)


def hitung_metrik(y_true, y_pred, y_prob):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "Recall": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "F1-Score": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, y_prob),
    }


def uji_cv(X_teks, y, resampler, tfidf=None, xgb=None, k=5):
    """Stratified k-fold CV; TF-IDF dan resampling dilakukan di dalam setiap fold (tanpa kebocoran data)."""
    langkah = [("tfidf", TfidfVectorizer(**{**TFIDF_PARAM, **(tfidf or {})}))]
    if resampler is not None:
        langkah.append(("resampling", resampler))
    langkah.append(("xgb", XGBClassifier(**{**XGB_PARAM, **(xgb or {})})))
    skor = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    h = cross_validate(Pipeline(langkah), X_teks, y, cv=StratifiedKFold(k, shuffle=True, random_state=SEED), scoring=skor)
    return {s: h[f"test_{s}"] for s in skor}


def simpan_gambar(fig, nama):
    """Simpan gambar ke folder hasil (300 dpi) lalu tampilkan di notebook."""
    fig.tight_layout()
    fig.savefig(HASIL / nama, dpi=300, bbox_inches="tight")
    plt.show()
