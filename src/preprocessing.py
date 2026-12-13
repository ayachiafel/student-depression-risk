"""Preprocessing bebas kebocoran data (data leakage) untuk pemodelan multi-kelas.

Prinsip sesuai Project.md bagian 4.2 dan 5:
- Seluruh kolom bocor / turunan / tidak relevan (DROP_COLUMNS) dibuang sebelum pemodelan.
- Split train/test terstratifikasi (80/20) dilakukan sebelum fitting transformasi.
- Seluruh imputasi, scaling, dan one-hot encoding berada di dalam sklearn Pipeline.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_loader import (
    CANDIDATE_FEATURES,
    DROP_COLUMNS,
    TARGET_CLASSES,
    TARGET_COLUMN,
)

TARGET_TO_INT: dict[str, int] = {
    label: idx for idx, label in enumerate(TARGET_CLASSES)
}
INT_TO_TARGET: dict[int, str] = {
    idx: label for idx, label in enumerate(TARGET_CLASSES)
}
SEVERE_CLASS_NAME = "Berat / Kritis"
SEVERE_CLASS_INDEX = TARGET_TO_INT[SEVERE_CLASS_NAME]

NUMERIC_CANDIDATE_FEATURES: tuple[str, ...] = (
    "semester_studi",
    "indeks_prestasi_kumulatif_ipk",
    "beban_sks_semester_ini",
    "pengeluaran_bulanan_total_idr",
    "skor_tekanan_finansial",
    "durasi_layar_harian_jam",
    "durasi_tidur_harian_jam",
    "skor_kecemasan_akademik",
    "skor_tekanan_masa_depan_karir",
    "skor_kesepian_dan_isolasi_sosial",
    "frekuensi_keluhan_somatik_mingguan",
)

CATEGORICAL_CANDIDATE_FEATURES: tuple[str, ...] = (
    "jenjang_dan_rumpun_studi",
    "status_perguruan_tinggi",
    "provinsi_domisili_kampus",
    "golongan_ukt",
    "kondisi_tempat_tinggal",
    "aktivitas_pekerjaan_sampingan",
    "akses_layanan_konseling",
)

# Fitur yang dicatat di Project.md bagian 7 & 11 untuk analisis bias / keputusan terbuka
SENSITIVE_FEATURES: tuple[str, ...] = (
    "provinsi_domisili_kampus",
    "golongan_ukt",
    "status_perguruan_tinggi",
)
COUNSELING_FEATURE = "akses_layanan_konseling"

_FORBIDDEN_FEATURE_SET = frozenset((*DROP_COLUMNS, TARGET_COLUMN))


def validate_no_leakage(feature_cols: Sequence[str]) -> None:
    """Tolak secara eksplisit apabila ada kolom bocor atau kolom target dalam daftar fitur."""
    leaked = sorted(_FORBIDDEN_FEATURE_SET.intersection(feature_cols))
    if leaked:
        raise ValueError(
            "Terdeteksi kolom bocor / terlarang pada daftar fitur: "
            + ", ".join(leaked)
        )


def get_feature_columns(
    include_counseling: bool = True,
    include_sensitive: bool = True,
    exclude: Iterable[str] = (),
) -> list[str]:
    """Ambil daftar fitur kandidat bersih sesuai keputusan fitur yang dipilih."""
    excluded = set(exclude)
    if not include_counseling:
        excluded.add(COUNSELING_FEATURE)
    if not include_sensitive:
        excluded.update(SENSITIVE_FEATURES)

    cols = [col for col in CANDIDATE_FEATURES if col not in excluded]
    validate_no_leakage(cols)
    return cols


def split_feature_types(feature_cols: Sequence[str]) -> tuple[list[str], list[str]]:
    """Pisahkan daftar fitur menjadi numerik dan kategorikal."""
    validate_no_leakage(feature_cols)
    num_set = set(NUMERIC_CANDIDATE_FEATURES)
    cat_set = set(CATEGORICAL_CANDIDATE_FEATURES)

    unknown = [c for c in feature_cols if c not in num_set and c not in cat_set]
    if unknown:
        raise ValueError(
            "Kolom fitur tidak dikenali pada skema kandidat: " + ", ".join(unknown)
        )

    num_cols = [c for c in feature_cols if c in num_set]
    cat_cols = [c for c in feature_cols if c in cat_set]
    return num_cols, cat_cols


def encode_target(y: pd.Series) -> pd.Series:
    """Ubah label target 4 kelas menjadi bilangan bulat ordinal 0..3."""
    if pd.api.types.is_integer_dtype(y):
        invalid = set(y.dropna().unique()).difference(INT_TO_TARGET.keys())
        if invalid:
            raise ValueError(f"Kode target tidak valid: {sorted(invalid)}")
        return y.astype(int)

    mapped = y.map(TARGET_TO_INT)
    if mapped.isna().any():
        bad_values = sorted(y[mapped.isna()].astype(str).unique())
        raise ValueError(f"Label target tidak dikenal: {bad_values}")
    return mapped.astype(int)


def prepare_xy(
    df: pd.DataFrame,
    feature_cols: Sequence[str] | None = None,
    include_counseling: bool = True,
    include_sensitive: bool = True,
    exclude: Iterable[str] = (),
) -> tuple[pd.DataFrame, pd.Series]:
    """Siapkan matriks fitur X (tanpa kolom bocor) dan target ordinal y."""
    cols = (
        list(feature_cols)
        if feature_cols is not None
        else get_feature_columns(
            include_counseling=include_counseling,
            include_sensitive=include_sensitive,
            exclude=exclude,
        )
    )
    validate_no_leakage(cols)

    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Kolom fitur tidak ditemukan di DataFrame: {missing}")
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Kolom target '{TARGET_COLUMN}' tidak ditemukan di DataFrame.")

    X = df[cols].copy()
    y = encode_target(df[TARGET_COLUMN])
    return X, y


def split_train_test(
    df: pd.DataFrame,
    feature_cols: Sequence[str] | None = None,
    include_counseling: bool = True,
    include_sensitive: bool = True,
    exclude: Iterable[str] = (),
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Lakukan stratified split (default 80/20) SEBELUM preprocessing apa pun."""
    X, y = prepare_xy(
        df=df,
        feature_cols=feature_cols,
        include_counseling=include_counseling,
        include_sensitive=include_sensitive,
        exclude=exclude,
    )
    return train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )


def build_preprocessor(
    feature_cols: Sequence[str],
    scale_numeric: bool = True,
    dense_output: bool = True,
) -> ColumnTransformer:
    """Bangun ColumnTransformer untuk fitur numerik dan kategorikal."""
    num_cols, cat_cols = split_feature_types(feature_cols)
    transformers: list[tuple[str, Pipeline, list[str]]] = []

    if num_cols:
        num_steps: list[tuple[str, BaseEstimator]] = [
            ("imputer", SimpleImputer(strategy="median"))
        ]
        if scale_numeric:
            num_steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(num_steps), num_cols))

    if cat_cols:
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=not dense_output,
                    ),
                ),
            ]
        )
        transformers.append(("cat", cat_pipe, cat_cols))

    if not transformers:
        raise ValueError("Daftar fitur kosong; minimal satu fitur harus dipilih.")

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_model_pipeline(
    estimator: BaseEstimator,
    feature_cols: Sequence[str],
    scale_numeric: bool = True,
    dense_output: bool = True,
) -> Pipeline:
    """Bungkus preprocessor dan estimator dalam satu sklearn Pipeline."""
    preprocessor = build_preprocessor(
        feature_cols=feature_cols,
        scale_numeric=scale_numeric,
        dense_output=dense_output,
    )
    return Pipeline(
        [
            ("preprocessor", preprocessor),
            ("classifier", estimator),
        ]
    )


def make_stratified_cv(
    n_splits: int = 5,
    random_state: int = 42,
) -> StratifiedKFold:
    """Skema Stratified K-Fold CV yang konsisten untuk seluruh perbandingan model."""
    return StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
