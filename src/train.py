"""Skrip pelatihan dan evaluasi end-to-end (CLI) untuk sistem skrining distres mahasiswa.

Menjalankan seluruh alur Project.md bagian 5 secara otomatis dan reproducible:
1. Menyiapkan dataset Indonesia (lokal / --source-csv / kagglehub) dan menghapus dataset lama.
2. Stratified split 80/20 sebelum preprocessing (test set hanya dipakai sekali di akhir).
3. Perbandingan 4 model (default & balanced) pada Stratified 5-Fold CV yang sama.
4. Tuning RandomizedSearchCV (Logistic Regression, Random Forest, Gradient Boosting).
5. Evaluasi kurva threshold Opsi A & Opsi B pada probabilitas out-of-fold.
6. Evaluasi final satu kali di test set, interpretasi SHAP, dan analisis bias subgrup.
7. Menyimpan models/model.joblib, models/model_metadata.json, dan models/shap_background.npy.

Contoh pemakaian:
    python src/train.py
    python src/train.py --source-csv "C:\\Users\\...\\Downloads\\indonesia_kesehatan_mental_gen_z_akademik_enriched_2026.csv"
    python src/train.py --fast --no-sensitive
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    RandomizedSearchCV,
    cross_val_predict,
    cross_validate,
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import (  # noqa: E402
    DEFAULT_DATA_DIR,
    DEFAULT_DATASET_PATH,
    TARGET_CLASSES,
    TARGET_COLUMN,
    load_dataset,
    remove_legacy_datasets,
)
from src.metrics import (  # noqa: E402
    compute_screening_probability,
    confusion_matrix_df,
    evaluate_predictions,
    evaluate_threshold_grid,
    get_cv_scorers,
)
from src.preprocessing import (  # noqa: E402
    SENSITIVE_FEATURES,
    SEVERE_CLASS_INDEX,
    build_model_pipeline,
    get_feature_columns,
    make_stratified_cv,
    split_train_test,
)

MODELS_DIR = PROJECT_ROOT / "models"


def evaluate_cv_model(
    name: str,
    estimator,
    X: pd.DataFrame,
    y: pd.Series,
    feature_cols: list[str],
    cv_splitter,
    scorers: dict,
    scale_numeric: bool = True,
    use_sample_weight: bool = False,
) -> dict:
    """Evaluasi satu model pada Stratified K-Fold CV tanpa kebocoran data."""
    if not use_sample_weight:
        pipe = build_model_pipeline(
            estimator=clone(estimator),
            feature_cols=feature_cols,
            scale_numeric=scale_numeric,
            dense_output=True,
        )
        res = cross_validate(
            pipe,
            X[feature_cols],
            y,
            cv=cv_splitter,
            scoring=scorers,
            n_jobs=-1,
        )
        return {
            "Model": name,
            "Macro-F1": float(np.mean(res["test_macro_f1"])),
            "Macro-F1 (std)": float(np.std(res["test_macro_f1"])),
            "Recall Berat/Kritis": float(np.mean(res["test_recall_berat_kritis"])),
            "QWK": float(np.mean(res["test_qwk"])),
            "Balanced Acc": float(np.mean(res["test_balanced_accuracy"])),
        }

    fold_scores = []
    for tr_idx, va_idx in cv_splitter.split(X, y):
        pipe = build_model_pipeline(
            estimator=clone(estimator),
            feature_cols=feature_cols,
            scale_numeric=scale_numeric,
            dense_output=True,
        )
        X_tr, y_tr = X.iloc[tr_idx][feature_cols], y.iloc[tr_idx]
        X_va, y_va = X.iloc[va_idx][feature_cols], y.iloc[va_idx]
        sw = compute_sample_weight(class_weight="balanced", y=y_tr)
        pipe.fit(X_tr, y_tr, classifier__sample_weight=sw)
        y_pred = pipe.predict(X_va)
        fold_scores.append(evaluate_predictions(y_va, y_pred))

    fold_df = pd.DataFrame(fold_scores)
    return {
        "Model": name,
        "Macro-F1": float(fold_df["macro_f1"].mean()),
        "Macro-F1 (std)": float(fold_df["macro_f1"].std(ddof=0)),
        "Recall Berat/Kritis": float(fold_df["recall_berat_kritis"].mean()),
        "QWK": float(fold_df["qwk"].mean()),
        "Balanced Acc": float(fold_df["balanced_accuracy"].mean()),
    }


def compute_severe_shap(
    clf,
    X_bg: np.ndarray,
    X_ex: np.ndarray,
) -> np.ndarray:
    """Hitung nilai SHAP untuk kelas 'Berat / Kritis' secara aman di semua tipe model."""
    if isinstance(clf, (RandomForestClassifier, DecisionTreeClassifier)):
        explainer = shap.TreeExplainer(clf)
        raw = explainer.shap_values(X_ex)
        if isinstance(raw, list):
            return np.asarray(raw[SEVERE_CLASS_INDEX], dtype=float)
        return np.asarray(raw, dtype=float)[:, :, SEVERE_CLASS_INDEX]

    if isinstance(clf, LogisticRegression):
        explainer = shap.LinearExplainer(clf, X_bg)
        raw = explainer.shap_values(X_ex)
        if isinstance(raw, list):
            return np.asarray(raw[SEVERE_CLASS_INDEX], dtype=float)
        return np.asarray(raw, dtype=float)[:, :, SEVERE_CLASS_INDEX]

    # Fallback untuk GradientBoostingClassifier multi-kelas
    explainer = shap.Explainer(clf.predict_proba, X_bg[:50])
    shap_exp = explainer(X_ex[: min(80, len(X_ex))])
    return np.asarray(shap_exp.values, dtype=float)[:, :, SEVERE_CLASS_INDEX]


def compute_subgroup_bias(
    df_test_meta: pd.DataFrame,
    y_true: pd.Series,
    y_pred: np.ndarray,
    flagged: np.ndarray,
    min_count: int = 30,
) -> dict[str, list[dict]]:
    """Hitung metrik bias per subgrup pada fitur sensitif."""
    frame = df_test_meta.copy()
    frame["y_true"] = np.asarray(y_true)
    frame["y_pred"] = np.asarray(y_pred)
    frame["flagged"] = np.asarray(flagged, dtype=bool)

    summary: dict[str, list[dict]] = {}
    for col in ("golongan_ukt", "status_perguruan_tinggi"):
        rows = []
        for grp, gdf in frame.groupby(col):
            if len(gdf) < min_count:
                continue
            m = evaluate_predictions(gdf["y_true"], gdf["y_pred"])
            rows.append(
                {
                    "Grup": str(grp),
                    "n": int(len(gdf)),
                    "Macro-F1": round(m["macro_f1"], 4),
                    "Recall Berat/Kritis": round(m["recall_berat_kritis"], 4),
                    "Flagged (%)": round(float(gdf["flagged"].mean() * 100), 1),
                }
            )
        rows.sort(key=lambda r: r["Recall Berat/Kritis"])
        summary[col] = rows
    return summary


def train_and_save(
    source_csv: Path | None = None,
    clean_old: bool = True,
    include_counseling: bool = False,
    include_sensitive: bool = True,
    include_location_and_pt: bool = False,
    screening_option: str = "A",
    target_severe_recall: float = 0.85,
    fast: bool = False,
    random_state: int = 42,
) -> dict:
    """Jalankan seluruh pipeline pelatihan dan simpan artefak model."""
    warnings.filterwarnings("ignore", category=UserWarning)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    DEFAULT_DATA_DIR.mkdir(parents=True, exist_ok=True)

    if source_csv is not None:
        if not source_csv.exists():
            raise FileNotFoundError(f"Berkas sumber tidak ditemukan: {source_csv}")
        shutil.copy2(source_csv, DEFAULT_DATASET_PATH)
        print(f"Dataset Indonesia disalin ke: {DEFAULT_DATASET_PATH}")

    if clean_old:
        removed = remove_legacy_datasets(DEFAULT_DATA_DIR)
        for path in removed:
            print(f"Dataset lama dihapus: {path}")

    df = load_dataset(use_kagglehub_if_missing=True, save_local=True)
    print(f"Dataset Indonesia dimuat: {df.shape[0]:,} baris x {df.shape[1]} kolom")

    excluded_extra: list[str] = []
    if not include_location_and_pt:
        excluded_extra.extend(["provinsi_domisili_kampus", "status_perguruan_tinggi"])

    all_candidate_features = get_feature_columns(include_counseling=True, include_sensitive=True)
    selected_features = get_feature_columns(
        include_counseling=include_counseling,
        include_sensitive=include_sensitive,
        exclude=excluded_extra,
    )
    X_train_all, X_test_all, y_train, y_test = split_train_test(
        df,
        feature_cols=all_candidate_features,
        test_size=0.2,
        random_state=random_state,
    )
    X_train = X_train_all[selected_features].copy()
    X_test = X_test_all[selected_features].copy()
    cv = make_stratified_cv(n_splits=5, random_state=random_state)
    scorers = get_cv_scorers()

    print(f"Fitur terpilih ({len(selected_features)} kolom): {selected_features}")

    # Uji ablasi fitur terbuka (pada train set CV sebelum tuning)
    ablation_scenarios = {
        "Semua 18 fitur kandidat": get_feature_columns(True, True),
        "Tanpa akses_layanan_konseling (17)": get_feature_columns(False, True),
        "Tanpa konseling, provinsi, & status PT — pertahankan UKT (15)": get_feature_columns(
            False, True, exclude=["provinsi_domisili_kampus", "status_perguruan_tinggi"]
        ),
        "Tanpa semua fitur sensitif (15)": get_feature_columns(True, False),
        "Tanpa konseling & semua fitur sensitif (14)": get_feature_columns(False, False),
    }
    ablation_rows = []
    for s_label, s_cols in ablation_scenarios.items():
        row = evaluate_cv_model(
            s_label,
            GradientBoostingClassifier(random_state=random_state),
            X_train_all,
            y_train,
            s_cols,
            cv,
            scorers,
            scale_numeric=False,
        )
        row["Jumlah Fitur"] = len(s_cols)
        ablation_rows.append(row)
    ablation_df = pd.DataFrame(ablation_rows)[
        ["Model", "Jumlah Fitur", "Macro-F1", "Recall Berat/Kritis", "QWK", "Balanced Acc"]
    ]
    print("\n[0/5] Ringkasan uji ablasi keputusan fitur terbuka (Gradient Boosting, 5-Fold CV):")
    print(ablation_df.round(4).to_string(index=False))

    print("\n[1/5] Membandingkan 4 model (Default vs Balanced) pada Stratified 5-Fold CV...")
    comparison_specs = [
        ("Logistic Regression (Baseline)", LogisticRegression(max_iter=1000, random_state=random_state), True, False),
        ("Decision Tree", DecisionTreeClassifier(random_state=random_state), False, False),
        ("Random Forest", RandomForestClassifier(n_estimators=200, random_state=random_state, n_jobs=1), False, False),
        ("Gradient Boosting", GradientBoostingClassifier(random_state=random_state), False, False),
        ("Logistic Regression (Balanced)", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state), True, False),
        ("Decision Tree (Balanced)", DecisionTreeClassifier(class_weight="balanced", random_state=random_state), False, False),
        ("Random Forest (Balanced)", RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=random_state, n_jobs=1), False, False),
        ("Gradient Boosting (Balanced SW)", GradientBoostingClassifier(random_state=random_state), False, True),
    ]
    cv_rows = [
        evaluate_cv_model(
            name, est, X_train, y_train, selected_features, cv, scorers,
            scale_numeric=scale, use_sample_weight=use_sw,
        )
        for name, est, scale, use_sw in comparison_specs
    ]
    cv_comparison_df = pd.DataFrame(cv_rows).sort_values("Macro-F1", ascending=False).reset_index(drop=True)
    print(cv_comparison_df.round(4).to_string(index=False))

    print("\n[2/5] Menjalankan hyperparameter tuning (RandomizedSearchCV)...")
    search_specs = [
        (
            "Logistic Regression (Tuned)",
            LogisticRegression(max_iter=1500, random_state=random_state),
            True,
            {
                "classifier__C": [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0],
                "classifier__class_weight": [None, "balanced"],
            },
            6 if fast else 10,
        ),
        (
            "Random Forest (Tuned)",
            RandomForestClassifier(random_state=random_state, n_jobs=1),
            False,
            {
                "classifier__n_estimators": [150, 250] if fast else [150, 250, 350],
                "classifier__max_depth": [None, 10, 16, 24],
                "classifier__min_samples_split": [2, 5, 10],
                "classifier__min_samples_leaf": [1, 2, 4],
                "classifier__max_features": ["sqrt", "log2", 0.5],
                "classifier__class_weight": [None, "balanced", "balanced_subsample"],
            },
            6 if fast else 12,
        ),
        (
            "Gradient Boosting (Tuned)",
            GradientBoostingClassifier(random_state=random_state),
            False,
            {
                "classifier__n_estimators": [100, 150] if fast else [100, 150, 200],
                "classifier__learning_rate": [0.03, 0.05, 0.1],
                "classifier__max_depth": [2, 3, 4],
                "classifier__min_samples_leaf": [5, 10, 20],
                "classifier__subsample": [0.8, 1.0],
                "classifier__max_features": ["sqrt", None],
            },
            4 if fast else 8,
        ),
    ]

    tuned_searches = {}
    tuned_rows = []
    for name, est, scale_num, param_dist, n_iter in search_specs:
        pipe = build_model_pipeline(
            estimator=est,
            feature_cols=selected_features,
            scale_numeric=scale_num,
            dense_output=True,
        )
        search = RandomizedSearchCV(
            estimator=pipe,
            param_distributions=param_dist,
            n_iter=n_iter,
            scoring=scorers,
            refit="macro_f1",
            cv=cv,
            random_state=random_state,
            n_jobs=-1,
            verbose=0,
        )
        search.fit(X_train[selected_features], y_train)
        best_idx = search.best_index_
        tuned_searches[name] = search
        tuned_rows.append(
            {
                "Model": name,
                "Macro-F1": float(search.cv_results_["mean_test_macro_f1"][best_idx]),
                "Recall Berat/Kritis": float(search.cv_results_["mean_test_recall_berat_kritis"][best_idx]),
                "QWK": float(search.cv_results_["mean_test_qwk"][best_idx]),
                "Balanced Acc": float(search.cv_results_["mean_test_balanced_accuracy"][best_idx]),
            }
        )

    tuned_df = pd.DataFrame(tuned_rows).sort_values("Macro-F1", ascending=False).reset_index(drop=True)
    print(tuned_df.round(4).to_string(index=False))

    best_model_name = str(tuned_df.loc[0, "Model"])
    best_search = tuned_searches[best_model_name]
    best_pipeline = best_search.best_estimator_
    print(f"\nModel terpilih: {best_model_name}")
    print(f"Best params   : {best_search.best_params_}")

    print("\n[3/5] Mengevaluasi threshold skrining pada probabilitas out-of-fold...")
    oof_proba = cross_val_predict(
        clone(best_pipeline),
        X_train[selected_features],
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )
    thr_grid = np.round(np.arange(0.10, 0.91, 0.05), 2)
    thr_a = evaluate_threshold_grid(y_train, oof_proba, option="A", thresholds=thr_grid)
    thr_b = evaluate_threshold_grid(y_train, oof_proba, option="B", thresholds=thr_grid)

    opt = screening_option.strip().upper()
    active_thr_df = thr_a if opt == "A" else thr_b
    eligible = active_thr_df[active_thr_df["recall_berat_kritis"] >= target_severe_recall]
    if not eligible.empty:
        default_threshold = float(eligible["threshold"].max())
    else:
        default_threshold = float(
            active_thr_df.loc[active_thr_df["recall_berat_kritis"].idxmax(), "threshold"]
        )
    print(f"Threshold default terpilih: Opsi {opt}, threshold = {default_threshold:.2f}")

    print("\n[4/5] Evaluasi final SATU KALI pada hold-out test set...")
    y_test_pred = best_pipeline.predict(X_test[selected_features])
    y_test_proba = best_pipeline.predict_proba(X_test[selected_features])
    test_metrics = evaluate_predictions(y_test, y_test_pred)
    cm_counts = confusion_matrix_df(y_test, y_test_pred)
    test_thr_eval = evaluate_threshold_grid(
        y_test, y_test_proba, option=opt, thresholds=[default_threshold]
    ).to_dict(orient="records")[0]

    for k, v in test_metrics.items():
        print(f"  {k:28s}: {v:.4f}")

    print("\n[5/5] Menghitung ringkasan SHAP, analisis bias, dan menyimpan artefak...")
    preprocessor = best_pipeline.named_steps["preprocessor"]
    clf = best_pipeline.named_steps["classifier"]
    feature_names = list(preprocessor.get_feature_names_out())

    rng = np.random.default_rng(random_state)
    bg_idx = rng.choice(len(X_train), size=min(100, len(X_train)), replace=False)
    ex_idx = rng.choice(len(X_test), size=min(150, len(X_test)), replace=False)
    X_bg = np.asarray(preprocessor.transform(X_train.iloc[bg_idx][selected_features]), dtype=float)
    X_ex = np.asarray(preprocessor.transform(X_test.iloc[ex_idx][selected_features]), dtype=float)

    shap_severe = compute_severe_shap(clf, X_bg, X_ex)
    mean_abs_shap = (
        pd.Series(np.abs(shap_severe).mean(axis=0), index=feature_names)
        .sort_values(ascending=False)
    )

    test_risk_prob = compute_screening_probability(y_test_proba, option=opt)
    test_flagged = test_risk_prob >= default_threshold
    bias_summary = compute_subgroup_bias(
        df.loc[X_test.index, list(SENSITIVE_FEATURES)],
        y_test,
        y_test_pred,
        test_flagged,
    )

    # Referensi rentang/kategori fitur untuk form input Streamlit
    feature_reference = {}
    for col in selected_features:
        if pd.api.types.is_numeric_dtype(X_train[col]):
            feature_reference[col] = {
                "type": "numeric",
                "min": float(X_train[col].min()),
                "max": float(X_train[col].max()),
                "median": float(X_train[col].median()),
            }
        else:
            feature_reference[col] = {
                "type": "categorical",
                "options": sorted(X_train[col].dropna().astype(str).unique().tolist()),
                "mode": str(X_train[col].mode().iloc[0]),
            }

    target_counts = df[TARGET_COLUMN].value_counts().reindex(TARGET_CLASSES)
    dataset_target_dist = [
        {
            "kelas": str(cls),
            "jumlah": int(target_counts[cls]),
            "persen": round(float(target_counts[cls] / len(df) * 100), 2),
        }
        for cls in TARGET_CLASSES
    ]

    model_path = MODELS_DIR / "model.joblib"
    metadata_path = MODELS_DIR / "model_metadata.json"
    shap_bg_path = MODELS_DIR / "shap_background.npy"

    joblib.dump(best_pipeline, model_path)
    np.save(shap_bg_path, X_bg[:50])

    metadata = {
        "model_name": best_model_name,
        "best_params": {
            k: (v.item() if isinstance(v, np.generic) else v)
            for k, v in best_search.best_params_.items()
        },
        "selected_features": selected_features,
        "include_counseling": include_counseling,
        "include_sensitive": include_sensitive,
        "include_location_and_pt": include_location_and_pt,
        "excluded_open_decision_features": [
            c for c in all_candidate_features if c not in selected_features
        ],
        "ablation_comparison": ablation_df.round(4).to_dict(orient="records"),
        "target_column": TARGET_COLUMN,
        "target_classes": list(TARGET_CLASSES),
        "dataset_rows": int(len(df)),
        "dataset_cols": int(df.shape[1]),
        "dataset_target_distribution": dataset_target_dist,
        "screening_option": opt,
        "default_threshold": default_threshold,
        "threshold_curve_A": thr_a.to_dict(orient="records"),
        "threshold_curve_B": thr_b.to_dict(orient="records"),
        "cv_comparison": cv_comparison_df.round(4).to_dict(orient="records"),
        "tuned_comparison": tuned_df.round(4).to_dict(orient="records"),
        "test_metrics": {k: round(float(v), 4) for k, v in test_metrics.items()},
        "test_threshold_eval": test_thr_eval,
        "confusion_matrix_counts": cm_counts.to_dict(orient="index"),
        "top_shap_features": {
            k: round(float(v), 4) for k, v in mean_abs_shap.head(15).items()
        },
        "bias_summary": bias_summary,
        "feature_reference": feature_reference,
    }

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(
            metadata,
            f,
            ensure_ascii=False,
            indent=2,
            default=lambda o: o.item() if isinstance(o, np.generic) else str(o),
        )

    print(f"\nSelesai! Artefak tersimpan:")
    print(f"  - {model_path}")
    print(f"  - {metadata_path}")
    print(f"  - {shap_bg_path}")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Latih model skrining distres mahasiswa Indonesia dan simpan ke models/."
    )
    parser.add_argument(
        "--source-csv",
        type=Path,
        default=None,
        help="Opsional: path CSV lokal Indonesia untuk disalin ke data/.",
    )
    parser.add_argument(
        "--keep-old",
        action="store_true",
        help="Jangan hapus dataset lama di folder data/.",
    )
    parser.add_argument(
        "--include-counseling",
        action="store_true",
        help="Sertakan kembali kolom akses_layanan_konseling (default dibuang karena reverse causality).",
    )
    parser.add_argument(
        "--no-counseling",
        action="store_true",
        help="Keluarkan kolom akses_layanan_konseling dari fitur model (default).",
    )
    parser.add_argument(
        "--include-location-pt",
        action="store_true",
        help="Sertakan kembali provinsi_domisili_kampus & status_perguruan_tinggi (default dibuang).",
    )
    parser.add_argument(
        "--no-sensitive",
        action="store_true",
        help="Keluarkan seluruh fitur sensitif termasuk golongan_ukt dari fitur model.",
    )
    parser.add_argument(
        "--all-18",
        action="store_true",
        help="Gunakan seluruh 18 fitur kandidat (termasuk konseling, provinsi, status PT, dan UKT).",
    )
    parser.add_argument(
        "--option",
        choices=["A", "B"],
        default="A",
        help="Opsi threshold skrining default (A: P(Berat/Kritis), B: P(Sedang)+P(Berat/Kritis)).",
    )
    parser.add_argument(
        "--target-recall",
        type=float,
        default=0.85,
        help="Target minimum Recall Berat / Kritis pada OOF train set untuk threshold default.",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Gunakan iterasi RandomizedSearchCV lebih sedikit agar selesai lebih cepat.",
    )
    args = parser.parse_args()

    include_counseling = True if args.all_18 else (args.include_counseling and not args.no_counseling)
    include_sensitive = True if args.all_18 else (not args.no_sensitive)
    include_location_and_pt = True if args.all_18 else (args.include_location_pt and not args.no_sensitive)

    train_and_save(
        source_csv=args.source_csv,
        clean_old=not args.keep_old,
        include_counseling=include_counseling,
        include_sensitive=include_sensitive,
        include_location_and_pt=include_location_and_pt,
        screening_option=args.option,
        target_severe_recall=args.target_recall,
        fast=args.fast,
    )


if __name__ == "__main__":
    main()
