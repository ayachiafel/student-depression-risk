"""Metrik evaluasi multi-kelas ordinal dan analisis threshold skrining.

Sesuai Project.md bagian 5.1 dan 5.2:
- Metrik utama: Macro-F1, Recall per kelas (terutama Berat / Kritis),
  Quadratic Weighted Kappa (QWK), Balanced Accuracy, dan Confusion Matrix.
- Opsi threshold skrining:
  - Opsi A: tandai perlu perhatian bila P(Berat / Kritis) >= threshold.
  - Opsi B: tandai perlu perhatian bila P(Sedang) + P(Berat / Kritis) >= threshold.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    recall_score,
)

from src.data_loader import TARGET_CLASSES
from src.preprocessing import SEVERE_CLASS_INDEX, TARGET_TO_INT

CLASS_INDICES = tuple(range(len(TARGET_CLASSES)))
MODERATE_CLASS_INDEX = TARGET_TO_INT["Sedang"]


def recall_berat_kritis_score(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """Recall khusus untuk kelas prioritas 'Berat / Kritis'."""
    return float(
        recall_score(
            y_true,
            y_pred,
            labels=[SEVERE_CLASS_INDEX],
            average=None,
            zero_division=0,
        )[0]
    )


def qwk_score(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """Quadratic Weighted Kappa untuk target ordinal 4 kelas."""
    score = cohen_kappa_score(y_true, y_pred, weights="quadratic")
    return 0.0 if np.isnan(score) else float(score)


def get_cv_scorers() -> dict[str, object]:
    """Dictionary scorer untuk sklearn cross_validate dan RandomizedSearchCV."""
    return {
        "macro_f1": make_scorer(f1_score, average="macro", zero_division=0),
        "recall_berat_kritis": make_scorer(recall_berat_kritis_score),
        "qwk": make_scorer(qwk_score),
        "balanced_accuracy": make_scorer(balanced_accuracy_score),
    }


def evaluate_predictions(
    y_true: Sequence[int],
    y_pred: Sequence[int],
) -> dict[str, float]:
    """Hitung seluruh metrik evaluasi utama dan recall per kelas."""
    recalls = recall_score(
        y_true,
        y_pred,
        labels=list(CLASS_INDICES),
        average=None,
        zero_division=0,
    )
    metrics: dict[str, float] = {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_berat_kritis": float(recalls[SEVERE_CLASS_INDEX]),
        "qwk": qwk_score(y_true, y_pred),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }
    for idx, label in enumerate(TARGET_CLASSES):
        metrics[f"recall_{label}"] = float(recalls[idx])
    return metrics


def confusion_matrix_df(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    normalize: str | None = None,
) -> pd.DataFrame:
    """Confusion matrix berlabel kelas ordinal agar mudah dibaca & diplot."""
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(CLASS_INDICES),
        normalize=normalize,
    )
    return pd.DataFrame(
        cm,
        index=[f"Aktual: {c}" for c in TARGET_CLASSES],
        columns=[f"Prediksi: {c}" for c in TARGET_CLASSES],
    )


def compute_screening_probability(
    proba: np.ndarray,
    option: str = "A",
) -> np.ndarray:
    """Hitung skor probabilitas risiko skrining untuk Opsi A atau Opsi B."""
    proba_arr = np.asarray(proba, dtype=float)
    if proba_arr.ndim != 2 or proba_arr.shape[1] != len(TARGET_CLASSES):
        raise ValueError(
            f"Matriks probabilitas harus berukuran (n_samples, {len(TARGET_CLASSES)})."
        )

    opt = option.strip().upper()
    if opt == "A":
        return proba_arr[:, SEVERE_CLASS_INDEX]
    if opt == "B":
        return proba_arr[:, MODERATE_CLASS_INDEX] + proba_arr[:, SEVERE_CLASS_INDEX]
    raise ValueError("Parameter `option` harus 'A' atau 'B'.")


def evaluate_threshold_grid(
    y_true: Sequence[int],
    proba: np.ndarray,
    option: str = "A",
    thresholds: Sequence[float] | None = None,
) -> pd.DataFrame:
    """Evaluasi trade-off recall vs false alarm pada berbagai ambang keputusan."""
    y_arr = np.asarray(y_true, dtype=int)
    opt = option.strip().upper()
    risk_prob = compute_screening_probability(proba, option=opt)

    if opt == "A":
        y_pos = y_arr == SEVERE_CLASS_INDEX
    else:
        y_pos = np.isin(y_arr, [MODERATE_CLASS_INDEX, SEVERE_CLASS_INDEX])

    y_severe = y_arr == SEVERE_CLASS_INDEX
    grid = (
        np.round(np.arange(0.10, 0.91, 0.05), 2)
        if thresholds is None
        else np.asarray(thresholds, dtype=float)
    )

    rows = []
    for thr in grid:
        flagged = risk_prob >= thr
        tp = int(np.sum(flagged & y_pos))
        fp = int(np.sum(flagged & ~y_pos))
        fn = int(np.sum(~flagged & y_pos))
        tn = int(np.sum(~flagged & ~y_pos))

        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        false_alarm_rate = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        flagged_rate = float(np.mean(flagged))
        severe_recall = (
            float(np.sum(flagged & y_severe) / np.sum(y_severe))
            if np.sum(y_severe) > 0
            else 0.0
        )

        rows.append(
            {
                "option": opt,
                "threshold": float(thr),
                "recall": round(recall, 4),
                "recall_berat_kritis": round(severe_recall, 4),
                "precision": round(precision, 4),
                "false_alarm_rate": round(false_alarm_rate, 4),
                "flagged_rate": round(flagged_rate, 4),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
            }
        )

    return pd.DataFrame(rows)
