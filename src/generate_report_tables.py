"""Ekspor hasil eksperimen dari models/model_metadata.json ke tabel Markdown.

Jalankan setelah `python src/train.py` (atau `notebooks/02_modeling.ipynb`) untuk
menghasilkan `docs/hasil_eksperimen_aktual.md` berisi seluruh tabel angka asli
yang siap disalin ke laporan (`docs/laporan_proyek.md`) dan slide presentasi.

Pemakaian:
    python src/generate_report_tables.py
"""

from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"
OUTPUT_PATH = PROJECT_ROOT / "docs" / "hasil_eksperimen_aktual.md"


def dicts_to_markdown_table(rows: list[dict], columns: list[str] | None = None) -> str:
    if not rows:
        return "_Tidak ada data._"
    cols = columns or list(rows[0].keys())
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    body = [
        "| " + " | ".join(str(row.get(c, "")) for c in cols) + " |"
        for row in rows
    ]
    return "\n".join([header, sep, *body])


def build_report_markdown(meta: dict) -> str:
    lines: list[str] = [
        "# Ringkasan Angka Hasil Eksperimen Aktual",
        "",
        "Dokumen ini dihasilkan otomatis dari `models/model_metadata.json`.",
        "",
        "## 1. Ringkasan Konfigurasi Model Terpilih",
        f"- **Model final:** `{meta.get('model_name')}`",
        f"- **Parameter terbaik:** `{meta.get('best_params')}`",
        f"- **Jumlah fitur bersih:** {len(meta.get('selected_features', []))} kolom "
        f"(`include_counseling={meta.get('include_counseling')}`, "
        f"`include_sensitive={meta.get('include_sensitive')}`, "
        f"`include_location_and_pt={meta.get('include_location_and_pt')}`, "
        f"fitur terbuka dibuang: `{meta.get('excluded_open_decision_features', [])}`)",
        f"- **Threshold skrining default:** Opsi `{meta.get('screening_option')}` "
        f"dengan ambang `{meta.get('default_threshold')}`",
        "",
        "## 1b. Uji Ablasi Keputusan Fitur Terbuka (Gradient Boosting, Stratified 5-Fold CV)",
        dicts_to_markdown_table(meta.get("ablation_comparison", [])),
        "",
        "## 2. Perbandingan 4 Model (Default vs Balanced — Stratified 5-Fold CV)",
        dicts_to_markdown_table(meta.get("cv_comparison", [])),
        "",
        "## 3. Hasil Hyperparameter Tuning (`RandomizedSearchCV`)",
        dicts_to_markdown_table(meta.get("tuned_comparison", [])),
        "",
        "## 4. Evaluasi Final pada Hold-out Test Set (20%)",
    ]

    tm = meta.get("test_metrics", {})
    test_rows = [{"Metrik": k, "Nilai": v} for k, v in tm.items()]
    lines.append(dicts_to_markdown_table(test_rows))
    lines.append("")

    thr_eval = meta.get("test_threshold_eval")
    if thr_eval:
        lines.append("## 5. Kinerja Threshold Skrining Terpilih di Test Set")
        lines.append(dicts_to_markdown_table([thr_eval]))
        lines.append("")

    cm = meta.get("confusion_matrix_counts", {})
    if cm:
        lines.append("## 6. Confusion Matrix (Test Set)")
        cm_rows = [{"Aktual / Prediksi": k, **v} for k, v in cm.items()]
        lines.append(dicts_to_markdown_table(cm_rows))
        lines.append("")

    top_shap = meta.get("top_shap_features", {})
    if top_shap:
        lines.append("## 7. Top-15 Faktor yang Berasosiasi dengan Kelas 'Berat / Kritis' (Mean |SHAP|)")
        shap_rows = [{"Fitur": k, "Mean |SHAP|": v} for k, v in top_shap.items()]
        lines.append(dicts_to_markdown_table(shap_rows))
        lines.append("")

    bias = meta.get("bias_summary", {})
    if bias:
        lines.append("## 8. Ringkasan Analisis Bias Subgrup (Test Set)")
        for col, rows in bias.items():
            lines.append(f"### Subgrup `{col}`")
            lines.append(dicts_to_markdown_table(rows))
            lines.append("")

    return "\n".join(lines).strip() + "\n"


def main() -> None:
    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Metadata tidak ditemukan di {METADATA_PATH}. "
            "Jalankan `python src/train.py` terlebih dahulu."
        )

    with open(METADATA_PATH, encoding="utf-8") as f:
        metadata = json.load(f)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    md_text = build_report_markdown(metadata)
    OUTPUT_PATH.write_text(md_text, encoding="utf-8")
    print(f"Ringkasan tabel hasil eksperimen tersimpan di: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
