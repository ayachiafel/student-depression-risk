"""Utilitas pengunduhan, pemuatan, dan validasi dataset Indonesia.

Dataset:
    Kesehatan Mental Mahasiswa Gen-Z Indonesia 2026 (Luthfi Muth'athohirin)
    Kaggle handle: luthfimuthathohirin/indonesia-kesehatan-mental-gen-z-akademik-2026
    Berkas utama: indonesia_kesehatan_mental_gen_z_akademik_enriched_2026.csv
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd

KAGGLE_DATASET_HANDLE = (
    "luthfimuthathohirin/indonesia-kesehatan-mental-gen-z-akademik-2026"
)
DATASET_FILENAME = "indonesia_kesehatan_mental_gen_z_akademik_enriched_2026.csv"
LEGACY_DATASET_FILES = (
    "Student_Depression_Dataset.csv",
    "Student Depression Dataset.csv",
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_DATASET_PATH = DEFAULT_DATA_DIR / DATASET_FILENAME

TARGET_COLUMN = "kategori_keparahan_depresi_kecemasan"
TARGET_CLASSES = ("Minimal", "Ringan", "Sedang", "Berat / Kritis")

# Kolom yang dibuang dari pemodelan sesuai Project.md bagian 4.2
DROP_COLUMNS = (
    "responden_id",
    "timestamp_survei",
    "teks_refleksi_kondisi_mental",
    "panjang_karakter_refleksi",
    "jumlah_kata_refleksi",
    "penalaran_psikologis_cot",
    "posterior_confidence",
    "indeks_beban_stres_kumulatif",
    "skor_resiliensi_psikologis",
    "rasio_defisit_tidur_terhadap_layar",
)

# Kolom fitur kandidat sesuai Project.md bagian 4.2, 7, dan 11
FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "akademik": (
        "jenjang_dan_rumpun_studi",
        "status_perguruan_tinggi",
        "semester_studi",
        "indeks_prestasi_kumulatif_ipk",
        "beban_sks_semester_ini",
    ),
    "demografi": (
        "provinsi_domisili_kampus",
    ),
    "finansial": (
        "golongan_ukt",
        "pengeluaran_bulanan_total_idr",
        "aktivitas_pekerjaan_sampingan",
        "skor_tekanan_finansial",
    ),
    "gaya_hidup": (
        "durasi_layar_harian_jam",
        "durasi_tidur_harian_jam",
        "kondisi_tempat_tinggal",
    ),
    "psikososial": (
        "skor_kecemasan_akademik",
        "skor_tekanan_masa_depan_karir",
        "skor_kesepian_dan_isolasi_sosial",
        "frekuensi_keluhan_somatik_mingguan",
    ),
    "layanan": (
        "akses_layanan_konseling",
    ),
}

CANDIDATE_FEATURES = tuple(
    col for cols in FEATURE_GROUPS.values() for col in cols
)
EXPECTED_COLUMNS = frozenset((*DROP_COLUMNS, *CANDIDATE_FEATURES, TARGET_COLUMN))


def validate_dataset_schema(df: pd.DataFrame) -> None:
    """Pastikan kolom penting dan kelas target sesuai spesifikasi Project.md."""
    missing_cols = EXPECTED_COLUMNS.difference(df.columns)
    if missing_cols:
        missing_str = ", ".join(sorted(missing_cols))
        raise ValueError(
            f"Skema dataset tidak sesuai. Kolom yang hilang: {missing_str}"
        )

    observed_classes = set(df[TARGET_COLUMN].dropna().unique())
    expected_classes = set(TARGET_CLASSES)
    unexpected_classes = observed_classes.difference(expected_classes)
    if unexpected_classes:
        raise ValueError(
            f"Ditemukan kelas target tidak dikenal: {sorted(unexpected_classes)}"
        )


def download_dataset(
    data_dir: Path | str = DEFAULT_DATA_DIR,
    force: bool = False,
) -> Path:
    """Unduh dataset terbaru melalui kagglehub dan salin ke folder data/."""
    target_dir = Path(data_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / DATASET_FILENAME

    if target_path.exists() and not force:
        return target_path

    import kagglehub

    downloaded_dir = Path(kagglehub.dataset_download(KAGGLE_DATASET_HANDLE))
    source_path = downloaded_dir / DATASET_FILENAME
    if not source_path.exists():
        csv_matches = list(downloaded_dir.rglob(DATASET_FILENAME))
        if not csv_matches:
            raise FileNotFoundError(
                f"Berkas '{DATASET_FILENAME}' tidak ditemukan di {downloaded_dir}"
            )
        source_path = csv_matches[0]

    shutil.copy2(source_path, target_path)
    return target_path


def load_dataset_from_kagglehub(
    file_path: str = DATASET_FILENAME,
    pandas_kwargs: dict | None = None,
) -> pd.DataFrame:
    """Muat dataset langsung sebagai DataFrame via KaggleDatasetAdapter.PANDAS."""
    import kagglehub
    from kagglehub import KaggleDatasetAdapter

    loader = getattr(kagglehub, "dataset_load", None) or kagglehub.load_dataset
    kwargs = {"pandas_kwargs": pandas_kwargs} if pandas_kwargs else {}
    df = loader(
        KaggleDatasetAdapter.PANDAS,
        KAGGLE_DATASET_HANDLE,
        file_path,
        **kwargs,
    )
    validate_dataset_schema(df)
    return df


def load_dataset(
    local_path: Path | str | None = None,
    use_kagglehub_if_missing: bool = True,
    save_local: bool = True,
) -> pd.DataFrame:
    """Muat dataset Indonesia dari data/ lokal, atau unduh dari Kaggle jika belum ada."""
    csv_path = Path(local_path) if local_path is not None else DEFAULT_DATASET_PATH

    if csv_path.exists():
        df = pd.read_csv(csv_path)
        validate_dataset_schema(df)
        return df

    if not use_kagglehub_if_missing:
        raise FileNotFoundError(
            f"Dataset tidak ditemukan di {csv_path}. "
            "Jalankan `python src/data_loader.py` untuk mengunduh dari Kaggle."
        )

    if save_local:
        downloaded_path = download_dataset(data_dir=csv_path.parent)
        df = pd.read_csv(downloaded_path)
        validate_dataset_schema(df)
        return df

    return load_dataset_from_kagglehub()


def remove_legacy_datasets(data_dir: Path | str = DEFAULT_DATA_DIR) -> list[Path]:
    """Hapus berkas dataset lama di folder data/ jika masih ada."""
    target_dir = Path(data_dir)
    removed: list[Path] = []
    for filename in LEGACY_DATASET_FILES:
        legacy_path = target_dir / filename
        if legacy_path.exists():
            legacy_path.unlink()
            removed.append(legacy_path)
    return removed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Siapkan dataset Indonesia di folder data/ dan validasi skemanya."
    )
    parser.add_argument(
        "--source-csv",
        type=Path,
        default=None,
        help="Opsional: salin dari berkas CSV lokal (mis. di folder Downloads) tanpa unduh ulang.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Timpa berkas dataset di data/ meskipun sudah ada.",
    )
    parser.add_argument(
        "--clean-old",
        action="store_true",
        help="Hapus dataset lama (Student_Depression_Dataset.csv / Student Depression Dataset.csv).",
    )
    args = parser.parse_args()

    DEFAULT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    if args.source_csv is not None:
        if not args.source_csv.exists():
            raise FileNotFoundError(f"Berkas sumber tidak ditemukan: {args.source_csv}")
        if args.force or not DEFAULT_DATASET_PATH.exists():
            shutil.copy2(args.source_csv, DEFAULT_DATASET_PATH)
        dataset_path = DEFAULT_DATASET_PATH
    else:
        dataset_path = download_dataset(data_dir=DEFAULT_DATA_DIR, force=args.force)

    if args.clean_old:
        removed = remove_legacy_datasets(DEFAULT_DATA_DIR)
        for path in removed:
            print(f"Dataset lama dihapus: {path}")

    df = load_dataset(local_path=dataset_path, use_kagglehub_if_missing=False)
    print(f"Dataset siap di: {dataset_path}")
    print(f"Ukuran data    : {df.shape[0]:,} baris x {df.shape[1]} kolom")
    print(f"Nilai kosong   : {int(df.isna().sum().sum())}")
    print(f"Baris duplikat : {int(df.duplicated().sum())}")
    print("\nDistribusi target:")
    counts = df[TARGET_COLUMN].value_counts().reindex(TARGET_CLASSES)
    pct = (counts / len(df) * 100).round(2)
    print(pd.DataFrame({"jumlah": counts, "persen": pct}))


if __name__ == "__main__":
    main()
