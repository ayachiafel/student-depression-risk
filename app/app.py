"""Aplikasi Web Streamlit: Sistem Skrining Tingkat Distres Mahasiswa.

Dirancang ringkas dan ramah bagi dosen wali / konselor:
- 3 menu jelas: Skrining Individu, Skrining Massal, dan Panduan & Kamus (dengan pencarian).
- Tingkat Kepekaan Skrining dapat dipilih langsung oleh dosen (Sangat Peka / Seimbang / Selektif).
- Skrining Individu: 7 pertanyaan kondisi psikososial/gaya hidup + 8 data akademik & gaya hidup wajib diisi.
- Skrining Massal: template CSV dilengkapi kolom `nama` untuk identifikasi di tabel hasil
  (tetap tidak dimasukkan ke model dan tidak disimpan), serta pewarnaan kategori (Merah/Oranye/Kuning/Hijau).
- Disclaimer jelas di atas, tanpa penyimpanan data, dan tanpa tombol Deploy.
"""

from __future__ import annotations

import html
import io
import json
import re
import sys
import textwrap
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import TARGET_CLASSES  # noqa: E402
from src.metrics import compute_screening_probability  # noqa: E402
from src.preprocessing import INT_TO_TARGET  # noqa: E402
from src.train import compute_severe_shap  # noqa: E402

MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "model.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
SHAP_BG_PATH = MODELS_DIR / "shap_background.npy"

FOREST = "#163826"
TEAL_OK = "#1E7F5C"
CORAL_RISK = "#D64545"

CLASS_COLORS = {
    "Minimal": "#1E7F5C",
    "Ringan": "#EAB308",
    "Sedang": "#F97316",
    "Berat / Kritis": "#DC2626",
}

ROW_STYLE_MAP: dict[str, tuple[str, str]] = {
    "Berat / Kritis": ("#FEE2E2", "#991B1B"),  # Merah
    "Sedang": ("#FFEDD5", "#9A3412"),          # Oranye
    "Ringan": ("#FEF9C3", "#854D0E"),          # Kuning
    "Minimal": ("#ECFDF5", "#065F46"),         # Hijau lembut
}

NAV_PAGES: list[str] = [
    "Skrining Individu",
    "Skrining Massal",
    "Panduan & Kamus",
]

# 7 kolom utama wajib untuk Skrining Massal mode ringkas
CORE_FEATURES: tuple[str, ...] = (
    "frekuensi_keluhan_somatik_mingguan",
    "durasi_tidur_harian_jam",
    "golongan_ukt",
    "skor_tekanan_finansial",
    "skor_kecemasan_akademik",
    "skor_tekanan_masa_depan_karir",
    "skor_kesepian_dan_isolasi_sosial",
)

# Pilihan Tingkat Kepekaan yang dapat langsung dipilih dosen
SENSITIVITY_PRESETS: list[dict[str, object]] = [
    {
        "label": "Sangat Peka (Batas 25%): Tangkap lebih banyak mahasiswa berisiko",
        "short": "Sangat Peka (25%)",
        "threshold": 0.25,
        "option": "A",
        "desc": "Menangkap hingga ±94% kasus berat. Cocok jika dosen/konselor memiliki waktu untuk memeriksa lebih banyak mahasiswa agar sangat sedikit yang terlewat.",
    },
    {
        "label": "Seimbang / Disarankan (Batas 40%): Pengaturan bawaan terbaik",
        "short": "Seimbang (40%)",
        "threshold": 0.40,
        "option": "A",
        "desc": "Pilihan paling seimbang (menangkap 87,8% kasus berat di data uji dengan alarm palsu sangat rendah 1,05%). Cocok untuk penggunaan sehari-hari.",
    },
    {
        "label": "Selektif (Batas 60%): Fokus pada kasus paling berat saja",
        "short": "Selektif (60%)",
        "threshold": 0.60,
        "option": "A",
        "desc": "Hanya menandai mahasiswa dengan indikasi risiko berat yang sangat kuat. Cocok saat kapasitas layanan konseling terbatas.",
    },
]

# Pilihan bahasa sehari-hari untuk 7 pertanyaan utama
SOMATIC_CHOICES: list[tuple[str, int]] = [
    ("Tidak pernah atau jarang sekali", 0),
    ("Sesekali (sekitar 1–2 hari dalam seminggu)", 2),
    ("Cukup sering (sekitar 3–4 hari dalam seminggu)", 4),
    ("Hampir setiap hari (5–7 hari dalam seminggu)", 6),
]

SLEEP_CHOICES: list[tuple[str, float]] = [
    ("Tidur cukup & teratur (umumnya lebih dari 7 jam)", 7.8),
    ("Cukup tidur (umumnya sekitar 6–7 jam)", 6.8),
    ("Agak kurang tidur (umumnya sekitar 5–6 jam)", 5.5),
    ("Sering begadang / sangat kurang tidur (kurang dari 5 jam)", 4.5),
]

FINANCIAL_CHOICES: list[tuple[str, int]] = [
    ("Aman / tidak terbebani biaya", 1),
    ("Sedikit terasa, masih terkendali", 2),
    ("Cukup terasa bebannya", 3),
    ("Cukup berat", 4),
    ("Sangat berat / kesulitan biaya", 5),
]

ACADEMIC_ANXIETY_CHOICES: list[tuple[str, int]] = [
    ("Tenang / tidak merasa cemas", 1),
    ("Sedikit cemas sesekali", 2),
    ("Cukup cemas saat ada tugas atau ujian", 3),
    ("Sering merasa cemas soal kuliah", 4),
    ("Sangat cemas / merasa kewalahan", 5),
]

CAREER_CHOICES: list[tuple[str, int]] = [
    ("Yakin / tidak khawatir", 1),
    ("Sedikit khawatir", 2),
    ("Cukup khawatir", 3),
    ("Sering khawatir soal kelulusan & kerja", 4),
    ("Sangat khawatir tentang masa depan", 5),
]

LONELINESS_CHOICES: list[tuple[str, int]] = [
    ("Tidak merasa kesepian (punya dukungan baik)", 1),
    ("Jarang merasa kesepian", 2),
    ("Kadang-kadang merasa kesepian", 3),
    ("Sering merasa kesepian / kurang teman cerita", 4),
    ("Sangat kesepian / merasa sendirian", 5),
]

SCREEN_CHOICES: list[tuple[str, float]] = [
    ("Ringan (kurang dari 6 jam/hari)", 5.0),
    ("Wajar (sekitar 6–8 jam/hari)", 7.5),
    ("Cukup tinggi (sekitar 8–10 jam/hari, rata-rata mahasiswa)", 8.5),
    ("Sangat tinggi (lebih dari 10 jam/hari)", 11.5),
]

EXPENSE_CHOICES: list[tuple[str, int]] = [
    ("Di bawah Rp 1,5 juta / bulan", 1_200_000),
    ("Rp 1,5 juta – Rp 3 juta / bulan", 2_250_000),
    ("Rp 3 juta – Rp 4,5 juta / bulan (rata-rata)", 3_550_000),
    ("Rp 4,5 juta – Rp 6 juta / bulan", 5_250_000),
    ("Di atas Rp 6 juta / bulan", 6_750_000),
]

UKT_FRIENDLY_LABELS: dict[str, str] = {
    "Penerima Beasiswa KIP-Kuliah / Penuh": "Penerima Beasiswa / KIP-Kuliah",
    "UKT Golongan 1-2 (Rp 500rb - 1jt)": "UKT Golongan 1–2 (Rp 500rb – 1jt)",
    "UKT Golongan 3-4 (Rp 2jt - 4jt)": "UKT Golongan 3–4 (Rp 2jt – 4jt)",
    "UKT Golongan 5-6 (Rp 5jt - 8jt)": "UKT Golongan 5–6 (Rp 5jt – 8jt)",
    "UKT Golongan 7-8 (> Rp 9jt)": "UKT Golongan 7–8 (di atas Rp 9jt)",
}

FEATURE_LABELS: dict[str, str] = {
    "jenjang_dan_rumpun_studi": "Rumpun / Jurusan Studi",
    "semester_studi": "Semester Saat Ini",
    "indeks_prestasi_kumulatif_ipk": "IPK Terakhir",
    "beban_sks_semester_ini": "Beban SKS Semester Ini",
    "golongan_ukt": "Kategori UKT / Beasiswa",
    "pengeluaran_bulanan_total_idr": "Perkiraan Pengeluaran Bulanan",
    "aktivitas_pekerjaan_sampingan": "Aktivitas Kerja Sampingan",
    "skor_tekanan_finansial": "Beban Keuangan & Biaya Hidup",
    "durasi_layar_harian_jam": "Kebiasaan Pakai HP / Laptop",
    "durasi_tidur_harian_jam": "Pola Tidur Harian",
    "kondisi_tempat_tinggal": "Tempat Tinggal Saat Kuliah",
    "skor_kecemasan_akademik": "Kecemasan Kuliah & Tugas",
    "skor_tekanan_masa_depan_karir": "Kekhawatiran Masa Depan & Karier",
    "skor_kesepian_dan_isolasi_sosial": "Rasa Kesepian / Dukungan Sosial",
    "frekuensi_keluhan_somatik_mingguan": "Keluhan Fisik Akibat Stres",
}

PII_WARNING_COLUMNS = frozenset(
    {"nim", "nrp", "npm", "email", "no_hp", "telepon"}
)
NAME_COLUMN_CANDIDATES = ("nama", "nama_lengkap", "name", "full_name")

CATEGORY_GUIDANCE: dict[str, dict[str, object]] = {
    "Minimal": {
        "headline": "Kondisi Relatif Stabil (Pemantauan Rutin)",
        "tone": "ok",
        "summary": "Mahasiswa tidak menunjukkan tanda tekanan berat saat ini. Fokus utama adalah menjaga kebiasaan sehat dan komunikasi terbuka.",
        "actions": [
            "Berikan apresiasi saat perwalian dan pastikan mahasiswa tahu pintu diskusi selalu terbuka.",
            "Anjurkan untuk mempertahankan pola tidur teratur, olahraga ringan, serta pergaulan yang positif.",
            "Cukup dipantau kembali pada sesi perwalian akademik berikutnya.",
        ],
    },
    "Ringan": {
        "headline": "Tekanan Ringan (Pendampingan Preventif)",
        "tone": "ok",
        "summary": "Mahasiswa mulai merasakan tekanan wajar dalam perkuliahan atau kehidupan sehari-hari. Perhatian ringan sejak dini membantu mencegah beban menumpuk.",
        "actions": [
            "Luangkan waktu 5–10 menit saat bimbingan untuk menanyakan kendala kuliah atau manajemen waktu.",
            "Bantu mahasiswa menyusun prioritas tugas/target semester agar tidak kewalahan mendekati ujian.",
            "Sampaikan secara santai bahwa layanan konseling kampus tersedia secara rahasia bila suatu saat ingin bercerita.",
            "Pantau kembali perkembangannya dalam 1 bulan ke depan.",
        ],
    },
    "Sedang": {
        "headline": "Tekanan Menengah (Perlu Pendampingan Terarah)",
        "tone": "warn",
        "summary": "Mahasiswa mengalami beban distres yang cukup terasa dan berpotensi mengganggu fokus kuliah maupun kesehatan bila dibiarkan.",
        "actions": [
            "Jadwalkan obrolan pribadi 1-on-1 dalam 1–2 minggu ke depan dengan pendekatan empatik dan tidak menghakimi.",
            "Tinjau beban akademik bersama (pengaturan jadwal tugas, bimbingan skripsi, atau strategi belajar).",
            "Tawarkan secara sukarela untuk menemui unit konseling kampus atau psikolog agar mendapat ruang dukungan yang tepat.",
            "Lakukan tindak lanjut (follow-up) kembali dalam 2–4 minggu untuk melihat perkembangannya.",
        ],
    },
    "Berat / Kritis": {
        "headline": "Prioritas Perhatian Segera (Arahkan ke Dukungan Profesional)",
        "tone": "danger",
        "summary": "Profil menunjukkan indikasi tekanan sangat tinggi. Mahasiswa sebaiknya segera mendapat perhatian empatik dan dukungan tenaga profesional.",
        "actions": [
            "Segera hubungi dan ajak berdiskusi secara privat, hangat, dan tanpa menghakimi (hindari menambah tekanan akademik terlebih dahulu).",
            "Dengarkan keluhannya dengan tenang, lalu arahkan serta bantu hubungkan secara sukarela ke unit layanan konseling kampus, psikolog klinis, atau Puskesmas/RS terdekat.",
            "Pertimbangkan keringanan/fleksibilitas akademik yang memungkinkan bersama prodi & konselor (misalnya penyesuaian tenggat tugas, beban SKS, atau cuti akademik).",
            "Lakukan pemantauan ulang dalam beberapa hari ke depan sambil menjaga penuh kerahasiaan mahasiswa.",
        ],
    },
}

# Daftar lengkap konten Panduan & Kamus (dapat dicari secara instan oleh dosen)
GUIDE_ENTRIES: list[dict[str, str]] = [
    {
        "kategori": "Istilah & Hasil",
        "judul": "Apa itu Batas Kepekaan (Threshold)?",
        "kata_kunci": "batas kepekaan threshold 25% 40% 60% sensitif selektif seimbang pengaturan",
        "isi": (
            "Batas Kepekaan adalah patokan yang dipakai sistem untuk menentukan kapan mahasiswa ditandai "
            "'Perlu Prioritas Perhatian'. Contoh: pada pilihan Seimbang (40%), begitu peluang mahasiswa "
            "masuk kategori Berat / Kritis mencapai 40% atau lebih, sistem langsung menandainya agar kasus "
            "berat tidak terlewat. Pilihan Sangat Peka (25%) menjaring lebih banyak mahasiswa (risiko terlewat "
            "sangat kecil), sedangkan Selektif (60%) hanya menandai kasus yang paling jelas berat."
        ),
    },
    {
        "kategori": "Istilah & Hasil",
        "judul": "Apa arti 4 Kategori Distres (Minimal, Ringan, Sedang, Berat / Kritis)?",
        "kata_kunci": "kategori minimal ringan sedang berat kritis tingkat keparahan distres arti hasil",
        "isi": (
            "Minimal berarti kondisi relatif stabil. Ringan berarti ada tekanan wajar yang masih mudah ditangani "
            "lewat bimbingan rutin. Sedang berarti beban psikologis cukup terasa dan disarankan bimbingan 1-on-1 "
            "serta tawaran konseling. Berat / Kritis berarti indikasi tekanan sangat tinggi sehingga perlu "
            "diprioritaskan segera untuk diskusi empatik dan rujukan sukarela ke konselor/psikolog."
        ),
    },
    {
        "kategori": "Istilah & Hasil",
        "judul": "Apa perbedaan Status 'Perlu Prioritas Perhatian' dan 'Pemantauan Rutin'?",
        "kata_kunci": "status tindak lanjut prioritas perhatian pemantauan rutin rekomendasi",
        "isi": (
            "'Perlu Prioritas Perhatian' muncul bila skor risiko mahasiswa melewati Batas Kepekaan yang Anda pilih, "
            "artinya mahasiswa sebaiknya didahulukan untuk diajak bicara dan ditawarkan rujukan konseling. "
            "'Pemantauan Rutin' berarti skor masih di bawah batas prioritas sehingga cukup dipantau berkala saat perwalian."
        ),
    },
    {
        "kategori": "Istilah & Hasil",
        "judul": "Apa arti 'Persentase Prioritas' di Skrining Massal?",
        "kata_kunci": "persentase prioritas massal persen csv excel ringkasan angka",
        "isi": (
            "Persentase Prioritas menunjukkan berapa persen mahasiswa di dalam file Excel/CSV yang Anda unggah "
            "masuk ke daftar 'Perlu Prioritas Perhatian'. Contoh: jika ada 100 mahasiswa dan Persentase Prioritas 6,5%, "
            "berarti sekitar 6–7 mahasiswa yang perlu diprioritaskan lebih dulu."
        ),
    },
    {
        "kategori": "Istilah & Hasil",
        "judul": "Apa arti Grafik 'Hal yang Paling Memengaruhi Hasil Ini' (SHAP)?",
        "kata_kunci": "grafik shap pengaruh merah hijau faktor risiko penyebab asosiasi",
        "isi": (
            "Grafik batang ini menjelaskan faktor apa saja yang paling berkaitan dengan hasil skrining mahasiswa tersebut. "
            "Batang merah ke kanan berarti faktor itu mendorong perkiraan risiko menjadi lebih tinggi (misalnya keluhan fisik "
            "sering atau kurang tidur), sedangkan batang hijau ke kiri berarti faktor itu ikut menurunkan risiko. "
            "Penting: grafik ini menunjukkan keterkaitan data, bukan vonis penyebab medis."
        ),
    },
    {
        "kategori": "Cara Pakai & Excel",
        "judul": "Mengapa di Individu ada isian IPK/SKS, bagaimana dengan Skrining Massal?",
        "kata_kunci": "ipk sks semester individu massal beda tiap anak template 7 kolom 15 kolom excel csv",
        "isi": (
            "Di Skrining Massal (Excel/CSV), setiap baris mewakili 1 mahasiswa, jadi Anda BISA mengisi IPK, Semester, "
            "dan SKS yang berbeda-beda untuk tiap mahasiswa dengan memakai 'Template Lengkap (15 Kolom)'. "
            "Namun jika Anda belum mengumpulkan data IPK/SKS dan hanya punya 7 jawaban utama angket, Anda tetap bisa "
            "memakai 'Template Ringkas (7 Kolom)', lalu kolom tambahan yang tidak ada akan otomatis diisi nilai rata-rata mahasiswa."
        ),
    },
    {
        "kategori": "Cara Pakai & Excel",
        "judul": "Bagaimana cara menyiapkan file Excel untuk Skrining Massal?",
        "kata_kunci": "excel csv upload unggah cara pakai template langkah format nama warna",
        "isi": (
            "1) Klik tombol Unduh Template (Lengkap atau Ringkas) di menu Skrining Massal. "
            "2) Buka file tersebut di Microsoft Excel atau Google Sheets. "
            "3) Isi kolom 'nama' dan data tiap mahasiswa pada baris baru tanpa mengubah judul kolom (hindari memasukkan NIM/email/no HP). "
            "4) Simpan dengan format CSV (Comma delimited / *.csv), lalu unggah kembali di aplikasi. "
            "Hasil daftar prioritas langsung diberi warna (Merah = Berat/Kritis, Oranye = Sedang, Kuning = Ringan) beserta kolom 'Saran Tindakan' yang dapat diunduh ke Excel."
        ),
    },
    {
        "kategori": "Penjelasan Pertanyaan",
        "judul": "Penjelasan 7 Pertanyaan Utama (Keluhan Fisik, Tidur, UKT, Keuangan, Kuliah, Karier, Kesepian)",
        "kata_kunci": "keluhan fisik somatik tidur begadang ukt keuangan finansial cemas kuliah tugas karier masa depan kesepian",
        "isi": (
            "Ketujuh pertanyaan bagian pertama adalah faktor yang paling kuat memengaruhi hasil skrining: "
            "(1) Keluhan fisik akibat stres (pusing, maag, tegang, sulit tenang, mudah lelah), "
            "(2) Kebiasaan tidur sehari-hari (cukup teratur vs sering begadang, cukup pilih gambaran umum tanpa perlu hitung jam persis), "
            "(3) Kategori UKT/Beasiswa, (4) Beban biaya hidup/keuangan, (5) Kecemasan soal kuliah/tugas/nilai, "
            "(6) Kekhawatiran soal kelulusan & karier, dan (7) Rasa kesepian atau kurang teman cerita."
        ),
    },
    {
        "kategori": "Penjelasan Pertanyaan",
        "judul": "Penjelasan 8 Data Akademik & Gaya Hidup Mahasiswa (IPK, SKS, Semester, Layar HP, Pengeluaran, dll.)",
        "kata_kunci": "wajib tambahan ipk sks semester layar hp laptop pengeluaran rumpun jurusan kerja sampingan tempat tinggal kos",
        "isi": (
            "Delapan data akademik dan gaya hidup (Semester, Jumlah SKS, IPK, Kebiasaan pakai HP/laptop, Pengeluaran bulanan, "
            "Rumpun studi, Kerja sampingan, dan Tempat tinggal) wajib diisi pada Skrining Individu agar estimasi mencerminkan "
            "profil mahasiswa secara utuh. Pada Skrining Massal, kolom-kolom tersebut tersedia pada Template Lengkap."
        ),
    },
    {
        "kategori": "Etika & Privasi",
        "judul": "Apakah data mahasiswa aman dan disimpan oleh aplikasi?",
        "kata_kunci": "privasi aman simpan data nama nim rahasia pii hapus etika",
        "isi": (
            "Aplikasi ini TIDAK menyimpan data apa pun ke server maupun database. Seluruh isian hanya diproses sementara "
            "di memori lalu hilang saat halaman ditutup. Kolom 'nama' pada Skrining Massal hanya dipakai untuk memudahkan "
            "dosen mengenali mahasiswa di tabel hasil (tidak dimasukkan ke perhitungan model), sedangkan kolom seperti "
            "'nim', 'email', atau 'no_hp' otomatis diabaikan demi menjaga privasi."
        ),
    },
    {
        "kategori": "Etika & Privasi",
        "judul": "Batas Penggunaan, Asal Data Latih, & Disclaimer Non-Klinis",
        "kata_kunci": "disclaimer diagnosis klinis psikolog konselor hukum sanksi seleksi dataset keterbatasan",
        "isi": (
            "Aplikasi ini adalah prototipe alat bantu skrining awal, BUKAN alat diagnosis medis maupun psikologis. "
            "Model dilatih dari dataset publik survei mahasiswa Indonesia 2026 (CC0 1.0), bukan penilaian psikolog atau "
            "kuesioner klinis baku (PHQ-9/DASS-21). Hasil tidak boleh dipakai untuk penilaian nilai kuliah, seleksi, "
            "atau sanksi akademik. Tindak lanjut nyata harus melibatkan konselor kampus atau tenaga kesehatan mental profesional."
        ),
    },
]


def build_specific_tips(inputs: dict[str, object]) -> list[str]:
    tips: list[str] = []
    if int(inputs.get("frekuensi_keluhan_somatik_mingguan", 0)) >= 4:
        tips.append(
            "<strong>Keluhan fisik sering muncul:</strong> Pusing, maag, tegang, atau cepat lelah yang berulang sering berkaitan dengan kelelahan mental, sehingga dianjurkan pemeriksaan ke klinik kampus/Puskesmas sekaligus memperbanyak istirahat."
        )
    if float(inputs.get("durasi_tidur_harian_jam", 7.0)) <= 5.5:
        tips.append(
            "<strong>Kurang tidur / sering begadang:</strong> Dorong perbaikan jam tidur secara bertahap dan hindari mengerjakan tugas mepet tenggat agar pemulihan fisik dan emosi membaik."
        )
    if (
        int(inputs.get("skor_tekanan_finansial", 1)) >= 4
        or "7-8" in str(inputs.get("golongan_ukt", ""))
        or "5-6" in str(inputs.get("golongan_ukt", ""))
    ):
        tips.append(
            "<strong>Beban biaya kuliah / keuangan:</strong> Informasikan opsi peninjauan atau cicilan UKT, informasi beasiswa, atau bantuan kemahasiswaan yang tersedia di kampus."
        )
    if int(inputs.get("skor_kecemasan_akademik", 1)) >= 4:
        tips.append(
            "<strong>Kecemasan kuliah &amp; tugas tinggi:</strong> Bantu memecah tugas besar atau skripsi menjadi target mingguan kecil yang realistis, dan jadwalkan bimbingan rutin singkat."
        )
    if int(inputs.get("skor_tekanan_masa_depan_karir", 1)) >= 4:
        tips.append(
            "<strong>Kekhawatiran masa depan &amp; karier:</strong> Arahkan mahasiswa ke pusat karier kampus, sesi mentoring alumni, atau diskusi pemetaan rencana pasca-lulus."
        )
    if int(inputs.get("skor_kesepian_dan_isolasi_sosial", 1)) >= 4:
        tips.append(
            "<strong>Merasa kesepian / kurang dukungan:</strong> Dorong keterlibatan perlahan di kelompok belajar, layanan konseling sebaya (peer counseling), serta jaga komunikasi hangat dari dosen wali."
        )
    return tips


def short_batch_recommendation(pred_label: str, flagged: bool) -> str:
    if flagged or pred_label == "Berat / Kritis":
        return "Prioritas segera: ajak diskusi empatik privat & arahkan ke konselor kampus / psikolog"
    if pred_label == "Sedang":
        return "Jadwalkan bimbingan pribadi 1-on-1 & tawarkan layanan konseling kampus"
    if pred_label == "Ringan":
        return "Obrolan ringan manajemen beban tugas saat perwalian & pantau 1 bulan"
    return "Pemantauan rutin saat perwalian semester berikutnya"


STUDENT_FACTOR_TIPS: dict[str, tuple[str, str]] = {
    "frekuensi_keluhan_somatik_mingguan": (
        "Keluhan Fisik Akibat Stres",
        "Tubuh Anda sedang memberi tanda kelelahan (seperti pusing, maag, tegang, atau mudah lelah). Ambil jeda istirahat teratur di sela kuliah, makan tepat waktu, coba latihan napas lambat 5 menit, dan periksakan diri ke klinik kampus atau Puskesmas bila keluhan sering berulang.",
    ),
    "durasi_tidur_harian_jam": (
        "Pola Tidur Harian",
        "Kurang tidur sangat memengaruhi suasana hati dan daya tahan stres. Coba jadwalkan jam tidur lebih konsisten (target 7 hingga 8 jam), jauhkan HP minimal 30 menit sebelum tidur, dan cicil tugas lebih awal agar tidak sering begadang.",
    ),
    "skor_kecemasan_akademik": (
        "Kecemasan Kuliah & Tugas",
        "Pecah tugas besar atau target kuliah menjadi langkah harian kecil yang realistis (misalnya 1 sampai 2 jam fokus lalu istirahat). Jangan ragu berdiskusi dengan dosen wali, dosen pengampu, atau teman sekelas saat menemui kendala.",
    ),
    "skor_tekanan_masa_depan_karir": (
        "Kekhawatiran Masa Depan & Karier",
        "Fokuskan energi pada satu langkah kecil yang bisa dikendalikan bulan ini, seperti merapikan CV, mengikuti satu pelatihan relevan, atau berkonsultasi dengan pusat karier kampus dan alumni, daripada memikirkan semua ketidakpastian sekaligus.",
    ),
    "skor_kesepian_dan_isolasi_sosial": (
        "Rasa Kesepian & Dukungan Sosial",
        "Anda tidak harus menanggung semuanya sendirian. Mulailah berbagi cerita dengan satu orang yang dipercaya (keluarga, teman dekat, atau konselor sebaya di kampus) dan luangkan waktu untuk aktivitas ringan bersama lingkungan yang nyaman.",
    ),
    "skor_tekanan_finansial": (
        "Beban Biaya & Keuangan",
        "Susun catatan kebutuhan prioritas bulanan dan jangan ragu menanyakan informasi keringanan atau cicilan UKT, peluang beasiswa, maupun bantuan dana kemahasiswaan yang tersedia di kampus.",
    ),
    "golongan_ukt": (
        "Beban Biaya Kuliah (UKT)",
        "Jika beban biaya kuliah terasa memberatkan, cari informasi resmi mengenai opsi peninjauan golongan UKT, cicilan pembayaran, atau program beasiswa melalui bagian kemahasiswaan atau dosen wali.",
    ),
    "pengeluaran_bulanan_total_idr": (
        "Pengelolaan Pengeluaran Bulanan",
        "Buat anggaran sederhana untuk kebutuhan pokok bulanan dan pisahkan dana darurat secukupnya agar tekanan biaya harian lebih terkendali.",
    ),
    "beban_sks_semester_ini": (
        "Beban SKS & Jadwal Kuliah",
        "Susun jadwal mingguan yang memberi ruang istirahat di antara jadwal kuliah padat, dan evaluasi jumlah SKS bersama dosen wali pada semester berikutnya agar tetap seimbang.",
    ),
    "semester_studi": (
        "Tekanan Tahap Semester Studi",
        "Tahap studi tertentu (terutama semester akhir) memang kerap terasa lebih berat. Buat rencana target mingguan bersama dosen pembimbing agar progres tetap berjalan tanpa memforsir diri.",
    ),
    "indeks_prestasi_kumulatif_ipk": (
        "Target & Capaian Akademik (IPK)",
        "Evaluasi cara belajar dan cari bantuan tutor sebaya atau diskusi dengan dosen untuk mata kuliah yang dirasa sulit; ingat bahwa nilai dapat diperbaiki bertahap sambil tetap menjaga kesehatan mental.",
    ),
    "durasi_layar_harian_jam": (
        "Kebiasaan Layar HP / Laptop",
        "Berikan jeda istirahat mata dan pikiran setiap 50 hingga 60 menit menatap layar, serta kurangi menggulir media sosial pada malam hari agar pikiran lebih tenang.",
    ),
    "aktivitas_pekerjaan_sampingan": (
        "Keseimbangan Kuliah & Kerja Sampingan",
        "Tinjau ulang pembagian jam kerja sampingan dan kuliah agar masih tersedia waktu istirahat yang memadai setiap pekan.",
    ),
    "kondisi_tempat_tinggal": (
        "Kenyamanan Lingkungan Tempat Tinggal",
        "Ciptakan sudut istirahat yang tenang dan rapi di tempat tinggal, serta tetap jaga komunikasi rutin dengan keluarga atau teman dekat agar merasa terhubung.",
    ),
    "jenjang_dan_rumpun_studi": (
        "Tuntutan Bidang Studi",
        "Manfaatkan kelompok belajar atau forum mahasiswa di rumpun studi Anda agar beban tugas dan praktikum terasa lebih ringan karena dijalani bersama.",
    ),
}


def resolve_base_feature(raw_name: str, selected_features: list[str]) -> str:
    """Kembalikan nama kolom fitur asli dari nama fitur hasil OneHotEncoder."""
    if raw_name in selected_features:
        return raw_name
    for base_col in sorted(selected_features, key=len, reverse=True):
        if raw_name.startswith(f"{base_col}_"):
            return base_col
    return raw_name


def build_student_self_care_tips(
    shap_items: list[tuple[str, str, float]],
) -> list[tuple[str, str]]:
    """Bangun saran mandiri untuk mahasiswa berdasarkan faktor berwarna merah (SHAP > 0)."""
    red_items = sorted(
        [(lbl, base, val) for lbl, base, val in shap_items if val > 0.002],
        key=lambda x: x[2],
        reverse=True,
    )
    tips: list[tuple[str, str]] = []
    seen_bases: set[str] = set()
    financial_seen = False

    for _lbl, base, _val in red_items:
        if base in seen_bases:
            continue
        if base in ("skor_tekanan_finansial", "golongan_ukt", "pengeluaran_bulanan_total_idr"):
            if financial_seen:
                continue
            financial_seen = True
        seen_bases.add(base)
        if base in STUDENT_FACTOR_TIPS:
            tips.append(STUDENT_FACTOR_TIPS[base])
        if len(tips) >= 4:
            break
    return tips


def compute_local_shap_items(
    model,
    X_one: pd.DataFrame,
    selected_features: list[str],
    shap_bg: np.ndarray | None,
    top_n: int = 6,
) -> list[tuple[str, str, float]]:
    """Hitung top-N kontribusi SHAP lokal: [(label_baca, kolom_asli, nilai_shap), ...]."""
    try:
        preprocessor = model.named_steps["preprocessor"]
        clf = model.named_steps["classifier"]
        X_trans = np.asarray(preprocessor.transform(X_one), dtype=float)
        feat_names = list(preprocessor.get_feature_names_out())
        bg = shap_bg if shap_bg is not None else X_trans

        shap_vals = compute_severe_shap(clf, bg, X_trans)[0]
        rows = [
            (
                format_transformed_feature_name(raw, selected_features),
                resolve_base_feature(raw, selected_features),
                float(val),
            )
            for raw, val in zip(feat_names, shap_vals)
        ]
        rows.sort(key=lambda r: abs(r[2]), reverse=True)
        return rows[:top_n]
    except Exception:
        return []


def _shorten_label(label: str, max_len: int = 24) -> str:
    cleaned = label.replace("Kategori UKT / Beasiswa: ", "").replace(" (di atas Rp 9jt)", "")
    return cleaned if len(cleaned) <= max_len else cleaned[: max_len - 1].rstrip() + "…"


def _draw_pdf_charts(
    fig: plt.Figure,
    ax_canvas,
    proba_row: np.ndarray,
    shap_items: list[tuple[str, str, float]],
) -> None:
    """Gambar 2 grafik berdampingan pada PDF: Peluang 4 Tingkat & Diagram Faktor SHAP."""
    ax_canvas.text(0.055, 0.708, "Rincian Peluang 4 Tingkat Distres", color=FOREST, fontsize=9.8, fontweight="bold")
    ax_prob = fig.add_axes([0.165, 0.545, 0.225, 0.145])
    probs_pct = [float(p * 100) for p in proba_row]
    bar_colors = [CLASS_COLORS.get(c, FOREST) for c in TARGET_CLASSES]
    y_pos = np.arange(len(TARGET_CLASSES))[::-1]
    ax_prob.barh(y_pos, probs_pct, color=bar_colors, height=0.58)
    ax_prob.set_yticks(y_pos)
    ax_prob.set_yticklabels(TARGET_CLASSES, fontsize=7.6, fontweight="bold", color="#16241B")
    ax_prob.set_xlim(0, 134)
    ax_prob.set_xticks([0, 50, 100])
    ax_prob.set_xlabel("Peluang (%)", fontsize=7.4, color="#4E5E55")
    ax_prob.tick_params(axis="x", labelsize=7.4)
    _style_ax(ax_prob)
    for yp, val in zip(y_pos, probs_pct):
        ax_prob.text(val + 3.0, yp, f"{val:.1f}%", va="center", fontsize=7.4, fontweight="bold", color="#16241B")

    ax_canvas.text(0.50, 0.708, "Hal yang Paling Memengaruhi Hasil Ini", color=FOREST, fontsize=9.8, fontweight="bold")
    if shap_items:
        ordered = sorted(shap_items, key=lambda r: r[2])
        labels_s = [_shorten_label(r[0], 23) for r in ordered]
        vals_s = [r[2] for r in ordered]
        colors_s = [CORAL_RISK if v > 0 else TEAL_OK for v in vals_s]

        ax_shap = fig.add_axes([0.705, 0.545, 0.245, 0.145])
        y_s = np.arange(len(ordered))
        ax_shap.barh(y_s, vals_s, color=colors_s, height=0.58)
        ax_shap.axvline(0, color=FOREST, lw=0.9)
        ax_shap.set_yticks(y_s)
        ax_shap.set_yticklabels(labels_s, fontsize=7.1, color="#16241B")
        ax_shap.set_xlabel("Merah: naikkan risiko | Hijau: turunkan", fontsize=6.9, color="#4E5E55")
        ax_shap.tick_params(axis="x", labelsize=7.0)
        _style_ax(ax_shap)
    else:
        ax_canvas.text(0.50, 0.62, "Grafik faktor pengaruh belum tersedia.", color="#596960", fontsize=8.5)


def build_counselor_pdf(
    student_name: str,
    pred_label: str,
    status_text: str,
    risk_score: float,
    sens_short: str,
    proba_row: np.ndarray,
    shap_items: list[tuple[str, str, float]],
    guide: dict[str, object],
    specific_tips: list[str],
) -> bytes:
    """Bangun laporan PDF A4 (1 halaman) versi Dosen / Konselor."""
    fig = plt.figure(figsize=(8.27, 11.69), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Header bar
    ax.add_patch(mpatches.Rectangle((0, 0.905), 1, 0.095, facecolor=FOREST, edgecolor="none"))
    ax.text(0.055, 0.962, "Laporan Hasil Skrining Awal", color="#FFFFFF", fontsize=14, fontweight="bold", va="center")
    timestamp_str = datetime.now().strftime("%d-%m-%Y %H:%M")
    display_name = student_name.strip() if student_name.strip() else "-"
    ax.text(0.055, 0.927, f"Nama Mahasiswa: {display_name}  |  Tanggal cetak: {timestamp_str}", color="#EEF9CC", fontsize=9.5, fontweight="bold", va="center")

    # Disclaimer strip
    ax.add_patch(mpatches.FancyBboxPatch((0.055, 0.838), 0.89, 0.052, boxstyle="round,pad=0.007", facecolor="#FFFDF7", edgecolor="#E6C98F", linewidth=1))
    disc_txt = textwrap.fill(
        "Disclaimer: Ini adalah prototipe alat bantu skrining awal, bukan alat diagnosis medis maupun psikologis. "
        "Hasil tidak boleh dipakai untuk menilai, menyeleksi, atau menghukum mahasiswa.",
        width=100,
    )
    ax.text(0.07, 0.864, disc_txt, color="#3D3527", fontsize=8.0, va="center")

    # 3 Summary cards
    cards = [
        ("PERKIRAAN KATEGORI", pred_label, "#F4F6F3", FOREST),
        ("STATUS TINDAK LANJUT", status_text, "#FEE2E2" if "Prioritas" in status_text else "#EEF9CC", "#991B1B" if "Prioritas" in status_text else FOREST),
        ("KEMUNGKINAN RISIKO TINGGI", f"{risk_score * 100:.1f}% ({sens_short})", "#F4F6F3", FOREST),
    ]
    for idx, (kicker, val, bg, fg) in enumerate(cards):
        x0 = 0.055 + idx * 0.305
        ax.add_patch(mpatches.FancyBboxPatch((x0, 0.742), 0.28, 0.078, boxstyle="round,pad=0.007", facecolor=bg, edgecolor="#D5DDD7", linewidth=0.9))
        ax.text(x0 + 0.014, 0.802, kicker, color="#596960", fontsize=7.2, fontweight="bold", va="center")
        ax.text(x0 + 0.014, 0.768, textwrap.fill(val, width=22), color=fg, fontsize=10.0, fontweight="bold", va="center")

    # 2 Side-by-side charts (Peluang + SHAP)
    _draw_pdf_charts(fig, ax, proba_row, shap_items)

    # Divider line above text section
    ax.plot([0.055, 0.945], [0.495, 0.495], color="#DDE7DF", lw=1.0)

    # Guidance & Specific Tips for Counselor
    y_cursor = 0.474
    ax.text(0.055, y_cursor, "Saran Tindak Lanjut untuk Dosen / Konselor", color=FOREST, fontsize=10.5, fontweight="bold")
    y_cursor -= 0.021
    ax.text(0.055, y_cursor, str(guide["headline"]), color="#991B1B" if guide["tone"] == "danger" else TEAL_OK, fontsize=9.0, fontweight="bold")
    y_cursor -= 0.022
    for line in textwrap.wrap(str(guide["summary"]), width=98):
        ax.text(0.055, y_cursor, line, color="#35443B", fontsize=8.2)
        y_cursor -= 0.017

    y_cursor -= 0.005
    for idx, act in enumerate(guide["actions"], start=1):  # type: ignore[arg-type]
        wrapped = textwrap.wrap(f"{idx}. {act}", width=96)
        for w_i, line in enumerate(wrapped):
            ax.text(0.07 if w_i == 0 else 0.09, y_cursor, line, color="#16241B", fontsize=8.2)
            y_cursor -= 0.017
        y_cursor -= 0.003

    if specific_tips and y_cursor > 0.12:
        y_cursor -= 0.008
        ax.text(0.055, y_cursor, "Perhatian Khusus Sesuai Kondisi yang Dipilih:", color=FOREST, fontsize=9.5, fontweight="bold")
        y_cursor -= 0.020
        for tip_html in specific_tips:
            clean_tip = html.unescape(re.sub(r"<[^>]+>", "", tip_html))
            wrapped = textwrap.wrap(f"- {clean_tip}", width=96)
            needed_h = len(wrapped) * 0.0165 + 0.004
            if y_cursor - needed_h < 0.048:
                break
            for w_i, line in enumerate(wrapped):
                ax.text(0.07 if w_i == 0 else 0.088, y_cursor, line, color="#35443B", fontsize=8.0)
                y_cursor -= 0.0165
            y_cursor -= 0.003

    ax.text(0.055, 0.024, "Dokumen Versi Dosen / Konselor | Sistem Skrining Distres Mahasiswa (tanpa penyimpanan data).", color="#6B7A71", fontsize=7.6)

    buf = io.BytesIO()
    fig.savefig(buf, format="pdf")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def build_student_pdf(
    student_name: str,
    pred_label: str,
    status_text: str,
    risk_score: float,
    proba_row: np.ndarray,
    shap_items: list[tuple[str, str, float]],
    student_tips: list[tuple[str, str]],
) -> bytes:
    """Bangun laporan PDF A4 (1 halaman) versi Mahasiswa berdasarkan faktor merah di diagram SHAP."""
    fig = plt.figure(figsize=(8.27, 11.69), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Header bar
    ax.add_patch(mpatches.Rectangle((0, 0.905), 1, 0.095, facecolor=FOREST, edgecolor="none"))
    ax.text(0.055, 0.962, "Ringkasan Skrining & Panduan Diri", color="#FFFFFF", fontsize=14, fontweight="bold", va="center")
    timestamp_str = datetime.now().strftime("%d-%m-%Y %H:%M")
    display_name = student_name.strip() if student_name.strip() else "-"
    ax.text(0.055, 0.927, f"Nama Mahasiswa: {display_name}  |  Tanggal cetak: {timestamp_str}", color="#EEF9CC", fontsize=9.5, fontweight="bold", va="center")

    # Friendly Disclaimer strip
    ax.add_patch(mpatches.FancyBboxPatch((0.055, 0.838), 0.89, 0.052, boxstyle="round,pad=0.007", facecolor="#FFFDF7", edgecolor="#E6C98F", linewidth=1))
    disc_txt = textwrap.fill(
        "Catatan: Hasil ini adalah gambaran skrining awal untuk membantu Anda mengenali hal yang perlu dijaga, "
        "bukan diagnosis medis atau psikologis. Anda selalu berhak mencari dukungan konselor kampus kapan pun dibutuhkan.",
        width=100,
    )
    ax.text(0.07, 0.864, disc_txt, color="#3D3527", fontsize=8.0, va="center")

    # 3 Student-friendly summary cards
    student_status = (
        "Disarankan segera berbincang dengan konselor"
        if "Prioritas" in status_text or pred_label in ("Berat / Kritis", "Sedang")
        else "Jaga rutinitas sehat & istirahat cukup"
    )
    cards = [
        ("GAMBARAN KONDISI SAAT INI", pred_label, "#F4F6F3", FOREST),
        ("LANGKAH UTAMA", student_status, "#FEE2E2" if "Prioritas" in status_text else "#EEF9CC", "#991B1B" if "Prioritas" in status_text else FOREST),
        ("INDIKATOR PERHATIAN", f"{risk_score * 100:.1f}%", "#F4F6F3", FOREST),
    ]
    for idx, (kicker, val, bg, fg) in enumerate(cards):
        x0 = 0.055 + idx * 0.305
        ax.add_patch(mpatches.FancyBboxPatch((x0, 0.742), 0.28, 0.078, boxstyle="round,pad=0.007", facecolor=bg, edgecolor="#D5DDD7", linewidth=0.9))
        ax.text(x0 + 0.014, 0.802, kicker, color="#596960", fontsize=7.2, fontweight="bold", va="center")
        ax.text(x0 + 0.014, 0.768, textwrap.fill(val, width=23), color=fg, fontsize=9.6, fontweight="bold", va="center")

    # 2 Side-by-side charts (Peluang + SHAP)
    _draw_pdf_charts(fig, ax, proba_row, shap_items)

    # Divider line
    ax.plot([0.055, 0.945], [0.495, 0.495], color="#DDE7DF", lw=1.0)

    # Actionable Student Advice driven by RED bars on SHAP chart
    y_cursor = 0.474
    ax.text(0.055, y_cursor, "Saran Hal yang Perlu Anda Atasi (Berdasarkan Faktor Merah di Diagram)", color=FOREST, fontsize=10.2, fontweight="bold")
    y_cursor -= 0.023

    if student_tips:
        intro_s = (
            "Pada diagram di atas, batang berwarna merah menunjukkan hal-hal yang paling mendorong naiknya beban distres Anda. "
            "Berikut langkah praktis yang bisa mulai Anda lakukan secara bertahap:"
        )
        for line in textwrap.wrap(intro_s, width=98):
            ax.text(0.055, y_cursor, line, color="#35443B", fontsize=8.2)
            y_cursor -= 0.017
        y_cursor -= 0.006

        min_text_y = 0.128  # Ruang aman di atas kotak dukungan hijau (top = 0.112)
        for idx, (title_t, body_t) in enumerate(student_tips, start=1):
            wrapped_body = textwrap.wrap(body_t, width=96)
            needed_h = 0.018 + len(wrapped_body) * 0.0165 + 0.006
            if y_cursor - needed_h < min_text_y:
                break
            ax.text(0.065, y_cursor, f"{idx}. Fokus pada {title_t}", color="#991B1B", fontsize=8.8, fontweight="bold")
            y_cursor -= 0.018
            for line in wrapped_body:
                ax.text(0.082, y_cursor, line, color="#16241B", fontsize=8.1)
                y_cursor -= 0.0165
            y_cursor -= 0.006
    else:
        ok_msg = (
            "Kabar baik! Faktor-faktor utama pada diagram Anda saat ini bersifat melindungi (berwarna hijau). "
            "Terus pertahankan pola tidur yang cukup, kebiasaan mengatur jadwal tugas dengan baik, olahraga ringan, "
            "serta komunikasi yang hangat bersama keluarga dan teman dekat."
        )
        for line in textwrap.wrap(ok_msg, width=98):
            ax.text(0.055, y_cursor, line, color="#16241B", fontsize=8.6)
            y_cursor -= 0.019

    # Supportive counseling box cleanly anchored at bottom
    box_y = 0.048
    ax.add_patch(mpatches.FancyBboxPatch((0.055, box_y), 0.89, 0.058, boxstyle="round,pad=0.007", facecolor="#EEF9CC", edgecolor="#B5DF52", linewidth=1))
    support_txt = textwrap.fill(
        "Butuh teman cerita yang aman? Anda sangat dianjurkan menghubungi unit layanan konseling kampus, dosen wali, "
        "psikolog, atau fasilitas kesehatan terdekat. Meminta bantuan adalah langkah bijak untuk merawat diri sendiri.",
        width=98,
    )
    ax.text(0.07, box_y + 0.029, support_txt, color=FOREST, fontsize=8.0, fontweight="bold", va="center")

    ax.text(0.055, 0.022, "Dokumen Versi Mahasiswa | Sistem Skrining Distres Mahasiswa (tanpa penyimpanan data).", color="#6B7A71", fontsize=7.6)

    buf = io.BytesIO()
    fig.savefig(buf, format="pdf")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def render_html(markup: str) -> None:
    """Render HTML tanpa spasi indentasi agar tidak pernah terbaca sebagai blok kode Markdown."""
    compact = "\n".join(line.lstrip() for line in markup.strip().splitlines())
    st.markdown(compact, unsafe_allow_html=True)


def inject_custom_css() -> None:
    render_html(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"], .stApp {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            color: #16241B;
        }

        .stAppDeployButton,
        [data-testid="stAppDeployButton"],
        [data-testid="stToolbarActions"],
        #MainMenu,
        footer {
            display: none !important;
            visibility: hidden !important;
        }

        .block-container {
            padding-top: 1.1rem !important;
            padding-bottom: 3rem !important;
            max-width: 1100px !important;
        }

        header[data-testid="stHeader"] {
            background: transparent !important;
        }

        .ms-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 12px;
            padding: 4px 0 14px 0;
            border-bottom: 1px solid #E5EBE6;
            margin-bottom: 14px;
        }
        .ms-brand { display: flex; align-items: center; gap: 13px; }
        .ms-monogram {
            width: 42px; height: 42px; border-radius: 12px;
            background: #163826; color: #A3E600;
            display: flex; align-items: center; justify-content: center;
            font-size: 1.05rem; font-weight: 800;
            box-shadow: 0 3px 10px rgba(22, 56, 38, 0.14);
        }
        .ms-brand-title {
            font-size: 1.32rem; font-weight: 800; color: #163826;
            line-height: 1.18; letter-spacing: -0.02em;
        }
        .ms-brand-sub { font-size: 0.84rem; color: #596960; font-weight: 500; }
        .ms-status-pill {
            background: #EEF9CC; color: #163826; border: 1px solid #CBEB73;
            border-radius: 999px; padding: 7px 15px; font-size: 0.78rem; font-weight: 700;
        }

        .ms-disclaimer {
            background: #FFFDF7; border: 1px solid #EFE0BE; border-left: 4px solid #D9822B;
            border-radius: 12px; padding: 11px 16px; margin: 12px 0 16px 0;
            font-size: 0.84rem; line-height: 1.5; color: #3D3527;
        }
        .ms-disclaimer strong { color: #163826; }

        .ms-intro {
            background: #F4F6F3; border: 1px solid #E2E8E2;
            border-radius: 18px; padding: 20px 24px; margin-bottom: 16px;
        }
        .ms-intro-title {
            font-size: 1.52rem; font-weight: 800; color: #163826;
            line-height: 1.22; letter-spacing: -0.02em; margin: 0 0 6px 0;
        }
        .ms-intro-desc { font-size: 0.92rem; color: #46574D; line-height: 1.56; margin: 0; }

        .ms-sens-box {
            background: #FFFFFF; border: 1px solid #DDE7DF; border-left: 4px solid #A3E600;
            border-radius: 14px; padding: 12px 16px; margin: 0 0 16px 0;
        }
        .ms-sens-note { font-size: 0.82rem; color: #4B5D53; margin-top: 4px; line-height: 1.45; }

        .ms-q-wrap { margin: 8px 0 4px 0; }
        .ms-q-row { display: flex; align-items: center; gap: 9px; margin-bottom: 3px; }
        .ms-q-badge {
            background: #163826; color: #A3E600; font-size: 0.74rem; font-weight: 800;
            width: 24px; height: 24px; border-radius: 50%;
            display: inline-flex; align-items: center; justify-content: center; flex-shrink: 0;
        }
        .ms-q-title { font-size: 0.95rem; font-weight: 700; color: #16241B; }
        .ms-q-hint { font-size: 0.80rem; color: #607067; margin: 0 0 4px 33px; line-height: 1.4; }

        .ms-dark-section {
            background: #163826; border-radius: 20px; padding: 24px 26px;
            color: #FFFFFF; margin: 18px 0 22px 0;
        }
        .ms-dark-title { font-size: 1.38rem; font-weight: 800; margin: 0 0 4px 0; }
        .ms-dark-sub { font-size: 0.86rem; color: #CFE0D5; margin: 0 0 16px 0; }
        .ms-dark-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; }
        @media (max-width: 780px) { .ms-dark-grid { grid-template-columns: 1fr; } }
        .ms-res-card {
            background: rgba(255, 255, 255, 0.09); border: 1px solid rgba(255, 255, 255, 0.16);
            border-radius: 16px; padding: 18px 20px;
        }
        .ms-res-card.spotlight { background: #A3E600; border-color: #B4F21E; color: #163826; }
        .ms-res-card.spotlight-danger { background: #FFEAE8; border: 2px solid #D64545; color: #5C1414; }
        .ms-res-kicker { font-size: 0.75rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; opacity: 0.85; }
        .ms-res-value { font-size: 1.46rem; font-weight: 800; margin-top: 6px; line-height: 1.18; }
        .ms-res-note { font-size: 0.82rem; margin-top: 6px; opacity: 0.92; line-height: 1.4; }

        .ms-prog-wrap {
            background: #FFFFFF; border: 1px solid #E2E8E2;
            border-radius: 16px; padding: 18px 20px; margin-bottom: 14px;
        }
        .ms-prog-item { margin-bottom: 15px; }
        .ms-prog-item:last-child { margin-bottom: 2px; }
        .ms-prog-top {
            display: flex; justify-content: space-between;
            font-size: 0.88rem; font-weight: 700; color: #16241B; margin-bottom: 7px;
        }
        .ms-prog-track { position: relative; height: 9px; background: #E8EDE9; border-radius: 999px; }
        .ms-prog-fill { position: relative; height: 9px; border-radius: 999px; }
        .ms-prog-knob {
            position: absolute; right: -6px; top: 50%; transform: translateY(-50%);
            width: 14px; height: 14px; border-radius: 50%;
            background: #FFFFFF; border: 3.5px solid #A3E600;
            box-shadow: 0 1px 4px rgba(0, 0, 0, 0.22);
        }

        .ms-advice-card {
            background: #FFFFFF; border: 1px solid #DDE7DF;
            border-radius: 18px; padding: 22px 24px; margin: 18px 0 16px 0;
        }
        .ms-advice-card.ok { border-top: 5px solid #1E7F5C; }
        .ms-advice-card.warn { border-top: 5px solid #D9822B; }
        .ms-advice-card.danger { border-top: 5px solid #D64545; background: #FFFDFC; }
        .ms-advice-head { font-size: 1.15rem; font-weight: 800; color: #163826; margin: 0 0 6px 0; }
        .ms-advice-sub { font-size: 0.90rem; color: #46574D; margin: 0 0 14px 0; line-height: 1.5; }
        .ms-advice-list { margin: 0 0 12px 0; padding-left: 20px; }
        .ms-advice-list li { font-size: 0.90rem; color: #1F2E25; line-height: 1.58; margin-bottom: 7px; }
        .ms-tips-box { background: #F4F6F3; border-radius: 12px; padding: 14px 18px; margin-top: 10px; }
        .ms-tips-title { font-size: 0.88rem; font-weight: 800; color: #163826; margin: 0 0 8px 0; }

        .ms-kpi-row {
            display: grid; grid-template-columns: repeat(4, 1fr);
            background: #FFFFFF; border: 1px solid #E2E8E2;
            border-radius: 16px; padding: 16px 10px; margin: 10px 0 20px 0;
        }
        @media (max-width: 780px) { .ms-kpi-row { grid-template-columns: repeat(2, 1fr); row-gap: 14px; } }
        .ms-kpi-item { text-align: center; padding: 4px 12px; border-right: 1px solid #E8EDE9; }
        .ms-kpi-item:last-child { border-right: none; }
        .ms-kpi-num { font-size: 1.50rem; font-weight: 800; color: #163826; line-height: 1.15; }
        .ms-kpi-lbl { font-size: 0.78rem; color: #5C6B62; font-weight: 600; margin-top: 4px; }

        .ms-step-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin-bottom: 18px; }
        @media (max-width: 780px) { .ms-step-grid { grid-template-columns: 1fr; } }
        .ms-step-card {
            background: #FFFFFF; border: 1px solid #E2E8E2;
            border-radius: 16px; padding: 18px 20px;
        }
        .ms-step-num {
            display: inline-block; background: #EEF9CC; color: #163826;
            font-size: 0.75rem; font-weight: 800; padding: 4px 10px; border-radius: 999px; margin-bottom: 8px;
        }
        .ms-step-title { font-size: 0.96rem; font-weight: 800; color: #163826; margin-bottom: 5px; }
        .ms-step-desc { font-size: 0.84rem; color: #4D5E54; line-height: 1.5; }

        .ms-section-divider {
            margin: 18px 0 12px 0;
            padding-top: 14px;
            border-top: 1px solid #E2E8E2;
        }
        .ms-section-heading {
            font-size: 1.04rem; font-weight: 800; color: #163826; margin: 0 0 3px 0;
        }
        .ms-section-sub { font-size: 0.82rem; color: #5C6B62; margin: 0 0 8px 0; }

        .ms-legend-bar {
            display: flex; flex-wrap: wrap; gap: 10px; margin: 6px 0 12px 0;
        }
        .ms-legend-pill {
            font-size: 0.78rem; font-weight: 700; padding: 4px 12px; border-radius: 999px;
        }

        .ms-guide-card {
            background: #FFFFFF; border: 1px solid #E2E8E2;
            border-radius: 15px; padding: 18px 20px; margin-bottom: 12px;
        }
        .ms-guide-cat {
            display: inline-block; background: #EEF9CC; color: #163826;
            font-size: 0.72rem; font-weight: 800; padding: 3px 10px; border-radius: 999px;
            margin-bottom: 7px; text-transform: uppercase; letter-spacing: 0.03em;
        }
        .ms-guide-title { font-size: 1.02rem; font-weight: 800; color: #163826; margin: 0 0 6px 0; }
        .ms-guide-body { font-size: 0.89rem; color: #35443B; line-height: 1.6; margin: 0; }

        div[data-testid="stForm"] {
            background: #FFFFFF; border: 1px solid #DFE7E0 !important;
            border-radius: 18px !important; padding: 22px 24px 24px 24px !important;
            box-shadow: 0 4px 18px rgba(22, 56, 38, 0.04);
        }
        div.stButton > button, div.stDownloadButton > button, div[data-testid="stFormSubmitButton"] > button {
            border-radius: 999px !important; font-weight: 700 !important; padding: 0.6rem 1.4rem !important;
        }
        div[data-testid="stFormSubmitButton"] > button[kind="primary"] {
            background-color: #163826 !important; color: #FFFFFF !important;
            border: 1px solid #163826 !important; font-size: 1.0rem !important; padding: 0.78rem 1.8rem !important;
        }
        div[data-testid="stFormSubmitButton"] > button[kind="primary"]:hover {
            background-color: #215238 !important; border-color: #215238 !important;
            box-shadow: 0 6px 18px rgba(22, 56, 38, 0.2) !important;
        }
        </style>
        """
    )


@st.cache_resource
def load_model_artifact():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


@st.cache_resource
def load_shap_background() -> np.ndarray | None:
    if not SHAP_BG_PATH.exists():
        return None
    return np.load(SHAP_BG_PATH)


@st.cache_data
def load_metadata() -> dict | None:
    if not METADATA_PATH.exists():
        return None
    with open(METADATA_PATH, encoding="utf-8") as f:
        return json.load(f)


def format_transformed_feature_name(raw_name: str, selected_features: list[str]) -> str:
    if raw_name in FEATURE_LABELS:
        return FEATURE_LABELS[raw_name]
    for base_col in sorted(selected_features, key=len, reverse=True):
        prefix = f"{base_col}_"
        if raw_name.startswith(prefix):
            val = raw_name[len(prefix) :]
            if base_col == "golongan_ukt":
                val = UKT_FRIENDLY_LABELS.get(val, val)
            base_label = FEATURE_LABELS.get(base_col, base_col)
            return f"{base_label}: {val}"
    return raw_name.replace("_", " ")


def render_shell_header() -> None:
    render_html(
        """
        <div class="ms-header">
            <div class="ms-brand">
                <div class="ms-monogram">MS</div>
                <div>
                    <div class="ms-brand-title">Skrining Distres Mahasiswa</div>
                    <div class="ms-brand-sub">Alat Bantu Skrining Awal untuk Dosen Wali &amp; Konselor Kampus</div>
                </div>
            </div>
            <div class="ms-status-pill">Non-Klinis · Data Tidak Disimpan</div>
        </div>
        """
    )


def render_top_disclaimer() -> None:
    render_html(
        """
        <div class="ms-disclaimer">
            <strong>Disclaimer:</strong> Aplikasi ini adalah <strong>prototipe alat bantu skrining awal</strong>,
            <strong>bukan alat diagnosis medis maupun psikologis</strong>. Model dilatih dari dataset publik, hasil <strong>tidak boleh</strong>
            dipakai untuk menilai, menyeleksi, atau menghukum mahasiswa, dan data yang dimasukkan tidak disimpan.
        </div>
        """
    )


def render_sensitivity_selector() -> tuple[str, float, str]:
    """Pemilih Tingkat Kepekaan langsung di halaman agar dosen bebas memilih tanpa buka sidebar."""
    labels = [str(item["label"]) for item in SENSITIVITY_PRESETS]
    if "sensitivity_choice" not in st.session_state:
        st.session_state["sensitivity_choice"] = labels[1]  # Default: Seimbang (40%)

    selected_lbl = st.selectbox(
        "Pilih Tingkat Kepekaan Skrining (bisa disesuaikan dengan kapasitas pendampingan Anda)",
        options=labels,
        index=labels.index(st.session_state["sensitivity_choice"])
        if st.session_state["sensitivity_choice"] in labels
        else 1,
        key="sensitivity_selector_widget",
    )
    st.session_state["sensitivity_choice"] = selected_lbl
    chosen = next(item for item in SENSITIVITY_PRESETS if item["label"] == selected_lbl)
    render_html(
        f'<div class="ms-sens-box"><div class="ms-sens-note">'
        f'<strong>Info pilihan Anda:</strong> {html.escape(str(chosen["desc"]))} '
        f'(Bingung arti batas kepekaan? Baca selengkapnya di menu <strong>Panduan &amp; Kamus</strong>.)'
        f"</div></div>"
    )
    return str(chosen["option"]), float(chosen["threshold"]), str(chosen["short"])


def render_kpi_strip(items: list[tuple[str, str]]) -> None:
    blocks = "".join(
        f'<div class="ms-kpi-item"><div class="ms-kpi-num">{html.escape(val)}</div>'
        f'<div class="ms-kpi-lbl">{html.escape(lbl)}</div></div>'
        for val, lbl in items
    )
    render_html(f'<div class="ms-kpi-row">{blocks}</div>')


def render_missing_model_notice() -> None:
    st.error("Berkas model terlatih (`models/model.joblib`) belum ditemukan.")
    st.code("python src/train.py", language="bash")


def _get_default_values(selected_features: list[str], feature_ref: dict) -> dict[str, object]:
    defaults: dict[str, object] = {}
    for col in selected_features:
        ref = feature_ref.get(col, {})
        if ref.get("type") == "categorical":
            opts = ref.get("options", [])
            defaults[col] = ref.get("mode", opts[0] if opts else "")
        else:
            med = ref.get("median", 0)
            if col == "pengeluaran_bulanan_total_idr":
                defaults[col] = int(round(float(med), -4))
            elif col in ("durasi_tidur_harian_jam", "durasi_layar_harian_jam"):
                defaults[col] = round(float(med), 1)
            elif col == "indeks_prestasi_kumulatif_ipk":
                defaults[col] = round(float(med), 2)
            else:
                defaults[col] = int(round(float(med)))
    return defaults


def _q_label(num: int, title: str, hint: str) -> None:
    render_html(
        f"""
        <div class="ms-q-wrap">
            <div class="ms-q-row">
                <span class="ms-q-badge">{num}</span>
                <span class="ms-q-title">{html.escape(title)}</span>
            </div>
            <div class="ms-q-hint">{html.escape(hint)}</div>
        </div>
        """
    )


def _style_ax(ax) -> None:
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#D5DDD7")
    ax.spines["bottom"].set_color("#D5DDD7")
    ax.tick_params(colors="#16241B", labelsize=9)


def render_page_skrining_individu(model, metadata: dict, shap_bg: np.ndarray | None) -> None:
    selected_features: list[str] = metadata["selected_features"]
    feature_ref: dict = metadata.get("feature_reference", {})
    defaults = _get_default_values(selected_features, feature_ref)

    render_html(
        """
        <div class="ms-intro">
            <div class="ms-intro-title">Skrining Individu</div>
            <p class="ms-intro-desc">
                Lengkapi seluruh isian di bawah ini sesuai kondisi mahasiswa, lalu klik tombol
                <strong>Periksa Hasil Skrining</strong>. Seluruh data hanya diproses sementara dan tidak disimpan.
            </p>
        </div>
        """
    )

    option, threshold, sens_short = render_sensitivity_selector()

    input_values: dict[str, object] = {}

    with st.form("form_skrining_individu"):
        render_html(
            """
            <div class="ms-section-heading">Identitas Cetak Laporan</div>
            <div class="ms-section-sub">Nama mahasiswa hanya ditampilkan pada hasil dan laporan PDF yang dicetak (tidak masuk ke perhitungan model dan tidak disimpan).</div>
            """
        )
        student_name = st.text_input(
            "Nama Mahasiswa *",
            placeholder="Contoh: Budi Santoso",
            key="individu_student_name",
        )
        render_html(
            """
            <div class="ms-section-divider">
                <div class="ms-section-heading">Bagian 1: Kondisi Keseharian &amp; Psikososial</div>
                <div class="ms-section-sub">Pilih gambaran yang paling sesuai dengan kondisi mahasiswa akhir-akhir ini.</div>
            </div>
            """
        )
        col_l, col_r = st.columns(2, gap="large")

        with col_l:
            _q_label(
                1,
                "Keluhan fisik yang dirasakan akhir-akhir ini",
                "Misalnya sering pusing, sakit kepala, maag, tegang, sulit tenang, atau mudah lelah.",
            )
            som_lbl = st.selectbox(
                "Keluhan fisik",
                options=[lbl for lbl, _ in SOMATIC_CHOICES],
                index=1,
                label_visibility="collapsed",
            )
            input_values["frekuensi_keluhan_somatik_mingguan"] = dict(SOMATIC_CHOICES)[som_lbl]

            _q_label(
                2,
                "Kebiasaan tidur mahasiswa akhir-akhir ini",
                "Pilih gambaran yang paling mendekati pola tidurnya sehari-hari.",
            )
            sleep_lbl = st.selectbox(
                "Kebiasaan tidur",
                options=[lbl for lbl, _ in SLEEP_CHOICES],
                index=1,
                label_visibility="collapsed",
            )
            input_values["durasi_tidur_harian_jam"] = dict(SLEEP_CHOICES)[sleep_lbl]

            _q_label(
                3,
                "Kategori biaya kuliah (UKT / Beasiswa)",
                "Pilih kelompok UKT atau status beasiswa mahasiswa.",
            )
            ukt_opts = feature_ref.get("golongan_ukt", {}).get(
                "options", list(UKT_FRIENDLY_LABELS.keys())
            )
            ukt_default = str(defaults.get("golongan_ukt", ukt_opts[0]))
            ukt_idx = ukt_opts.index(ukt_default) if ukt_default in ukt_opts else 0
            input_values["golongan_ukt"] = st.selectbox(
                "Kategori UKT",
                options=ukt_opts,
                index=ukt_idx,
                format_func=lambda x: UKT_FRIENDLY_LABELS.get(x, x),
                label_visibility="collapsed",
            )

            _q_label(
                4,
                "Beban keuangan / biaya hidup yang dirasakan",
                "Apakah mahasiswa merasa terbebani oleh biaya kuliah atau kebutuhan sehari-hari?",
            )
            fin_lbl = st.selectbox(
                "Beban keuangan",
                options=[lbl for lbl, _ in FINANCIAL_CHOICES],
                index=2,
                label_visibility="collapsed",
            )
            input_values["skor_tekanan_finansial"] = dict(FINANCIAL_CHOICES)[fin_lbl]

        with col_r:
            _q_label(
                5,
                "Rasa cemas terhadap kuliah, tugas, atau nilai",
                "Seberapa sering mahasiswa tampak atau mengaku cemas menghadapi perkuliahan?",
            )
            acad_lbl = st.selectbox(
                "Kecemasan kuliah",
                options=[lbl for lbl, _ in ACADEMIC_ANXIETY_CHOICES],
                index=2,
                label_visibility="collapsed",
            )
            input_values["skor_kecemasan_akademik"] = dict(ACADEMIC_ANXIETY_CHOICES)[acad_lbl]

            _q_label(
                6,
                "Kekhawatiran soal kelulusan & masa depan karier",
                "Apakah mahasiswa sering mencemaskan kelulusan atau pekerjaan setelah lulus?",
            )
            career_lbl = st.selectbox(
                "Kekhawatiran masa depan",
                options=[lbl for lbl, _ in CAREER_CHOICES],
                index=2,
                label_visibility="collapsed",
            )
            input_values["skor_tekanan_masa_depan_karir"] = dict(CAREER_CHOICES)[career_lbl]

            _q_label(
                7,
                "Rasa kesepian atau kurang teman cerita",
                "Apakah mahasiswa merasa sendirian atau kurang mendapatkan dukungan sosial?",
            )
            lone_lbl = st.selectbox(
                "Rasa kesepian",
                options=[lbl for lbl, _ in LONELINESS_CHOICES],
                index=2,
                label_visibility="collapsed",
            )
            input_values["skor_kesepian_dan_isolasi_sosial"] = dict(LONELINESS_CHOICES)[lone_lbl]

        render_html(
            """
            <div class="ms-section-divider">
                <div class="ms-section-heading">Bagian 2: Data Akademik &amp; Gaya Hidup Mahasiswa</div>
                <div class="ms-section-sub">Lengkapi seluruh 8 informasi di bawah ini sesuai kondisi mahasiswa sebelum memeriksa hasil.</div>
            </div>
            """
        )
        oc1, oc2 = st.columns(2, gap="large")

        with oc1:
            if "semester_studi" in selected_features:
                _q_label(8, "Semester saat ini *", "Isi angka semester yang sedang ditempuh (1 s.d. 14).")
                input_values["semester_studi"] = st.number_input(
                    "Semester saat ini",
                    min_value=1,
                    max_value=14,
                    value=None,
                    step=1,
                    placeholder="Contoh: 6",
                    label_visibility="collapsed",
                )
            if "beban_sks_semester_ini" in selected_features:
                _q_label(9, "Jumlah SKS semester ini *", "Isi total SKS yang diambil pada semester berjalan (1 s.d. 24).")
                input_values["beban_sks_semester_ini"] = st.number_input(
                    "Jumlah SKS yang diambil semester ini",
                    min_value=1,
                    max_value=24,
                    value=None,
                    step=1,
                    placeholder="Contoh: 20",
                    label_visibility="collapsed",
                )
            if "indeks_prestasi_kumulatif_ipk" in selected_features:
                _q_label(10, "IPK terakhir *", "Masukkan IPK terakhir mahasiswa (skala 0,00 s.d. 4,00).")
                input_values["indeks_prestasi_kumulatif_ipk"] = st.number_input(
                    "IPK terakhir (skala 0,00 – 4,00)",
                    min_value=0.0,
                    max_value=4.0,
                    value=None,
                    step=0.05,
                    format="%.2f",
                    placeholder="Contoh: 3.25",
                    label_visibility="collapsed",
                )
            if "durasi_layar_harian_jam" in selected_features:
                _q_label(11, "Kebiasaan menggunakan HP / laptop setiap hari *", "Pilih perkiraan durasi layar harian mahasiswa.")
                scr_lbl = st.selectbox(
                    "Kebiasaan menggunakan HP / laptop setiap hari",
                    options=[lbl for lbl, _ in SCREEN_CHOICES],
                    index=None,
                    placeholder="Pilih kebiasaan layar harian...",
                    label_visibility="collapsed",
                )
                input_values["durasi_layar_harian_jam"] = (
                    dict(SCREEN_CHOICES)[scr_lbl] if scr_lbl is not None else None
                )

        with oc2:
            if "pengeluaran_bulanan_total_idr" in selected_features:
                _q_label(12, "Perkiraan pengeluaran bulanan *", "Pilih rentang pengeluaran total mahasiswa per bulan.")
                exp_lbl = st.selectbox(
                    "Perkiraan pengeluaran bulanan mahasiswa",
                    options=[lbl for lbl, _ in EXPENSE_CHOICES],
                    index=None,
                    placeholder="Pilih rentang pengeluaran...",
                    label_visibility="collapsed",
                )
                input_values["pengeluaran_bulanan_total_idr"] = (
                    dict(EXPENSE_CHOICES)[exp_lbl] if exp_lbl is not None else None
                )
            if "jenjang_dan_rumpun_studi" in selected_features:
                _q_label(13, "Rumpun / bidang studi *", "Pilih kelompok jurusan atau rumpun ilmu mahasiswa.")
                opts = feature_ref.get("jenjang_dan_rumpun_studi", {}).get("options", [])
                input_values["jenjang_dan_rumpun_studi"] = st.selectbox(
                    "Rumpun / bidang studi",
                    options=opts,
                    index=None,
                    placeholder="Pilih rumpun studi...",
                    label_visibility="collapsed",
                )
            if "aktivitas_pekerjaan_sampingan" in selected_features:
                _q_label(14, "Aktivitas kerja sampingan *", "Pilih status pekerjaan sampingan mahasiswa saat ini.")
                opts = feature_ref.get("aktivitas_pekerjaan_sampingan", {}).get("options", [])
                input_values["aktivitas_pekerjaan_sampingan"] = st.selectbox(
                    "Aktivitas kerja sampingan",
                    options=opts,
                    index=None,
                    placeholder="Pilih aktivitas kerja sampingan...",
                    label_visibility="collapsed",
                )
            if "kondisi_tempat_tinggal" in selected_features:
                _q_label(15, "Tempat tinggal saat kuliah *", "Pilih kondisi tempat tinggal mahasiswa selama kuliah.")
                opts = feature_ref.get("kondisi_tempat_tinggal", {}).get("options", [])
                input_values["kondisi_tempat_tinggal"] = st.selectbox(
                    "Tempat tinggal saat kuliah",
                    options=opts,
                    index=None,
                    placeholder="Pilih tempat tinggal...",
                    label_visibility="collapsed",
                )

        st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
        submitted = st.form_submit_button(
            "Periksa Hasil Skrining",
            type="primary",
            width="stretch",
        )

    if submitted:
        student_name_clean = student_name.strip()
        missing_required = []
        if not student_name_clean:
            missing_required.append("Nama Mahasiswa")
        missing_required.extend(
            FEATURE_LABELS.get(col, col)
            for col in selected_features
            if input_values.get(col) is None or str(input_values.get(col)).strip() == ""
        )
        if missing_required:
            st.error(
                "Mohon lengkapi seluruh kolom wajib terlebih dahulu. "
                f"Kolom yang masih kosong: **{', '.join(missing_required)}**."
            )
            return

        X_one = pd.DataFrame([input_values])[selected_features]
        proba = model.predict_proba(X_one)
        pred_idx = int(np.argmax(proba[0]))
        pred_label = INT_TO_TARGET[pred_idx]
        risk_score = float(compute_screening_probability(proba, option=option)[0])
        needs_attention = risk_score >= threshold
        shap_items = compute_local_shap_items(model, X_one, selected_features, shap_bg, top_n=6)
        st.session_state["last_individu_result"] = {
            "student_name": student_name_clean,
            "input_values": dict(input_values),
            "proba_row": proba[0].copy(),
            "pred_label": pred_label,
            "risk_score": risk_score,
            "needs_attention": needs_attention,
            "sens_short": sens_short,
            "shap_items": shap_items,
        }

    saved_res = st.session_state.get("last_individu_result")
    if not saved_res:
        return

    student_name_display = str(saved_res.get("student_name", "-"))
    input_values = saved_res["input_values"]
    proba_row = saved_res["proba_row"]
    pred_label = saved_res["pred_label"]
    risk_score = saved_res["risk_score"]
    needs_attention = saved_res["needs_attention"]
    sens_short = saved_res["sens_short"]
    X_one = pd.DataFrame([input_values])[selected_features]
    shap_items = saved_res.get("shap_items")
    if shap_items is None:
        shap_items = compute_local_shap_items(model, X_one, selected_features, shap_bg, top_n=6)

    status_text = "Perlu Prioritas Perhatian" if needs_attention else "Pemantauan Rutin"
    spotlight_cls = "spotlight-danger" if needs_attention else "spotlight"
    status_note = (
        "Disarankan segera diajak berdiskusi empatik dan diarahkan ke layanan konseling kampus."
        if needs_attention
        else "Belum memerlukan rujukan segera; tetap jaga komunikasi terbuka saat bimbingan."
    )

    render_html(
        f"""
        <div class="ms-dark-section">
            <div class="ms-dark-title">Hasil Skrining Awal: {html.escape(student_name_display)}</div>
            <div class="ms-dark-sub">Ringkasan perkiraan tingkat distres (bukan diagnosis klinis)</div>
            <div class="ms-dark-grid">
                <div class="ms-res-card">
                    <div class="ms-res-kicker">Perkiraan Kategori</div>
                    <div class="ms-res-value">{html.escape(pred_label)}</div>
                    <div class="ms-res-note">Dari 4 tingkat: Minimal, Ringan, Sedang, Berat / Kritis</div>
                </div>
                <div class="ms-res-card {spotlight_cls}">
                    <div class="ms-res-kicker">Status Tindak Lanjut</div>
                    <div class="ms-res-value">{html.escape(status_text)}</div>
                    <div class="ms-res-note">{html.escape(status_note)}</div>
                </div>
                <div class="ms-res-card">
                    <div class="ms-res-kicker">Kemungkinan Risiko Tinggi</div>
                    <div class="ms-res-value">{risk_score * 100:.1f}%</div>
                    <div class="ms-res-note">Kepekaan dipilih: {html.escape(sens_short)}</div>
                </div>
            </div>
        </div>
        """
    )

    # Panduan Tindakan Konkret sesuai Hasil + Kondisi Menonjol Mahasiswa
    guide_key = "Berat / Kritis" if needs_attention else pred_label
    guide = CATEGORY_GUIDANCE.get(guide_key, CATEGORY_GUIDANCE["Sedang"])
    actions_html = "".join(f"<li>{html.escape(str(a))}</li>" for a in guide["actions"])  # type: ignore[index]
    specific_tips = build_specific_tips(input_values)
    tips_block = ""
    if specific_tips:
        tips_li = "".join(f"<li>{tip}</li>" for tip in specific_tips)
        tips_block = (
            '<div class="ms-tips-box">'
            '<div class="ms-tips-title">Perhatian Khusus Sesuai Kondisi yang Dipilih:</div>'
            f'<ul class="ms-advice-list" style="margin-bottom:0;">{tips_li}</ul>'
            "</div>"
        )

    render_html(
        f"""
        <div class="ms-advice-card {guide['tone']}">
            <div class="ms-advice-head">Apa yang Sebaiknya Dilakukan? ({html.escape(str(guide['headline']))})</div>
            <div class="ms-advice-sub">{html.escape(str(guide['summary']))}</div>
            <ol class="ms-advice-list">{actions_html}</ol>
            {tips_block}
        </div>
        """
    )

    student_tips = build_student_self_care_tips(shap_items)
    counselor_pdf = build_counselor_pdf(
        student_name=student_name_display,
        pred_label=pred_label,
        status_text=status_text,
        risk_score=risk_score,
        sens_short=sens_short,
        proba_row=proba_row,
        shap_items=shap_items,
        guide=guide,
        specific_tips=specific_tips,
    )
    student_pdf = build_student_pdf(
        student_name=student_name_display,
        pred_label=pred_label,
        status_text=status_text,
        risk_score=risk_score,
        proba_row=proba_row,
        shap_items=shap_items,
        student_tips=student_tips,
    )
    safe_slug = re.sub(r"[^a-zA-Z0-9]+", "_", student_name_display.lower()).strip("_")
    slug_suffix = f"_{safe_slug}" if safe_slug else ""

    btn_c1, btn_c2 = st.columns(2, gap="medium")
    with btn_c1:
        st.download_button(
            label="Unduh PDF untuk Dosen / Konselor  ↓",
            data=counselor_pdf,
            file_name=f"hasil_skrining_dosen{slug_suffix}.pdf",
            mime="application/pdf",
            type="primary",
            width="stretch",
        )
    with btn_c2:
        st.download_button(
            label="Unduh PDF untuk Mahasiswa  ↓",
            data=student_pdf,
            file_name=f"hasil_skrining_mahasiswa{slug_suffix}.pdf",
            mime="application/pdf",
            width="stretch",
        )

    col_prob, col_reason = st.columns([1.0, 1.2], gap="large")

    with col_prob:
        st.subheader("Rincian Peluang 4 Tingkat Distres")
        items_html = []
        for cls, p in zip(TARGET_CLASSES, proba_row):
            pct = float(p * 100)
            bar_w = max(pct, 1.8) if pct > 0 else 0.0
            bar_color = CLASS_COLORS.get(cls, FOREST)
            knob = '<span class="ms-prog-knob"></span>' if pct >= 0.5 else ""
            items_html.append(
                f'<div class="ms-prog-item">'
                f'<div class="ms-prog-top"><span>{html.escape(cls)}</span><span>{pct:.1f}%</span></div>'
                f'<div class="ms-prog-track">'
                f'<div class="ms-prog-fill" style="width:{bar_w:.1f}%;background:{bar_color};">{knob}</div>'
                f"</div></div>"
            )
        render_html(f'<div class="ms-prog-wrap">{"".join(items_html)}</div>')

    with col_reason:
        st.subheader("Hal yang Paling Memengaruhi Hasil Ini")
        st.caption(
            "Menampilkan faktor yang paling **berkaitan** (bukan penyebab medis) "
            "dengan naiknya (merah) atau turunnya (hijau) perkiraan risiko pada profil ini."
        )
        if shap_items:
            ordered = sorted(shap_items, key=lambda r: r[2])
            fig_shap, ax_shap = plt.subplots(figsize=(6.6, 3.4))
            fig_shap.patch.set_facecolor("#FFFFFF")
            bar_colors = [CORAL_RISK if r[2] > 0 else TEAL_OK for r in ordered]
            ax_shap.barh([r[0] for r in ordered], [r[2] for r in ordered], color=bar_colors, height=0.58)
            ax_shap.axvline(0, color=FOREST, lw=1.0)
            _style_ax(ax_shap)
            ax_shap.set_xlabel(
                "Arah pengaruh (kanan = mendorong risiko lebih tinggi | kiri = menurunkan risiko)",
                fontsize=8.5,
                color="#4E5E55",
            )
            plt.tight_layout()
            st.pyplot(fig_shap)
            plt.close(fig_shap)
        else:
            st.info("Penjelasan faktor otomatis belum dapat ditampilkan.")

    # Ringkasan Saran Mandiri untuk Mahasiswa (berdasarkan faktor merah di diagram)
    if student_tips:
        st_items_html = "".join(
            f"<li><strong>Fokus pada {html.escape(title_t)}:</strong> {html.escape(body_t)}</li>"
            for title_t, body_t in student_tips
        )
        render_html(
            f"""
            <div class="ms-advice-card ok" style="margin-top: 14px;">
                <div class="ms-advice-head">Ringkasan Saran untuk Mahasiswa (Berdasarkan Faktor Merah di Diagram)</div>
                <div class="ms-advice-sub">Saran mandiri berikut otomatis ikut tercetak pada <strong>PDF untuk Mahasiswa</strong> sesuai faktor yang paling mendorong risiko pada diagram di atas:</div>
                <ol class="ms-advice-list">{st_items_html}</ol>
            </div>
            """
        )


def _style_massal_rows(df: pd.DataFrame):
    """Warnai baris tabel Skrining Massal: Kritis (Merah), Sedang (Oranye), Ringan (Kuning), Minimal (Hijau)."""

    def highlight_row(row: pd.Series) -> list[str]:
        cat = str(row.get("Perkiraan Kategori", ""))
        bg, fg = ROW_STYLE_MAP.get(cat, ("#FFFFFF", "#16241B"))
        styles: list[str] = []
        for col_name in row.index:
            weight = "font-weight: 700;" if col_name in ("Nama", "Perkiraan Kategori", "Status Tindak Lanjut") else ""
            styles.append(f"background-color: {bg}; color: {fg}; {weight}")
        return styles

    return df.style.apply(highlight_row, axis=1)


def render_page_skrining_massal(model, metadata: dict) -> None:
    render_html(
        """
        <div class="ms-intro">
            <div class="ms-intro-title">Skrining Massal</div>
        </div>
        <div class="ms-step-grid">
            <div class="ms-step-card">
                <div class="ms-step-num">Langkah 1</div>
                <div class="ms-step-title">Pilih &amp; Unduh Template CSV</div>
                <div class="ms-step-desc">Pilih Template Lengkap (kolom nama + 15 fitur) atau Template Ringkas (kolom nama + 7 fitur utama).</div>
            </div>
            <div class="ms-step-card">
                <div class="ms-step-num">Langkah 2</div>
                <div class="ms-step-title">Isi Nama &amp; Data di Excel</div>
                <div class="ms-step-desc">Isi kolom <strong>nama</strong> dan data tiap mahasiswa di baris bawahnya (tanpa NIM/kontak), lalu simpan sebagai <strong>.csv</strong>.</div>
            </div>
            <div class="ms-step-card">
                <div class="ms-step-num">Langkah 3</div>
                <div class="ms-step-title">Unggah &amp; Lihat Hasil Berwarna</div>
                <div class="ms-step-desc">Sistem otomatis mengurutkan prioritas, memberi warna tiap tingkat (Merah/Oranye/Kuning), dan menyertakan saran tindakan.</div>
            </div>
        </div>
        """
    )

    option, threshold, sens_short = render_sensitivity_selector()

    selected_features: list[str] = metadata["selected_features"]
    feature_ref: dict = metadata.get("feature_reference", {})
    defaults = _get_default_values(selected_features, feature_ref)

    full_row = {"nama": "Contoh Mahasiswa 1", **defaults}
    full_template_df = pd.DataFrame([full_row])[["nama", *selected_features]]
    core_cols = [c for c in CORE_FEATURES if c in selected_features]
    simple_row = {"nama": "Contoh Mahasiswa 1", **{c: defaults[c] for c in core_cols}}
    simple_template_df = pd.DataFrame([simple_row])[["nama", *core_cols]]

    c_dl, c_up = st.columns([1.15, 1.35], gap="large")
    with c_dl:
        st.download_button(
            label="Unduh Template Lengkap: Nama + 15 Kolom (dengan IPK, SKS, dll.)  ↓",
            data=full_template_df.to_csv(index=False).encode("utf-8"),
            file_name="template_skrining_lengkap_15_kolom.csv",
            mime="text/csv",
            width="stretch",
        )
        st.download_button(
            label="Unduh Template Ringkas: Nama + 7 Kolom Utama Saja  ↓",
            data=simple_template_df.to_csv(index=False).encode("utf-8"),
            file_name="template_skrining_ringkas_7_kolom.csv",
            mime="text/csv",
            width="stretch",
        )
        with st.expander("Lihat panduan isi kolom Excel / CSV"):
            guide_rows = [
                {
                    "Nama Kolom CSV": "nama",
                    "Status": "Identitas Tampilan (tidak masuk model)",
                    "Arti": "Nama Mahasiswa",
                    "Contoh Isi": "Budi Santoso",
                }
            ]
            for col in selected_features:
                ref = feature_ref.get(col, {})
                status_col = "Wajib (7 Utama)" if col in CORE_FEATURES else "Opsional (bisa beda tiap anak)"
                if ref.get("type") == "categorical":
                    contoh = ", ".join(ref.get("options", [])[:3]) + (" ..." if len(ref.get("options", [])) > 3 else "")
                else:
                    contoh = f"Angka {ref.get('min')} s.d. {ref.get('max')}"
                guide_rows.append(
                    {
                        "Nama Kolom CSV": col,
                        "Status": status_col,
                        "Arti": FEATURE_LABELS.get(col, col),
                        "Contoh Isi": contoh,
                    }
                )
            st.dataframe(pd.DataFrame(guide_rows), hide_index=True, width="stretch")

    with c_up:
        uploaded = st.file_uploader(
            "Unggah berkas CSV data mahasiswa (mendukung kolom nama + 7 atau 15 fitur)",
            type=["csv"],
        )

    if uploaded is None:
        return

    try:
        batch_df = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Berkas CSV tidak dapat dibaca. Pastikan formatnya benar ({exc}).")
        return

    if batch_df.empty:
        st.warning("Berkas CSV yang diunggah masih kosong (belum ada baris data).")
        return

    lower_to_orig = {c.lower().strip(): c for c in batch_df.columns}
    detected_pii = sorted(PII_WARNING_COLUMNS.intersection(lower_to_orig.keys()))
    if detected_pii:
        st.warning(
            "Ditemukan kolom kontak/identitas sensitif pada file Anda "
            f"({', '.join(detected_pii)}). Demi privasi mahasiswa, kolom tersebut otomatis "
            "**diabaikan** dan tidak disertakan dalam hasil."
        )

    missing_core = [c for c in core_cols if c not in batch_df.columns]
    if missing_core:
        st.error(
            "Ada kolom utama yang belum lengkap di file CSV Anda. Gunakan salah satu tombol "
            "**Unduh Template** di sebelah kiri agar nama kolomnya pas. "
            f"Kolom utama yang kurang: {', '.join(missing_core)}"
        )
        return

    # Ambil kolom nama bila tersedia di CSV (hanya untuk tampilan, tidak dimasukkan ke model)
    name_col = next((lower_to_orig[cand] for cand in NAME_COLUMN_CANDIDATES if cand in lower_to_orig), None)
    if name_col is not None:
        raw_names = batch_df[name_col].fillna("").astype(str).str.strip()
        display_names = [
            nm if nm else f"Mahasiswa #{idx + 1}" for idx, nm in enumerate(raw_names)
        ]
    else:
        display_names = [f"Mahasiswa #{idx + 1}" for idx in range(len(batch_df))]

    # Isi otomatis hanya kolom opsional yang tidak ada di file CSV (mis. saat memakai Template Ringkas 7 Kolom)
    X_batch = pd.DataFrame(index=batch_df.index)
    auto_filled_cols: list[str] = []
    for col in selected_features:
        if col in batch_df.columns:
            X_batch[col] = batch_df[col]
        else:
            X_batch[col] = defaults[col]
            auto_filled_cols.append(FEATURE_LABELS.get(col, col))

    if auto_filled_cols:
        st.info(
            "**Mode Ringkas aktif:** Kolom tambahan berikut tidak ada di file Anda sehingga otomatis "
            f"diisi nilai rata-rata mahasiswa: {', '.join(auto_filled_cols)}. Jika ingin memasukkan "
            "data berbeda tiap mahasiswa (seperti IPK/SKS/Semester), gunakan **Template Lengkap 15 Kolom**."
        )

    proba = model.predict_proba(X_batch[selected_features])
    pred_indices = np.argmax(proba, axis=1)
    pred_labels = [INT_TO_TARGET[int(i)] for i in pred_indices]
    risk_scores = compute_screening_probability(proba, option=option)
    flagged = risk_scores >= threshold

    out_df = pd.DataFrame(
        {
            "No. Baris CSV": np.arange(1, len(batch_df) + 1),
            "Nama": display_names,
            "Status Tindak Lanjut": np.where(flagged, "Perlu Prioritas Perhatian", "Pemantauan Rutin"),
            "Perkiraan Kategori": pred_labels,
            "Skor Risiko (%)": np.round(risk_scores * 100, 1),
            "Saran Tindakan": [
                short_batch_recommendation(lbl, bool(fl))
                for lbl, fl in zip(pred_labels, flagged)
            ],
        }
    )
    for idx, cls in enumerate(TARGET_CLASSES):
        out_df[f"Peluang {cls} (%)"] = np.round(proba[:, idx] * 100, 1)

    out_df = out_df.sort_values("Skor Risiko (%)", ascending=False).reset_index(drop=True)

    render_kpi_strip(
        [
            (f"{len(out_df):,}", "Total Mahasiswa Diperiksa"),
            (f"{int(flagged.sum()):,}", "Perlu Prioritas Perhatian"),
            (f"{float(np.mean(flagged) * 100):.1f}%", "Persentase Prioritas"),
            (sens_short, "Kepekaan Dipilih"),
        ]
    )

    st.subheader("Daftar Prioritas Hasil Skrining (Urut dari Risiko Tertinggi)")
    render_html(
        """
        <div class="ms-legend-bar">
            <span class="ms-legend-pill" style="background:#FEE2E2;color:#991B1B;">Merah · Berat / Kritis</span>
            <span class="ms-legend-pill" style="background:#FFEDD5;color:#9A3412;">Oranye · Sedang</span>
            <span class="ms-legend-pill" style="background:#FEF9C3;color:#854D0E;">Kuning · Ringan</span>
            <span class="ms-legend-pill" style="background:#ECFDF5;color:#065F46;">Hijau · Minimal</span>
        </div>
        """
    )

    filter_status = st.selectbox(
        "Tampilkan baris berdasarkan status:",
        options=["Semua Mahasiswa", "Hanya Perlu Prioritas Perhatian", "Hanya Pemantauan Rutin"],
        index=0,
    )
    view_df = out_df
    if filter_status == "Hanya Perlu Prioritas Perhatian":
        view_df = out_df[out_df["Status Tindak Lanjut"] == "Perlu Prioritas Perhatian"]
    elif filter_status == "Hanya Pemantauan Rutin":
        view_df = out_df[out_df["Status Tindak Lanjut"] == "Pemantauan Rutin"]

    st.dataframe(_style_massal_rows(view_df), hide_index=True, width="stretch")

    st.download_button(
        label="Unduh Seluruh Hasil & Saran untuk Excel (CSV)  ↓",
        data=out_df.to_csv(index=False).encode("utf-8"),
        file_name="hasil_prioritas_skrining.csv",
        mime="text/csv",
        type="primary",
    )


def render_page_panduan_kamus() -> None:
    render_html(
        """
        <div class="ms-intro">
            <div class="ms-intro-title">Panduan &amp; Kamus Istilah</div>
            <p class="ms-intro-desc">
                Penjelasan sederhana tentang seluruh fitur, arti <strong>Batas Kepekaan</strong>, arti 4 kategori hasil,
                perbedaan template 7 vs 15 kolom di Excel, serta privasi. Ketik kata apa saja di kotak pencarian di bawah.
            </p>
        </div>
        """
    )

    c_search, c_cat = st.columns([1.8, 1.0], gap="medium")
    with c_search:
        query = st.text_input(
            "Cari penjelasan atau istilah",
            placeholder="Ketik kata kunci... (contoh: batas kepekaan, IPK, Excel, SHAP, privasi, UKT)",
            key="guide_search_input",
        ).strip().lower()
    with c_cat:
        categories = ["Semua Topik", "Istilah & Hasil", "Cara Pakai & Excel", "Penjelasan Pertanyaan", "Etika & Privasi"]
        chosen_cat = st.selectbox("Filter topik", options=categories, index=0, key="guide_cat_filter")

    matches = []
    for entry in GUIDE_ENTRIES:
        if chosen_cat != "Semua Topik" and entry["kategori"] != chosen_cat:
            continue
        if query:
            haystack = f"{entry['kategori']} {entry['judul']} {entry['kata_kunci']} {entry['isi']}".lower()
            if not all(tok in haystack for tok in query.split()):
                continue
        matches.append(entry)

    st.caption(f"Menampilkan {len(matches)} dari {len(GUIDE_ENTRIES)} topik panduan.")

    if not matches:
        st.info(
            "Topik yang Anda cari tidak ditemukan. Coba gunakan kata kunci yang lebih singkat seperti "
            "`kepekaan`, `ipk`, `excel`, `prioritas`, `tidur`, atau `privasi`."
        )
        return

    for entry in matches:
        render_html(
            f"""
            <div class="ms-guide-card">
                <span class="ms-guide-cat">{html.escape(entry['kategori'])}</span>
                <div class="ms-guide-title">{html.escape(entry['judul'])}</div>
                <p class="ms-guide-body">{html.escape(entry['isi'])}</p>
            </div>
            """
        )


def main() -> None:
    st.set_page_config(
        page_title="Skrining Distres Mahasiswa",
        page_icon="🌿",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    inject_custom_css()

    model = load_model_artifact()
    metadata = load_metadata()
    shap_bg = load_shap_background()

    render_shell_header()

    if "active_page" not in st.session_state or st.session_state["active_page"] not in NAV_PAGES:
        st.session_state["active_page"] = "Skrining Individu"

    nav_choice = st.segmented_control(
        "Menu Utama",
        options=NAV_PAGES,
        default=st.session_state["active_page"],
        label_visibility="collapsed",
        width="stretch",
        key="top_nav_control",
    )
    page = nav_choice if nav_choice in NAV_PAGES else st.session_state["active_page"]
    st.session_state["active_page"] = page

    render_top_disclaimer()

    if page == "Skrining Individu":
        if model is None or metadata is None:
            render_missing_model_notice()
        else:
            render_page_skrining_individu(model, metadata, shap_bg)
    elif page == "Skrining Massal":
        if model is None or metadata is None:
            render_missing_model_notice()
        else:
            render_page_skrining_massal(model, metadata)
    elif page == "Panduan & Kamus":
        render_page_panduan_kamus()


if __name__ == "__main__":
    main()
