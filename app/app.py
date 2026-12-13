"""Aplikasi Web Streamlit — Sistem Skrining Tingkat Distres Mahasiswa.

Dirancang ringkas dan ramah bagi dosen wali / konselor:
- 3 menu jelas: Skrining Individu, Skrining Massal, dan Panduan & Kamus (dengan pencarian).
- Tingkat Kepekaan Skrining dapat dipilih langsung oleh dosen (Sangat Peka / Seimbang / Selektif).
- Skrining Individu: 7 pertanyaan pilihan kata sehari-hari + bagian data tambahan opsional.
- Skrining Massal: mendukung Template Lengkap (15 kolom, tiap mahasiswa punya IPK/SKS/Semester
  masing-masing) maupun Template Ringkas (7 kolom utama saja; kolom opsional terisi rata-rata).
- Disclaimer jelas di atas, tanpa kolom nama/NIM, tanpa penyimpanan data, dan tanpa tombol Deploy.
"""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path

import joblib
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
    "Ringan": "#4DA37A",
    "Sedang": "#D9822B",
    "Berat / Kritis": "#D64545",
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
        "label": "Sangat Peka (Batas 25%) — Tangkap lebih banyak mahasiswa berisiko",
        "short": "Sangat Peka (25%)",
        "threshold": 0.25,
        "option": "A",
        "desc": "Menangkap hingga ±94% kasus berat. Cocok jika dosen/konselor memiliki waktu untuk memeriksa lebih banyak mahasiswa agar sangat sedikit yang terlewat.",
    },
    {
        "label": "Seimbang / Disarankan (Batas 40%) — Pengaturan bawaan terbaik",
        "short": "Seimbang (40%)",
        "threshold": 0.40,
        "option": "A",
        "desc": "Pilihan paling seimbang (menangkap 87,8% kasus berat di data uji dengan alarm palsu sangat rendah 1,05%). Cocok untuk penggunaan sehari-hari.",
    },
    {
        "label": "Selektif (Batas 60%) — Fokus pada kasus paling berat saja",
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
    ("Cukup tinggi (sekitar 8–10 jam/hari — rata-rata mahasiswa)", 8.5),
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
    {"nama", "name", "full_name", "nama_lengkap", "nim", "nrp", "npm", "email", "no_hp", "telepon"}
)

CATEGORY_GUIDANCE: dict[str, dict[str, object]] = {
    "Minimal": {
        "headline": "Kondisi Relatif Stabil — Pemantauan Rutin",
        "tone": "ok",
        "summary": "Mahasiswa tidak menunjukkan tanda tekanan berat saat ini. Fokus utama adalah menjaga kebiasaan sehat dan komunikasi terbuka.",
        "actions": [
            "Berikan apresiasi saat perwalian dan pastikan mahasiswa tahu pintu diskusi selalu terbuka.",
            "Anjurkan untuk mempertahankan pola tidur teratur, olahraga ringan, serta pergaulan yang positif.",
            "Cukup dipantau kembali pada sesi perwalian akademik berikutnya.",
        ],
    },
    "Ringan": {
        "headline": "Tekanan Ringan — Pendampingan Preventif",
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
        "headline": "Tekanan Menengah — Perlu Pendampingan Terarah",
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
        "headline": "Prioritas Perhatian Segera — Arahkan ke Dukungan Profesional",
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
            "'Perlu Prioritas Perhatian' muncul bila skor risiko mahasiswa melewati Batas Kepekaan yang Anda pilih — "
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
            "Di Skrining Massal (Excel/CSV), setiap baris mewakili 1 mahasiswa — jadi Anda BISA mengisi IPK, Semester, "
            "dan SKS yang berbeda-beda untuk tiap mahasiswa dengan memakai 'Template Lengkap (15 Kolom)'. "
            "Namun jika Anda belum mengumpulkan data IPK/SKS dan hanya punya 7 jawaban utama angket, Anda tetap bisa "
            "memakai 'Template Ringkas (7 Kolom)' — kolom tambahan yang tidak ada akan otomatis diisi nilai rata-rata mahasiswa."
        ),
    },
    {
        "kategori": "Cara Pakai & Excel",
        "judul": "Bagaimana cara menyiapkan file Excel untuk Skrining Massal?",
        "kata_kunci": "excel csv upload unggah cara pakai template langkah format",
        "isi": (
            "1) Klik tombol Unduh Template (15 Kolom atau 7 Kolom) di menu Skrining Massal. "
            "2) Buka file tersebut di Microsoft Excel atau Google Sheets. "
            "3) Isi data tiap mahasiswa pada baris baru tanpa mengubah judul kolom dan tanpa memasukkan Nama/NIM. "
            "4) Simpan dengan format CSV (Comma delimited / *.csv), lalu unggah kembali di aplikasi. "
            "Hasil daftar prioritas beserta kolom 'Saran Tindakan' bisa langsung Anda unduh kembali untuk dibuka di Excel."
        ),
    },
    {
        "kategori": "Penjelasan Pertanyaan",
        "judul": "Penjelasan 7 Pertanyaan Utama (Keluhan Fisik, Tidur, UKT, Keuangan, Kuliah, Karier, Kesepian)",
        "kata_kunci": "keluhan fisik somatik tidur begadang ukt keuangan finansial cemas kuliah tugas karier masa depan kesepian",
        "isi": (
            "Ketujuh pertanyaan utama ini adalah faktor yang paling kuat memengaruhi hasil skrining: "
            "(1) Keluhan fisik akibat stres (pusing, maag, tegang, sulit tenang, mudah lelah), "
            "(2) Kebiasaan tidur sehari-hari (cukup teratur vs sering begadang — cukup pilih gambaran umum, tidak perlu hitung jam persis), "
            "(3) Kategori UKT/Beasiswa, (4) Beban biaya hidup/keuangan, (5) Kecemasan soal kuliah/tugas/nilai, "
            "(6) Kekhawatiran soal kelulusan & karier, dan (7) Rasa kesepian atau kurang teman cerita."
        ),
    },
    {
        "kategori": "Penjelasan Pertanyaan",
        "judul": "Penjelasan 8 Data Tambahan Opsional (IPK, SKS, Semester, Layar HP, Pengeluaran, dll.)",
        "kata_kunci": "opsional tambahan ipk sks semester layar hp laptop pengeluaran rumpun jurusan kerja sampingan tempat tinggal kos",
        "isi": (
            "Delapan data tambahan (Semester, Jumlah SKS, IPK, Kebiasaan pakai HP/laptop, Pengeluaran bulanan, "
            "Rumpun studi, Kerja sampingan, dan Tempat tinggal) bersifat pelengkap. Jika diisi sesuai kondisi mahasiswa, "
            "estimasi menjadi lebih detail; jika tidak diketahui, boleh dibiarkan karena otomatis memakai nilai rata-rata mahasiswa."
        ),
    },
    {
        "kategori": "Etika & Privasi",
        "judul": "Apakah data mahasiswa aman dan disimpan oleh aplikasi?",
        "kata_kunci": "privasi aman simpan data nama nim rahasia pii hapus etika",
        "isi": (
            "Aplikasi ini TIDAK meminta nama, NIM, email, atau nomor HP, dan TIDAK menyimpan data apa pun ke server "
            "maupun database. Seluruh isian hanya diproses sementara di memori lalu hilang saat halaman ditutup. "
            "Pada Skrining Massal, bila file CSV tidak sengaja mengandung kolom seperti 'nama' atau 'nim', kolom "
            "tersebut otomatis diabaikan dan tidak muncul pada hasil unduhan."
        ),
    },
    {
        "kategori": "Etika & Privasi",
        "judul": "Batas Penggunaan, Asal Data Latih, & Disclaimer Non-Klinis",
        "kata_kunci": "disclaimer diagnosis klinis psikolog konselor hukum sanksi seleksi dataset ai keterbatasan",
        "isi": (
            "Aplikasi ini adalah prototipe alat bantu skrining awal — BUKAN alat diagnosis medis maupun psikologis. "
            "Model dilatih dari dataset publik survei mahasiswa Indonesia 2026 (CC0 1.0) yang labelnya merupakan "
            "anotasi model AI, bukan penilaian psikolog atau kuesioner baku (PHQ-9/DASS-21). Hasil tidak boleh "
            "dipakai untuk penilaian nilai kuliah, seleksi, atau sanksi akademik. Tindak lanjut nyata harus melibatkan "
            "konselor kampus atau tenaga kesehatan mental profesional."
        ),
    },
]


def build_specific_tips(inputs: dict[str, object]) -> list[str]:
    tips: list[str] = []
    if int(inputs.get("frekuensi_keluhan_somatik_mingguan", 0)) >= 4:
        tips.append(
            "<strong>Keluhan fisik sering muncul:</strong> Pusing, maag, tegang, atau cepat lelah yang berulang sering berkaitan dengan kelelahan mental — anjurkan pemeriksaan ke klinik kampus/Puskesmas sekaligus memperbanyak istirahat."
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
            <strong>bukan alat diagnosis medis maupun psikologis</strong>. Model dilatih dari dataset publik dengan
            label anotasi model AI, bukan penilaian psikolog atau kuesioner klinis baku. Hasil <strong>tidak boleh</strong>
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
            <div class="ms-intro-title">Skrining Individu (1 Mahasiswa)</div>
            <p class="ms-intro-desc">
                Pilih jawaban yang paling menggambarkan kondisi mahasiswa akhir-akhir ini, lalu klik tombol
                <strong>Periksa Hasil Skrining</strong> di bagian bawah. Anda tidak perlu memasukkan nama atau NIM.
            </p>
        </div>
        """
    )

    option, threshold, sens_short = render_sensitivity_selector()

    input_values: dict[str, object] = dict(defaults)

    with st.form("form_skrining_individu"):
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

        with st.expander(
            "Data Tambahan Mahasiswa — Tidak Wajib Diisi (sudah otomatis diisi nilai rata-rata)",
            expanded=False,
        ):
            st.caption(
                "Bagian ini boleh langsung dilewati. Buka hanya jika Anda ingin melengkapi "
                "informasi semester, jumlah SKS, IPK, kebiasaan layar, atau tempat tinggal."
            )
            oc1, oc2 = st.columns(2, gap="medium")

            with oc1:
                if "semester_studi" in selected_features:
                    input_values["semester_studi"] = st.number_input(
                        "Semester saat ini",
                        min_value=1,
                        max_value=14,
                        value=int(defaults.get("semester_studi", 6)),
                        step=1,
                    )
                if "beban_sks_semester_ini" in selected_features:
                    input_values["beban_sks_semester_ini"] = st.number_input(
                        "Jumlah SKS yang diambil semester ini",
                        min_value=1,
                        max_value=24,
                        value=int(defaults.get("beban_sks_semester_ini", 19)),
                        step=1,
                    )
                if "indeks_prestasi_kumulatif_ipk" in selected_features:
                    input_values["indeks_prestasi_kumulatif_ipk"] = st.number_input(
                        "IPK terakhir (skala 0,00 – 4,00)",
                        min_value=0.0,
                        max_value=4.0,
                        value=float(defaults.get("indeks_prestasi_kumulatif_ipk", 3.25)),
                        step=0.05,
                        format="%.2f",
                    )
                if "durasi_layar_harian_jam" in selected_features:
                    scr_lbl = st.selectbox(
                        "Kebiasaan menggunakan HP / laptop setiap hari",
                        options=[lbl for lbl, _ in SCREEN_CHOICES],
                        index=2,
                    )
                    input_values["durasi_layar_harian_jam"] = dict(SCREEN_CHOICES)[scr_lbl]

            with oc2:
                if "pengeluaran_bulanan_total_idr" in selected_features:
                    exp_lbl = st.selectbox(
                        "Perkiraan pengeluaran bulanan mahasiswa",
                        options=[lbl for lbl, _ in EXPENSE_CHOICES],
                        index=2,
                    )
                    input_values["pengeluaran_bulanan_total_idr"] = dict(EXPENSE_CHOICES)[exp_lbl]
                if "jenjang_dan_rumpun_studi" in selected_features:
                    opts = feature_ref.get("jenjang_dan_rumpun_studi", {}).get("options", [])
                    dval = str(defaults.get("jenjang_dan_rumpun_studi", opts[0] if opts else ""))
                    input_values["jenjang_dan_rumpun_studi"] = st.selectbox(
                        "Rumpun / bidang studi",
                        options=opts,
                        index=opts.index(dval) if dval in opts else 0,
                    )
                if "aktivitas_pekerjaan_sampingan" in selected_features:
                    opts = feature_ref.get("aktivitas_pekerjaan_sampingan", {}).get("options", [])
                    dval = str(defaults.get("aktivitas_pekerjaan_sampingan", opts[0] if opts else ""))
                    input_values["aktivitas_pekerjaan_sampingan"] = st.selectbox(
                        "Aktivitas kerja sampingan",
                        options=opts,
                        index=opts.index(dval) if dval in opts else 0,
                    )
                if "kondisi_tempat_tinggal" in selected_features:
                    opts = feature_ref.get("kondisi_tempat_tinggal", {}).get("options", [])
                    dval = str(defaults.get("kondisi_tempat_tinggal", opts[0] if opts else ""))
                    input_values["kondisi_tempat_tinggal"] = st.selectbox(
                        "Tempat tinggal saat kuliah",
                        options=opts,
                        index=opts.index(dval) if dval in opts else 0,
                    )

        st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
        submitted = st.form_submit_button(
            "Periksa Hasil Skrining",
            type="primary",
            width="stretch",
        )

    if not submitted:
        return

    X_one = pd.DataFrame([input_values])[selected_features]
    proba = model.predict_proba(X_one)
    pred_idx = int(np.argmax(proba[0]))
    pred_label = INT_TO_TARGET[pred_idx]
    risk_score = float(compute_screening_probability(proba, option=option)[0])
    needs_attention = risk_score >= threshold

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
            <div class="ms-dark-title">Hasil Skrining Awal</div>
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
            <div class="ms-advice-head">Apa yang Sebaiknya Dilakukan? — {html.escape(str(guide['headline']))}</div>
            <div class="ms-advice-sub">{html.escape(str(guide['summary']))}</div>
            <ol class="ms-advice-list">{actions_html}</ol>
            {tips_block}
        </div>
        """
    )

    col_prob, col_reason = st.columns([1.0, 1.2], gap="large")

    with col_prob:
        st.subheader("Rincian Peluang 4 Tingkat Distres")
        items_html = []
        for cls, p in zip(TARGET_CLASSES, proba[0]):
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
        try:
            preprocessor = model.named_steps["preprocessor"]
            clf = model.named_steps["classifier"]
            X_trans = np.asarray(preprocessor.transform(X_one), dtype=float)
            feat_names = list(preprocessor.get_feature_names_out())
            bg = shap_bg if shap_bg is not None else X_trans

            shap_vals = compute_severe_shap(clf, bg, X_trans)[0]
            readable_names = [format_transformed_feature_name(f, selected_features) for f in feat_names]
            shap_series = pd.Series(shap_vals, index=readable_names)
            top_idx = shap_series.abs().sort_values(ascending=False).head(6).index
            top_shap = shap_series.loc[top_idx].sort_values()

            fig_shap, ax_shap = plt.subplots(figsize=(6.6, 3.4))
            fig_shap.patch.set_facecolor("#FFFFFF")
            bar_colors = [CORAL_RISK if v > 0 else TEAL_OK for v in top_shap.values]
            ax_shap.barh(top_shap.index, top_shap.values, color=bar_colors, height=0.58)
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
        except Exception as exc:
            st.info(f"Penjelasan faktor otomatis belum dapat ditampilkan ({exc}).")


def render_page_skrining_massal(model, metadata: dict) -> None:
    render_html(
        """
        <div class="ms-intro">
            <div class="ms-intro-title">Skrining Massal (Banyak Mahasiswa Sekaligus)</div>
            <p class="ms-intro-desc">
                Setiap baris di file Excel/CSV mewakili <strong>1 mahasiswa</strong>, sehingga data seperti
                <strong>IPK, Semester, dan SKS bisa berbeda-beda untuk tiap anak</strong> (Template Lengkap 15 Kolom).
                Jika Anda hanya memiliki <strong>7 jawaban utama</strong> tanpa data IPK/SKS, Anda juga bisa memakai
                <strong>Template Ringkas 7 Kolom</strong> — kolom sisanya otomatis diisi nilai rata-rata.
            </p>
        </div>
        <div class="ms-step-grid">
            <div class="ms-step-card">
                <div class="ms-step-num">Langkah 1</div>
                <div class="ms-step-title">Pilih &amp; Unduh Template CSV</div>
                <div class="ms-step-desc">Pilih Template Lengkap (15 kolom, ada IPK/SKS tiap anak) atau Template Ringkas (7 kolom utama saja).</div>
            </div>
            <div class="ms-step-card">
                <div class="ms-step-num">Langkah 2</div>
                <div class="ms-step-title">Isi di Excel Tanpa Nama / NIM</div>
                <div class="ms-step-desc">Isi data setiap mahasiswa pada baris terpisah di Excel, lalu simpan kembali dalam format <strong>.csv</strong>.</div>
            </div>
            <div class="ms-step-card">
                <div class="ms-step-num">Langkah 3</div>
                <div class="ms-step-title">Unggah &amp; Unduh Daftar Prioritas</div>
                <div class="ms-step-desc">Sistem otomatis mengurutkan mahasiswa yang paling perlu diprioritaskan beserta saran tindakannya.</div>
            </div>
        </div>
        """
    )

    option, threshold, sens_short = render_sensitivity_selector()

    selected_features: list[str] = metadata["selected_features"]
    feature_ref: dict = metadata.get("feature_reference", {})
    defaults = _get_default_values(selected_features, feature_ref)

    full_template_df = pd.DataFrame([defaults])[selected_features]
    core_cols = [c for c in CORE_FEATURES if c in selected_features]
    simple_template_df = pd.DataFrame([{c: defaults[c] for c in core_cols}])[core_cols]

    c_dl, c_up = st.columns([1.15, 1.35], gap="large")
    with c_dl:
        st.download_button(
            label="Unduh Template Lengkap — 15 Kolom (dengan IPK, SKS, dll.)  ↓",
            data=full_template_df.to_csv(index=False).encode("utf-8"),
            file_name="template_skrining_lengkap_15_kolom.csv",
            mime="text/csv",
            width="stretch",
        )
        st.download_button(
            label="Unduh Template Ringkas — 7 Kolom Utama Saja  ↓",
            data=simple_template_df.to_csv(index=False).encode("utf-8"),
            file_name="template_skrining_ringkas_7_kolom.csv",
            mime="text/csv",
            width="stretch",
        )
        with st.expander("Lihat panduan isi kolom Excel / CSV"):
            guide_rows = []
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
            "Unggah berkas CSV data mahasiswa (mendukung format 7 kolom maupun 15 kolom, tanpa Nama/NIM)",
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

    lower_cols = {c.lower().strip() for c in batch_df.columns}
    detected_pii = sorted(PII_WARNING_COLUMNS.intersection(lower_cols))
    if detected_pii:
        st.warning(
            "Ditemukan kolom identitas pribadi pada file Anda "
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

    st.dataframe(view_df, hide_index=True, width="stretch")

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
