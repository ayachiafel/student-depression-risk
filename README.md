# Sistem Skrining Tingkat Distres Mahasiswa

Aplikasi web berbasis **Machine Learning** (Streamlit) untuk membantu dosen wali dan konselor kampus melakukan skrining awal tingkat distres mahasiswa pada 4 kategori: `Minimal`, `Ringan`, `Sedang`, dan `Berat / Kritis`.

> **Disclaimer:** Ini adalah **prototipe alat bantu skrining**, **bukan alat diagnosis medis/psikologis**. Label dataset berasal dari anotasi model AI (bukan penilaian psikolog atau kuesioner klinis baku). Hasil tidak boleh dipakai untuk menilai, menyeleksi, atau menghukum mahasiswa, dan aplikasi tidak menyimpan data input apa pun.

---

## 1. Cara Menjalankan Aplikasi

Model terlatih sudah tersedia di folder `models/`, jadi Anda bisa langsung menjalankan aplikasinya tanpa perlu melatih ulang.

```bash
# 1. Clone repositori
git clone https://github.com/ayachiafel/student-depression-risk.git
cd student-depression-risk

# 2. Instal dependensi (Python 3.10+)
pip install -r requirements.txt

# 3. Jalankan aplikasi web
python -m streamlit run app/app.py
```

Setelah dijalankan, buka **`http://localhost:8501`** di browser.

---

## 2. Isi Aplikasi (`app/app.py`)

Aplikasi dirancang agar mudah dipakai dosen tanpa istilah teknis yang rumit:

1. **Skrining Individu:** Dosen mengisi **7 pertanyaan utama** (pilihan kata sehari-hari) beserta **8 data akademik & gaya hidup wajib** (IPK, SKS, Semester, layar HP, pengeluaran, rumpun studi, kerja sampingan, tempat tinggal). Hasil langsung menampilkan kategori, saran tindakan konkret, peluang 4 kelas, dan grafik faktor paling berpengaruh (**SHAP**).
2. **Skrining Massal (Excel/CSV):** Untuk memeriksa banyak mahasiswa sekaligus. Kedua template (**Lengkap: nama + 15 fitur** dan **Ringkas: nama + 7 fitur utama**) menyertakan kolom `nama` untuk tampilan hasil (tidak dimasukkan ke model & tidak disimpan). Tabel hasil otomatis diurutkan dari risiko tertinggi, diberi **warna kategori** (**Merah** = Berat/Kritis, **Oranye** = Sedang, **Kuning** = Ringan, **Hijau** = Minimal), dan bisa diunduh ke Excel.
3. **Panduan & Kamus:** Halaman bantuan dengan **pencarian kata kunci** untuk menjelaskan istilah seperti *Batas Kepekaan*, *Persentase Prioritas*, cara pakai Excel, dan privasi.

Dosen juga dapat memilih **Tingkat Kepekaan** langsung di halaman: **Sangat Peka (25%)**, **Seimbang / Disarankan (40%)**, atau **Selektif (60%)**.

---

## 3. Alur Logika & Struktur Kode

Secara singkat, alur kerja program dari data mentah hingga tampil di web adalah:

```text
Dataset CSV (29 kolom)
   ↓  src/data_loader.py     → validasi skema & muat data
   ↓  src/preprocessing.py   → buang 10 kolom bocor + 3 fitur non-esensial → 15 fitur bersih
                               split 80% latih / 20% uji SEBELUM scaling & encoding (anti-leakage)
   ↓  src/train.py           → bandingkan 4 model (5-Fold CV), tuning, cari threshold OOF, hitung SHAP
   ↓  models/                → simpan model.joblib, model_metadata.json, shap_background.npy
   ↓  app/app.py             → petakan 7 pilihan kata + 8 opsional ke 15 fitur → prediksi + SHAP + saran
```

### Peta File Penting

| Folder / File | Kegunaan |
|---|---|
| `app/app.py` | Kode utama aplikasi web Streamlit (UI, pemetaan input, prediksi, SHAP lokal, saran). |
| `.streamlit/config.toml` | Tema warna Forest Green & penyembunyian tombol developer (`toolbarMode = "viewer"`). |
| `src/data_loader.py` | Memuat & memvalidasi dataset Indonesia (`10.000 baris × 29 kolom`). |
| `src/preprocessing.py` | Membuang kolom bocor, membuat split terstratifikasi, dan membungkus `Pipeline` sklearn. |
| `src/metrics.py` | Menghitung Macro-F1, Recall `Berat / Kritis`, QWK, Balanced Accuracy, & kurva threshold. |
| `src/train.py` | Skrip pelatihan lengkap dari awal sampai menghasilkan file di `models/`. |
| `src/generate_report_tables.py` | Mengekspor angka dari `models/model_metadata.json` ke tabel Markdown otomatis. |
| `models/` | Artefak model siap pakai (`model.joblib`, `model_metadata.json`, `shap_background.npy`). |
| `notebooks/` | `01_eda.ipynb` (eksplorasi & bukti *data leakage*) dan `02_modeling.ipynb` (modeling & grafik). |
| `docs/` | Laporan lengkap (`laporan_proyek.md`), angka eksperimen aktual, & slide (`slide_presentasi.pptx`). |

---

## 4. Ringkasan Data & Hasil Model

- **Dataset:** *Kesehatan Mental Mahasiswa Gen-Z Indonesia 2026* (Kaggle, CC0 1.0) — 10.000 baris, 0 nilai kosong, 0 duplikat.
- **Pembersihan Fitur (29 → 15 fitur bersih):**
  - **10 kolom bocor/turunan dibuang** (termasuk `indeks_beban_stres_kumulatif` & `skor_resiliensi_psikologis` yang menyebabkan akurasi semu 98,9%).
  - **3 fitur terbuka dibuang** berdasarkan uji ablasi & bias: `akses_layanan_konseling` (*reverse causality*), `provinsi_domisili_kampus`, dan `status_perguruan_tinggi`. `golongan_ukt` dipertahankan karena penghapusannya menjatuhkan Macro-F1 ~7 poin dan Recall subgrup UKT 7–8.
- **Model Terpilih:** **Gradient Boosting (Tuned)** (unggul atas Logistic Regression, Decision Tree, dan Random Forest pada Stratified 5-Fold CV).
- **Hasil Uji Akhir (Hold-out Test Set 20%, `n = 2.000`):**
  - **Macro-F1:** `0,9116` | **QWK (ordinal):** `0,9422` *(0 kesalahan melompati ≥ 2 kelas)* | **Balanced Accuracy:** `0,9081`
  - **Dengan batas kepekaan default `40%` (Opsi A):** mendeteksi **`87,8%`** kasus `Berat / Kritis` (`252/287`) dengan *False Alarm* hanya **`1,05%`**.

---

## 5. Perintah Tambahan untuk Developer

```bash
# Latih ulang model dari awal (menghasilkan ulang folder models/)
python src/train.py

# Mode latih lebih cepat untuk eksperimen
python src/train.py --fast

# Perbarui tabel angka eksperimen di docs/hasil_eksperimen_aktual.md
python src/generate_report_tables.py

# Jalankan notebook dari awal secara otomatis
python -m nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
python -m nbconvert --to notebook --execute --inplace notebooks/02_modeling.ipynb
```

### Deploy ke Streamlit Community Cloud
1. Buka [share.streamlit.io](https://share.streamlit.io) dan login GitHub.
2. Pilih repositori `ayachiafel/student-depression-risk`, branch **`main`**, dan Main file path **`app/app.py`**.
3. Klik **Deploy**.

---

## 6. Keterbatasan, Sitasi, & Lisensi

- **Keterbatasan utama:** Label berasal dari anotasi AI (belum tervalidasi kuesioner klinis seperti PHQ-9/DASS-21 pada mahasiswa nyata), beberapa fitur (keluhan fisik & kecemasan akademik) sudah mendekati gejala, dan target menggabungkan depresi serta kecemasan.
- **Lisensi:** Kode berlisensi [MIT](LICENSE); dataset berlisensi **CC0 1.0** oleh Luthfi Muth'athohirin ([Kaggle](https://www.kaggle.com/datasets/luthfimuthathohirin/indonesia-kesehatan-mental-gen-z-akademik-2026)).
