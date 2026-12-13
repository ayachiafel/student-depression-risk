# Sistem Skrining Tingkat Distres Mahasiswa Berbasis Machine Learning

**Judul proyek:**  
*Prediksi Tingkat Keparahan Distres (Depresi dan Kecemasan) Mahasiswa Indonesia dengan Perbandingan Model Klasifikasi Multi-Kelas Ordinal dan Penjelasan Faktor Risiko (SHAP)*

> **Disclaimer.** Sistem ini adalah **prototipe alat bantu skrining awal**, **bukan alat diagnosis medis maupun psikologis**. Model dilatih menggunakan dataset publik yang label keparahannya dihasilkan melalui anotasi model AI, bukan penilaian psikolog atau kuesioner klinis baku (seperti PHQ-9 atau DASS-21). Hasil prediksi **tidak boleh** dipakai untuk menilai akademik, menyeleksi, menghukum, atau mengambil keputusan administratif tentang individu. Mahasiswa yang membutuhkan dukungan disarankan diarahkan ke konselor kampus atau tenaga kesehatan mental profesional.

---

## Daftar Isi

1. [Gambaran Umum & Fitur Aplikasi](#1-gambaran-umum--fitur-aplikasi)
2. [Cara Menjalankan Cepat (Quickstart)](#2-cara-menjalankan-cepat-quickstart)
3. [Arsitektur & Alur Logika Sistem](#3-arsitektur--alur-logika-sistem)
4. [Struktur Repositori & Penjelasan Setiap Kode](#4-struktur-repositori--penjelasan-setiap-kode)
5. [Dataset, Pencegahan *Data Leakage*, & Seleksi Fitur](#5-dataset-pencegahan-data-leakage--seleksi-fitur)
6. [Logika Input Sederhana → 15 Fitur Model di Aplikasi](#6-logika-input-sederhana--15-fitur-model-di-aplikasi)
7. [Ringkasan Hasil Evaluasi Model & Threshold](#7-ringkasan-hasil-evaluasi-model--threshold)
8. [Melatih Ulang Model, Menjalankan Notebook, & Pengujian](#8-melatih-ulang-model-menjalankan-notebook--pengujian)
9. [Deploy ke Streamlit Community Cloud](#9-deploy-ke-streamlit-community-cloud)
10. [Etika, Privasi, Keterbatasan, Sitasi, & Lisensi](#10-etika-privasi-keterbatasan-sitasi--lisensi)

---

## 1. Gambaran Umum & Fitur Aplikasi

Repositori ini berisi pipeline *machine learning* end-to-end beserta aplikasi web **Streamlit** yang dirancang ramah bagi pengguna non-teknis (seperti **dosen wali** dan **konselor kampus**) untuk melakukan skrining awal tingkat keparahan distres mahasiswa pada 4 kelas ordinal: `Minimal`, `Ringan`, `Sedang`, dan `Berat / Kritis`.

Aplikasi web (`app/app.py`) terdiri dari **3 menu utama**:

| Menu | Fungsi Utama |
|---|---|
| **Skrining Individu** | Form 7 pertanyaan utama berbahasa sehari-hari (pilihan kata tanpa slider desimal) + bagian data tambahan opsional (IPK, SKS, Semester, dll.). Menampilkan perkiraan kategori, status prioritas, **saran tindakan konkret untuk dosen**, bar peluang 4 kelas, dan grafik faktor paling berkaitan (**SHAP lokal**). |
| **Skrining Massal** | Pemeriksaan banyak mahasiswa sekaligus melalui file Excel/CSV. Mendukung **Template Lengkap (15 kolom)** agar tiap mahasiswa bisa diisi IPK/SKS/Semester berbeda, maupun **Template Ringkas (7 kolom utama)** di mana kolom tambahan otomatis diisi nilai rata-rata. Menghasilkan daftar prioritas terurut lengkap dengan kolom `Saran Tindakan` yang bisa diunduh kembali ke Excel. |
| **Panduan & Kamus** | Halaman bantuan terintegrasi dengan **fitur pencarian kata kunci instan** dan filter topik yang menjelaskan seluruh istilah (*Batas Kepekaan*, *Persentase Prioritas*, *SHAP*, 4 kategori distres, panduan Excel, serta privasi). |

Fitur penting lainnya:
- **Pemilih Tingkat Kepekaan langsung di halaman:** dosen dapat memilih **`Sangat Peka (25%)`**, **`Seimbang / Disarankan (40%)`**, atau **`Selektif (60%)`** sesuai kapasitas pendampingan.
- **Privasi ketat:** tidak ada kolom nama/NIM, seluruh proses berjalan sementara di memori (tidak disimpan ke disk/database), dan kolom identitas pribadi (*PII*) yang tidak sengaja ikut terunggah pada CSV otomatis diabaikan.

---

## 2. Cara Menjalankan Cepat (Quickstart)

Artefak model terlatih (`models/model.joblib`, `models/model_metadata.json`, dan `models/shap_background.npy`) **sudah disertakan** di repositori ini, sehingga developer lain dapat langsung menjalankan aplikasi tanpa harus melatih ulang model dari awal.

### Prasyarat
- **Python 3.10+** (dikembangkan dan diuji pada Python 3.12)
- **Git**

### Langkah Menjalankan Aplikasi Secara Lokal

```bash
# 1. Clone repositori
git clone https://github.com/ayachiafel/student-depression-risk.git
cd student-depression-risk

# 2. (Disarankan) Buat dan aktifkan virtual environment
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 3. Instal seluruh dependensi
pip install -r requirements.txt

# 4. Jalankan aplikasi web Streamlit
streamlit run app/app.py
```

> **Tips Windows:** Jika perintah `streamlit` belum dikenali di terminal karena folder `Scripts` Python belum masuk `PATH`, jalankan menggunakan:
> ```powershell
> python -m streamlit run app/app.py
> ```

Aplikasi akan terbuka secara lokal di **`http://localhost:8501`**.

---

## 3. Arsitektur & Alur Logika Sistem

```mermaid
flowchart TD
    A["Dataset CSV Mentah<br/>(10.000 baris x 29 kolom)"] --> B["Validasi Skema<br/>src/data_loader.py"]
    B --> C["Buang 10 Kolom Bocor (DROP_COLUMNS)<br/>+ 3 Fitur Terbuka (Ablasi & Bias)"]
    C --> D["Stratified Train/Test Split 80/20<br/>SEBELUM Preprocessing (src/preprocessing.py)"]
    D --> E["Train Set (8.000 baris)<br/>Stratified 5-Fold CV + Pipeline"]
    D --> H["Hold-out Test Set (2.000 baris)<br/>Dipakai 1x di Akhir"]
    E --> F["Perbandingan 4 Model, Uji Ablasi,<br/>& RandomizedSearchCV (src/train.py)"]
    F --> G["Optimasi Threshold pada Probabilitas OOF<br/>Opsi A: P(Berat/Kritis) >= 0,40"]
    F --> H
    G --> H
    H --> I["Evaluasi Final + SHAP + Audit Bias Subgrup"]
    I --> J["Artefak Terlatih di models/<br/>model.joblib · model_metadata.json · shap_background.npy"]
    J --> K["Aplikasi Web Streamlit (app/app.py)<br/>Skrining Individu · Skrining Massal · Panduan & Kamus"]
```

### Prinsip Rekayasa Anti-Leakage yang Diterapkan di Kode
1. **Validasi kolom terlarang otomatis:** `validate_no_leakage()` di `src/preprocessing.py` langsung melempar `ValueError` jika ada kolom bocor atau kolom target yang tidak sengaja masuk daftar fitur.
2. **Split sebelum transformasi:** `split_train_test()` membagi 80/20 secara terstratifikasi sebelum imputasi, *scaling*, atau *one-hot encoding*.
3. **Transformasi di dalam `Pipeline`:** `ColumnTransformer` (`SimpleImputer` + `StandardScaler` / `OneHotEncoder(handle_unknown="ignore")`) dibungkus bersama estimator di dalam `sklearn.pipeline.Pipeline` sehingga `fit()` transformasi hanya melihat *training fold* saat CV dan model inferensi di Streamlit langsung menerima DataFrame mentah tanpa preprocessing manual terpisah.
4. **Threshold dihitung pada OOF train set:** pemilihan ambang default (`0,40`) dilakukan memakai `cross_val_predict(..., method="predict_proba")` di data latih — bukan di test set.

---

## 4. Struktur Repositori & Penjelasan Setiap Kode

```text
Machine-Learning-Depression/
├── .streamlit/
│   └── config.toml                 # Tema Forest Green & toolbarMode="viewer" (menyembunyikan tombol Deploy)
├── app/
│   └── app.py                      # Aplikasi web Streamlit 3 menu (UI, pemetaan input, prediksi, SHAP, saran)
├── data/
│   └── indonesia_kesehatan_mental_gen_z_akademik_enriched_2026.csv
├── docs/
│   ├── hasil_eksperimen_aktual.md  # Tabel angka aktual hasil ekspor otomatis dari model_metadata.json
│   ├── laporan_proyek.md           # Laporan lengkap Bab 1–6 berisi angka aktual eksperimen
│   ├── slide_presentasi.md         # Kerangka slide & skenario demo 3 menit
│   └── slide_presentasi.pptx       # Dek presentasi visual 10 slide (16:9) + grafik asli + catatan pembicara
├── models/
│   ├── model.joblib                # Pipeline scikit-learn terlatih (Preprocessor + Gradient Boosting Tuned)
│   ├── model_metadata.json         # Metrik CV/Test, kurva threshold, SHAP global, audit bias, referensi fitur
│   └── shap_background.npy         # 50 sampel latar belakang untuk perhitungan SHAP lokal di aplikasi
├── notebooks/
│   ├── 01_eda.ipynb                # EDA lengkap, uji kebocoran data (~98,9%), korelasi Spearman & Cramer's V
│   └── 02_modeling.ipynb           # Perbandingan 4 model, ablasi, tuning, threshold, SHAP, analisis bias
├── src/
│   ├── __init__.py
│   ├── data_loader.py              # Unduh (kagglehub), muat CSV lokal, & validasi skema 29 kolom
│   ├── preprocessing.py            # Daftar fitur bersih, guard anti-leakage, split 80/20, builder Pipeline
│   ├── metrics.py                  # Scorer Macro-F1, Recall Berat/Kritis, QWK, Balanced Acc, & grid threshold
│   ├── train.py                    # CLI pelatihan end-to-end yang menghasilkan seluruh artefak di models/
│   └── generate_report_tables.py   # Ekspor otomatis model_metadata.json ke tabel Markdown
├── Project.md                      # Dokumen spesifikasi proyek, checklist, dan tabel Keputusan Terbuka final
├── TODO.md                         # Pelacakan progres pengerjaan proyek
├── requirements.txt                # Daftar dependensi Python
├── LICENSE                         # Lisensi MIT untuk kode sumber
└── README.md                       # Dokumentasi utama ini
```

### Penjelasan Ringkas Setiap Modul di `src/` dan `app/`

- **`src/data_loader.py`**
  - Mendefinisikan konstanta skema dataset (`TARGET_COLUMN`, `TARGET_CLASSES`, `DROP_COLUMNS`, `FEATURE_GROUPS`, `CANDIDATE_FEATURES`).
  - `load_dataset()` memuat CSV dari `data/` lokal dan memvalidasi seluruh nama kolom serta kelas target lewat `validate_dataset_schema()`. Jika berkas lokal belum ada, otomatis mengunduh dari Kaggle melalui `kagglehub`.
- **`src/preprocessing.py`**
  - Memetakan 4 label target ordinal menjadi integer `0..3` (`Minimal=0`, `Ringan=1`, `Sedang=2`, `Berat / Kritis=3`).
  - `get_feature_columns()` mengembalikan subset fitur bersih sambil menjalankan `validate_no_leakage()`.
  - `build_model_pipeline()` menyusun `ColumnTransformer` (numerik: median imputer + opsional `StandardScaler`; kategorikal: modus imputer + `OneHotEncoder(handle_unknown="ignore")`) dan menggabungkannya dengan classifier.
- **`src/metrics.py`**
  - Implementasi metrik non-akurasi untuk target ordinal tidak seimbang: `recall_berat_kritis_score()`, `qwk_score()` (*Quadratic Weighted Kappa*), `get_cv_scorers()`, `evaluate_predictions()`, dan `confusion_matrix_df()`.
  - `compute_screening_probability()` & `evaluate_threshold_grid()` menghitung kurva *trade-off* Recall vs False Alarm untuk **Opsi A** (`P(Berat / Kritis)`) dan **Opsi B** (`P(Sedang) + P(Berat / Kritis)`).
- **`src/train.py`**
  - Orkestrator pelatihan CLI (`train_and_save()`): menjalankan uji ablasi fitur terbuka, perbandingan 4 model (Default vs Balanced) pada 5-Fold CV, tuning `RandomizedSearchCV`, evaluasi kurva threshold OOF, evaluasi 1× pada hold-out test set, perhitungan SHAP (`compute_severe_shap()`), analisis bias subgrup (`compute_subgroup_bias()`), dan penyimpanan 3 artefak ke `models/`.
  - `compute_severe_shap()` mendukung 3 keluarga estimator secara aman (`TreeExplainer` untuk RF/DT, `LinearExplainer` untuk LR, dan `shap.Explainer(clf.predict_proba, X_bg[:50])` untuk `GradientBoostingClassifier` multi-kelas).
- **`src/generate_report_tables.py`**
  - Membaca `models/model_metadata.json` dan mengekspor seluruh tabel eksperimen ke `docs/hasil_eksperimen_aktual.md` agar tidak ada penyalinan angka manual yang rawan salah ketik.
- **`app/app.py`**
  - Memuat artefak sekali di memori menggunakan `@st.cache_resource` & `@st.cache_data`.
  - Mengonversi input pilihan kata ramah dosen menjadi DataFrame 15 kolom, memanggil `model.predict_proba()`, membandingkan probabilitas `Berat / Kritis` terhadap ambang kepekaan pilihan dosen (`0,25` / `0,40` / `0,60`), menghitung kontribusi SHAP lokal secara *real-time* (±0,2 detik), serta membangkitkan saran tindakan berbasis kategori (`CATEGORY_GUIDANCE`) dan kondisi spesifik (`build_specific_tips()`).

---

## 5. Dataset, Pencegahan *Data Leakage*, & Seleksi Fitur

| Item | Keterangan |
|---|---|
| Nama Dataset | Kesehatan Mental Mahasiswa Gen-Z Indonesia 2026 |
| Penulis | Luthfi Muth'athohirin |
| Sumber | https://www.kaggle.com/datasets/luthfimuthathohirin/indonesia-kesehatan-mental-gen-z-akademik-2026 |
| Ukuran | 10.000 baris × 29 kolom, 0 nilai kosong, 0 duplikat penuh |
| Lisensi | CC0 1.0 (Domain Publik) |
| Target | `kategori_keparahan_depresi_kecemasan` — `Minimal` (9,69%), `Ringan` (22,23%), `Sedang` (53,71%), `Berat / Kritis` (14,37%) |

### Penyaringan Kolom (29 Kolom → 15 Fitur Bersih)
1. **10 kolom bocor / tidak relevan dibuang ketat (`DROP_COLUMNS`):**
   - `responden_id`, `timestamp_survei` (identitas/waktu).
   - `teks_refleksi_kondisi_mental`, `panjang_karakter_refleksi`, `jumlah_kata_refleksi` (teks refleksi hasil generasi; hanya 1.834 teks unik dari 10.000 baris).
   - `penalaran_psikologis_cot`, `posterior_confidence` (keluaran langsung model anotator).
   - `indeks_beban_stres_kumulatif`, `skor_resiliensi_psikologis` (turunan yang membocorkan target — uji cepat Random Forest melompat ke akurasi **98,90%** dan **QWK = 0,9907** bila kedua kolom ini disertakan).
   - `rasio_defisit_tidur_terhadap_layar` (turunan redundan dari tidur dan durasi layar).
2. **3 fitur keputusan terbuka dibuang berdasarkan EDA, uji ablasi 5-Fold CV, dan audit bias:**
   - `akses_layanan_konseling`: menunjukkan *reverse causality* pada EDA (mahasiswa yang pernah konseling justru punya proporsi `Berat / Kritis` lebih tinggi 16,8%–18,8%) dan penghapusannya sedikit menaikkan `Macro-F1` CV (`0,9058 → 0,9063`).
   - `provinsi_domisili_kampus` (`p = 0,1254`) dan `status_perguruan_tinggi` (`p = 0,9269`): tidak signifikan secara statistik, menambah 43 kolom *one-hot* berisik, dan penghapusannya meningkatkan `Macro-F1` CV menjadi **`0,9076`** sekaligus mencegah *profiling* wilayah/jenis kampus.
   - **`golongan_ukt` dipertahankan:** penghapusannya menurunkan `Macro-F1` ~7 poin (`0,9076 → 0,8371`) dan menjatuhkan `Recall Berat / Kritis` subgrup UKT 7–8 pada OOF train set dari `78,8%` menjadi `52,5%`.

---

## 6. Logika Input Sederhana → 15 Fitur Model di Aplikasi

Model `models/model.joblib` menerima **15 kolom fitur bersih**. Agar dosen/pengguna non-teknis tidak kewalahan mengisi 15 angka teknis sekaligus, `app/app.py` menerapkan lapisan pemetaan (*UX abstraction*):

1. **7 Pertanyaan Utama (kontributor terbesar menurut Global SHAP):**
   - Ditampilkan dalam bentuk pilihan teks sehari-hari, lalu dipetakan otomatis ke nilai numerik/kategori persis seperti skema data latih:
     - `frekuensi_keluhan_somatik_mingguan`: *Tidak pernah* (`0`), *Sesekali 1–2 hari* (`2`), *Cukup sering 3–4 hari* (`4`), *Hampir setiap hari 5–7 hari* (`6`).
     - `durasi_tidur_harian_jam`: *Tidur cukup & teratur (>7 jam)* (`7.8`), *Cukup tidur (6–7 jam)* (`6.8`), *Agak kurang tidur (5–6 jam)* (`5.5`), *Sering begadang (<5 jam)* (`4.5`).
     - `golongan_ukt`: dipetakan langsung ke 5 kategori resmi dataset.
     - `skor_tekanan_finansial`, `skor_kecemasan_akademik`, `skor_tekanan_masa_depan_karir`, `skor_kesepian_dan_isolasi_sosial`: 5 pilihan teks deskriptif yang dipetakan ke skala `1..5`.
2. **8 Fitur Pelengkap (Opsional):**
   - `semester_studi`, `beban_sks_semester_ini`, `indeks_prestasi_kumulatif_ipk`, `durasi_layar_harian_jam`, `pengeluaran_bulanan_total_idr`, `jenjang_dan_rumpun_studi`, `aktivitas_pekerjaan_sampingan`, `kondisi_tempat_tinggal`.
   - Pada **Skrining Individu**, kedelapan kolom berada di panel lipat opsional yang otomatis terisi nilai median/modus data latih (`feature_reference` di `models/model_metadata.json`).
   - Pada **Skrining Massal**, aplikasi menerima baik **CSV 15 kolom** (nilai tiap mahasiswa berbeda per baris) maupun **CSV 7 kolom utama saja** (8 kolom opsional yang absen otomatis diisi median/modus dengan notifikasi info).

---

## 7. Ringkasan Hasil Evaluasi Model & Threshold

Seluruh tabel lengkap tersedia di [`docs/hasil_eksperimen_aktual.md`](docs/hasil_eksperimen_aktual.md) dan [`docs/laporan_proyek.md`](docs/laporan_proyek.md).

### Perbandingan 4 Model (Stratified 5-Fold CV di Data Latih)

| Model | Macro-F1 | Recall `Berat / Kritis` | QWK | Balanced Acc |
| --- | ---: | ---: | ---: | ---: |
| **Gradient Boosting (Default)** | **0,9058** | 0,8235 | **0,9386** | 0,9026 |
| Gradient Boosting (Balanced SW) | 0,8859 | 0,9252 | 0,9227 | **0,9190** |
| Random Forest (Balanced) | 0,8804 | 0,8357 | 0,9208 | 0,8894 |
| Random Forest (Default) | 0,8510 | 0,6583 | 0,9068 | 0,8197 |
| Decision Tree (Default) | 0,8253 | 0,7939 | 0,8859 | 0,8266 |
| Logistic Regression (Baseline) | 0,8241 | 0,8765 | 0,8644 | 0,8155 |

### Evaluasi Final Model Terpilih (`Gradient Boosting (Tuned)`, 15 Fitur) pada Hold-out Test Set (20%)

| Metrik | Nilai Test Set |
| --- | ---: |
| **Macro-F1** | **0,9116** |
| **Quadratic Weighted Kappa (QWK)** | **0,9422** *(0 kesalahan berjarak ≥ 2 kelas ordinal)* |
| **Balanced Accuracy** | **0,9081** |
| **Recall `Berat / Kritis` (argmax 4 kelas)** | **0,8362** (`240 / 287`) |
| **Recall `Berat / Kritis` (Threshold Opsi A = `0,40`)** | **0,8780** (`252 / 287`), Precision `93,33%`, False Alarm `1,05%`, Flagged `13,5%` |

---

## 8. Melatih Ulang Model, Menjalankan Notebook, & Pengujian

### A. Validasi Dataset
```bash
python src/data_loader.py
```

### B. Melatih Ulang Model (`src/train.py`)
```bash
# Pelatihan standar (15 fitur bersih, konfigurasi final)
python src/train.py

# Mode cepat untuk eksperimen lokal (iterasi RandomizedSearchCV lebih sedikit)
python src/train.py --fast

# Opsi eksperimen fitur & threshold lainnya:
python src/train.py --all-18              # Gunakan semua 18 fitur kandidat
python src/train.py --no-sensitive        # Keluarkan semua fitur sensitif termasuk golongan_ukt
python src/train.py --option B            # Gunakan Opsi B: P(Sedang) + P(Berat/Kritis)
python src/train.py --target-recall 0.90  # Ubah target recall OOF untuk threshold default
```

### C. Ekspor Ulang Tabel Laporan Aktual
```bash
python src/generate_report_tables.py
```
Menghasilkan/memperbarui [`docs/hasil_eksperimen_aktual.md`](docs/hasil_eksperimen_aktual.md) secara otomatis dari `models/model_metadata.json`.

### D. Menjalankan Notebook EDA & Modeling
```bash
# Buka interaktif di Jupyter
python -m jupyter notebook

# Atau eksekusi langsung tanpa antarmuka (headless)
python -m nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
python -m nbconvert --to notebook --execute --inplace notebooks/02_modeling.ipynb
```

### E. Uji Otomatis Aplikasi Streamlit (`AppTest`)
```bash
python -c "from streamlit.testing.v1 import AppTest; at = AppTest.from_file('app/app.py', default_timeout=60).run(); assert not at.exception; print('AppTest OK')"
```

---

## 9. Deploy ke Streamlit Community Cloud

1. Pastikan artefak `models/model.joblib`, `models/model_metadata.json`, dan `models/shap_background.npy` ikut ter-commit di branch `main` (sudah diatur agar tidak di-ignore pada `.gitignore`).
2. Masuk ke **[share.streamlit.io](https://share.streamlit.io)** menggunakan akun GitHub.
3. Klik **Create app → Deploy a public app from GitHub**, lalu isi:
   - **Repository:** `ayachiafel/student-depression-risk`
   - **Branch:** `main`
   - **Main file path:** `app/app.py`
4. Klik **Deploy**. Pengaturan tema dan penyembunyian tombol developer sudah otomatis dibaca dari `.streamlit/config.toml`.

---

## 10. Etika, Privasi, Keterbatasan, Sitasi, & Lisensi

### Etika & Privasi
- Hasil skrining bukan diagnosis medis/psikologis dan **dilarang** dipakai untuk seleksi, penilaian akademik, atau pemberian sanksi.
- Aplikasi dirancang **tanpa identitas pribadi** (tanpa nama/NIM) dan **tanpa penyimpanan data input**.
- Faktor SHAP ditampilkan sebagai faktor yang **berasosiasi** dengan prediksi model, bukan hubungan sebab-akibat.
- Penerapan nyata di lingkungan kampus memerlukan validasi kuesioner baku berbahasa Indonesia (**PHQ-9** / **DASS-21**), *informed consent*, anonimisasi, izin komite etik, serta keterlibatan konselor profesional.

### Keterbatasan Utama
1. **Label anotasi AI:** label target dihasilkan oleh model AI, bukan psikolog atau kuesioner klinis baku.
2. **Keaslian survei belum terverifikasi:** tidak tersedia dokumentasi metode sampling, institusi pengumpul, maupun izin etik; teks refleksi unik hanya 1.834 dari 10.000 baris (18,3%).
3. **Belum tervalidasi pada mahasiswa nyata:** model mempelajari pola pada dataset publik ini dan belum diuji di populasi kampus nyata.
4. **Kedekatan fitur dengan gejala:** `frekuensi_keluhan_somatik_mingguan` dan `skor_kecemasan_akademik` sudah mendekati manifestasi gejala target.
5. **Target gabungan:** label menggabungkan depresi dan kecemasan sehingga tidak dapat ditafsirkan sebagai depresi tunggal.
6. **Potensi bias subgrup:** disparitas laju penandaan antar golongan UKT maupun ukuran sampel kecil pada subgrup tertentu (seperti `Perguruan Tinggi Keagamaan`) wajib terus diawasi.

### Sitasi Dataset

```bibtex
@misc{luthfi_mental_health_genz_indonesia_2026,
  author       = {Luthfi Muth'athohirin},
  title        = {Survei Kesehatan Mental Mahasiswa & Gen-Z Indonesia 2026},
  year         = {2026},
  publisher    = {Kaggle},
  howpublished = {\url{https://www.kaggle.com/datasets/luthfimuthathohirin/indonesia-kesehatan-mental-gen-z-akademik-2026}}
}
```

### Lisensi
- **Kode sumber:** Lisensi [MIT](LICENSE).
- **Dataset:** Lisensi CC0 1.0 (Domain Publik) oleh Luthfi Muth'athohirin.
