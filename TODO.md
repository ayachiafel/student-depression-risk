# TODO — Sistem Skrining Tingkat Distres Mahasiswa

Daftar tugas ini disinkronkan dengan `Project.md` Bagian 9. Status membedakan antara **implementasi kode/dokumen** dan **eksekusi/verifikasi lokal & deployment**.

## Persiapan
- [x] Buat repositori GitHub dan struktur folder
- [x] Ganti dataset di `data/` dengan dataset Indonesia (`data/indonesia_kesehatan_mental_gen_z_akademik_enriched_2026.csv`) dan hapus dataset lama
- [x] Perbarui `README.md` (judul, sumber, sitasi, keterbatasan, disclaimer, panduan deploy)
- [x] Siapkan `src/data_loader.py`, `.gitignore`, dan `.streamlit/config.toml`

## Analisis dan Model
- [x] Tulis notebook EDA dataset Indonesia (`notebooks/01_eda.ipynb`: 4 kelas, pola per fitur, uji *data leakage*, keputusan terbuka)
- [x] Bangun modul preprocessing bebas kebocoran & metrik evaluasi (`src/preprocessing.py`, `src/metrics.py`)
- [x] Tulis pipeline modeling lengkap (`notebooks/02_modeling.ipynb` & `src/train.py`: Baseline LR, 4 model default vs balanced, `RandomizedSearchCV`, threshold Opsi A & B, SHAP, analisis bias)
- [x] Jalankan `notebooks/01_eda.ipynb` hingga tuntas dan verifikasi temuan aktual
- [x] Jalankan `python src/train.py` dan `notebooks/02_modeling.ipynb` untuk menghasilkan `models/model.joblib`, `models/model_metadata.json`, dan `models/shap_background.npy`
- [x] Putuskan pilihan final pada tabel Keputusan Terbuka (`Project.md` Bagian 11) berdasarkan angka hasil eksperimen

## Aplikasi (Streamlit)
- [x] Bangun & sempurnakan antarmuka ramah dosen di `app/app.py` (3 menu: `Skrining Individu` 7 pertanyaan pilihan kata + panel opsional, `Skrining Massal` 7 & 15 kolom CSV, `Panduan & Kamus` dengan pencarian instan, pemilih Tingkat Kepekaan, saran tindak lanjut konkret, dan tema Forest & Lime tanpa tombol Deploy)
- [x] Uji jalankan aplikasi lokal (`streamlit run app/app.py` + verifikasi otomatis `AppTest` seluruh menu, SHAP lokal, & 0 warning)
- [x] Commit & push artefak model, dokumentasi developer (`README.md`), laporan/slide, dan kode terbaru ke GitHub (`origin main`)
- [ ] Deploy ke Streamlit Community Cloud (`share.streamlit.io`, main file `app/app.py`)

## Laporan dan Presentasi
- [x] Tulis disclaimer dan bagian keterbatasan secara tegas di `README.md`, `app/app.py`, dan `docs/laporan_proyek.md`
- [x] Susun naskah laporan lengkap (`docs/laporan_proyek.md`) dan skrip pengisi tabel otomatis (`src/generate_report_tables.py`)
- [x] Susun kerangka slide dan panduan skenario demo (`docs/slide_presentasi.md`)
- [x] Jalankan `python src/generate_report_tables.py` setelah training untuk melengkapi angka aktual pada `docs/laporan_proyek.md` dan `docs/slide_presentasi.md`
- [x] Buat berkas slide visual (`docs/slide_presentasi.pptx`, 10 slide + grafik aktual + catatan pembicara)
- [ ] Lakukan latihan presentasi & demo lisan
