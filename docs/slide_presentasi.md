# Kerangka Slide Presentasi & Panduan Latihan Demo

Disusun mengikuti 6 alur utama pada `Project.md` Bagian 10 (estimasi durasi presentasi 10–12 menit + demo aplikasi 3 menit).

---

## Slide 1 — Judul & Disclaimer Utama
- **Judul:** Sistem Skrining Tingkat Distres Mahasiswa Indonesia Berbasis Machine Learning
- **Subjudul:** Perbandingan Model Klasifikasi Multi-Kelas Ordinal dan Penjelasan Faktor Risiko (SHAP)
- **Poin kunci di layar:**
  - Prototipe alat bantu skrining awal — **bukan alat diagnosis**.
  - Label dataset berasal dari anotasi model AI (bukan penilaian klinis).
- **Catatan pembicara:** Sampaikan batasan sejak detik pertama agar audiens/penguji melihat sikap ilmiah dan etis yang transparan.

---

## Slide 2 — Masalah (Alur 1)
- **Konteks:** Mahasiswa mengalami tekanan berlapis (UKT & biaya hidup, beban SKS/IPK, kecemasan karier, pola tidur & screen time tinggi).
- **Kesenjangan:** Banyak mahasiswa tidak mengakses konseling karena biaya dan stigma.
- **Kebutuhan:** Mekanisme skrining awal untuk membantu kampus memprioritaskan perhatian lebih dini.
- **Tujuan prototipe:** Mengestimasi 4 tingkat keparahan distres (`Minimal`, `Ringan`, `Sedang`, `Berat / Kritis`) dan menjelaskan faktor yang berasosiasi dengannya.

---

## Slide 3 — Data & Temuan EDA (Alur 2)
- **Dataset:** Kesehatan Mental Mahasiswa Gen-Z Indonesia 2026 (Kaggle, CC0 1.0) — 10.000 baris × 29 kolom, 0 missing value, 0 duplikat.
- **Target 4 kelas ordinal tidak seimbang:** `Minimal` 9,69% (969) | `Ringan` 22,23% (2.223) | `Sedang` 53,71% (5.371) | `Berat / Kritis` 14,37% (1.437).
- **Catatan keaslian data:** Label berupa anotasi AI; teks refleksi unik hanya **1.834 dari 10.000 baris (18,3%)**.
- **Top korelasi Spearman (numerik):** `frekuensi_keluhan_somatik_mingguan` (`+0,660`), `skor_kecemasan_akademik` (`+0,631`), `skor_tekanan_masa_depan_karir` (`+0,331`), `skor_kesepian_dan_isolasi_sosial` (`+0,300`), `skor_tekanan_finansial` (`+0,283`), `durasi_tidur_harian_jam` (`-0,245`).
- **Visual yang dipasang:** Grafik distribusi 4 kelas & heatmap korelasi Spearman dari `notebooks/01_eda.ipynb`.

---

## Slide 4 — Temuan Kritis: *Data Leakage* & Seleksi Fitur (Alur 2)
- **Bukti *data leakage*:** Menyertakan 2 kolom turunan (`indeks_beban_stres_kumulatif` + `skor_resiliensi_psikologis`) pada *Random Forest* melambungkan akurasi ke **98,90%** (`Macro-F1 = 0,9852`, `QWK = 0,9907`) dibanding baseline Dummy `53,70%` (`Macro-F1 = 0,1747`) dan LR fitur bersih `84,15%` (`Macro-F1 = 0,8258`).
- **Solusi bebas kebocoran (`src/preprocessing.py`):**
  1. Membuang seluruh **10 kolom bocor/turunan** secara otomatis dengan validasi eksplisit.
  2. Split terstratifikasi 80/20 **sebelum** preprocessing; imputasi, scaling, dan one-hot encoding dibungkus di dalam `sklearn.pipeline.Pipeline`.
  3. **Keputusan fitur terbuka (18 → 15 fitur bersih):** Membuang `akses_layanan_konseling` (*reverse causality*), `provinsi_domisili_kampus` ($p = 0,125$), & `status_perguruan_tinggi` ($p = 0,927$) justru meningkatkan `Macro-F1` CV (`0,9058 → 0,9076`); mempertahankan `golongan_ukt` demi keadilan deteksi.
- **Visual yang dipasang:** Tabel uji cepat *data leakage* (`01_eda.ipynb`) & tabel ablasi 18 → 15 fitur (`02_modeling.ipynb`).

---

## Slide 5 — Perbandingan 4 Model & Ketidakseimbangan Kelas (Alur 3)
- **Metrik utama (bukan akurasi biasa):** Macro-F1, Recall `Berat / Kritis`, Quadratic Weighted Kappa (QWK), Balanced Accuracy.
- **Hasil Stratified 5-Fold CV (Default vs Balanced):**
  - **Gradient Boosting:** Macro-F1 `0,9058` | Recall BK `0,8235` | QWK `0,9386` | Balanced Acc `0,9026`
  - **Gradient Boosting (Balanced SW):** Macro-F1 `0,8859` | Recall BK `0,9252` | QWK `0,9227` | Balanced Acc `0,9190`
  - **Random Forest (Balanced):** Macro-F1 `0,8804` | Recall BK `0,8357` | QWK `0,9208` *(naik signifikan dari default `0,8510`, Recall BK `0,6583`)*
  - **Decision Tree:** Macro-F1 `0,8253` | Recall BK `0,7939` | QWK `0,8859`
  - **Logistic Regression (Baseline / Balanced):** Macro-F1 `0,8241` / `0,8218` | Recall BK `0,8765` / `0,9522` | QWK `0,8644` / `0,8565`
- **Visual yang dipasang:** Grafik batang perbandingan 4 model dari `notebooks/02_modeling.ipynb`.

---

## Slide 6 — Model Terpilih, Threshold, dan Alasannya (Alur 4)
- **Model terpilih:** **`Gradient Boosting (Tuned)`** (15 fitur bersih; unggul `+0,072` Macro-F1 CV atas Logistic Regression Tuned `0,8275`, dan unggul atas Random Forest Tuned `0,8955`).
- **Evaluasi final hold-out test set (20%, `n = 2.000`):**
  - **Macro-F1 = `0,9116`** | **QWK = `0,9422`** | **Balanced Accuracy = `0,9081`** | **Recall `Berat / Kritis` (argmax) = `0,8362`**.
  - **Confusion Matrix:** **0 kesalahan** berjarak ≥ 2 kelas ordinal (semua kesalahan jatuh di kelas bersebelahan).
- **Penentuan threshold (OOF train set → diuji di test set):**
  - **Opsi A (`P(Berat / Kritis) >= 0,40`) dipilih** dibanding Opsi B (Opsi B menandai >61% mahasiswa sehingga tidak realistis bagi kapasitas konselor).
  - **Hasil test set pada threshold `0,40`:** Recall `Berat / Kritis` naik menjadi **`87,80%`** (`252/287` terdeteksi), Precision **`93,33%`**, False Alarm Rate hanya **`1,05%`** (`18` kasus), dan `13,5%` populasi tertandai.
- **Visual yang dipasang:** Confusion Matrix test set + grafik kurva Recall vs False Alarm (`02_modeling.ipynb`).

---

## Slide 7 — Penjelasan Faktor Risiko (SHAP) & Analisis Bias
- **Top-5 Global SHAP (asosiasi terhadap `Berat / Kritis`, bukan sebab-akibat):**
  1. `frekuensi_keluhan_somatik_mingguan` (`0,0938`)
  2. `durasi_tidur_harian_jam` (`0,0398`)
  3. `golongan_ukt: UKT Golongan 7-8 (> Rp 9jt)` (`0,0311`)
  4. `skor_kesepian_dan_isolasi_sosial` (`0,0304`)
  5. `skor_tekanan_masa_depan_karir` (`0,0229`) *(diikuti `skor_kecemasan_akademik` `0,0222` & `skor_tekanan_finansial` `0,0193`)*
- **Catatan metodologis:** `frekuensi_keluhan_somatik_mingguan` dan `skor_kecemasan_akademik` sudah dekat dengan gejala itu sendiri.
- **Analisis bias subgrup (test set):**
  - `golongan_ukt`: seluruh 5 kelompok mempertahankan `Recall Berat / Kritis` **`81,7%–100%`** dan `Macro-F1` **`0,851–0,953`** (jika UKT dibuang, Recall UKT 7–8 anjlok ke `52,5%`).
  - `status_perguruan_tinggi` & `provinsi` (dibuang dari fitur): kinerja stabil di 4 kategori PT utama (`Recall 80,9%–91,0%`) dan rata-rata 38 provinsi (`Macro-F1 = 0,909`); subgrup kecil `Perguruan Tinggi Keagamaan` (`n = 103`, Recall argmax `63,6%`, namun `Flagged = 16,5%`) dicatat untuk pemantauan lanjutan.

---

## Slide 8 — Demo Aplikasi Streamlit (Alur 5)
**Urutan demo langsung (`streamlit run app/app.py` — ±3 menit):**
1. Tunjukkan **Disclaimer permanen** di bagian atas halaman dan sidebar **Pengaturan Threshold** (Opsi A/B + slider).
2. **Halaman Skrining (Individu):**
   - *Skenario 1 (Risiko rendah):* tidur cukup (7,5 jam), screen time wajar (5 jam), kecemasan akademik 1–2, keluhan somatik 0–1 → tunjukkan status *Pemantauan Rutin* & faktor SHAP lokal.
   - *Skenario 2 (Risiko tinggi):* tidur kurang (4,5 jam), tekanan finansial 5, kecemasan akademik 5, keluhan somatik 6 hari/minggu → tunjukkan status *Perlu Prioritas Perhatian*, probabilitas 4 kelas, SHAP lokal, dan saran menuju konselor profesional.
   - Geser slider threshold di sidebar untuk menunjukkan perubahan status secara langsung.
3. **Halaman Batch:** tunjukkan tombol *Unduh Template CSV Anonim*, unggah contoh CSV kecil, tunjukkan daftar prioritas terurut & tombol unduh CSV hasil.
4. **Halaman Dashboard & Tentang model:** tunjukkan ringkasan perbandingan model, kurva threshold, metrik test set, dan pernyataan eksplisit tentang label anotasi AI.
5. **Halaman Etika dan privasi:** tekankan tidak ada kolom nama/NIM dan tidak ada penyimpanan data.

---

## Slide 9 — Etika, Keterbatasan, dan Saran Pengembangan (Alur 6)
- **Etika & Privasi:** bukan diagnosis; dilarang untuk sanksi/seleksi; tanpa nama/NIM; tanpa penyimpanan input.
- **6 Keterbatasan Utama:** label anotasi AI, keaslian survei belum terverifikasi, belum tervalidasi pada mahasiswa nyata, beberapa fitur mendekati gejala, target gabungan depresi & kecemasan, potensi bias fitur sensitif.
- **Saran Pengembangan:** validasi dengan kuesioner baku berbahasa Indonesia (**PHQ-9** / **DASS-21**), kolaborasi dengan layanan konseling kampus, dan uji lintas dataset yang dokumentasi etiknya jelas.

---

## Slide 10 — Kesimpulan & Tanya Jawab (Antisipasi Pertanyaan Penguji)
1. **Q: Kenapa tidak memakai akurasi saja?**  
   *A:* Kelas `Sedang` mencakup 53,7%; tebakan mayoritas saja sudah ~54% akurasi dengan Recall `Berat / Kritis` = 0%. Karena kelas tidak seimbang dan ordinal, Macro-F1, Recall `Berat / Kritis`, dan QWK jauh lebih tepat.
2. **Q: Kenapa label dataset ini tidak bisa disebut diagnosis klinis?**  
   *A:* Karena label pada dataset Kaggle tersebut dihasilkan oleh anotasi model AI, bukan psikolog atau kuesioner baku seperti PHQ-9/DASS-21. Karena itu proyek ini dibingkai secara jujur sebagai prototipe teknis skrining.
3. **Q: Apa bukti bahwa tidak ada *data leakage* di model final?**  
   *A:* Seluruh 10 kolom turunan/anotator dibuang dengan validasi otomatis di `src/preprocessing.py`, split 80/20 dilakukan sebelum preprocessing, semua transformasi berada di dalam `Pipeline`, threshold dipilih pada probabilitas *out-of-fold* train set, dan test set hanya dievaluasi satu kali di akhir.
4. **Q: Mengapa aplikasi tidak menyimpan riwayat mahasiswa?**  
   *A:* Untuk meminimalkan risiko kebocoran data sensitif kesehatan mental pada tahap prototipe. Penerapan nyata membutuhkan izin etik, *informed consent*, enkripsi, dan tata kelola konselor kampus.
