# Sistem Skrining Tingkat Distres Mahasiswa Berbasis Machine Learning

**Judul lengkap (usulan):**
*Prediksi Tingkat Keparahan Distres (Depresi dan Kecemasan) Mahasiswa Indonesia dengan Perbandingan Model Klasifikasi Multi-Kelas dan Penjelasan Faktor Risiko*

> **Disclaimer.** Sistem ini adalah **prototipe alat bantu skrining**, bukan alat diagnosis. Model dilatih dari dataset publik yang labelnya dihasilkan melalui anotasi model AI, bukan penilaian psikolog atau kuesioner klinis baku. Hasilnya tidak boleh dipakai untuk mengambil keputusan tentang individu. Mahasiswa yang merasa membutuhkan bantuan sebaiknya menghubungi konselor atau tenaga kesehatan mental profesional.

---

## 1. Latar belakang

Mahasiswa menghadapi tekanan dari banyak arah: biaya kuliah dan biaya hidup, beban akademik, ketidakpastian karier, serta pola hidup digital yang memengaruhi tidur. Sebagian besar mahasiswa yang mengalami distres tidak mengakses layanan konseling karena kendala biaya dan stigma. Kampus membutuhkan cara untuk memprioritaskan perhatian dan pendampingan secara lebih dini.

Project ini membangun **prototipe sistem skrining**: model machine learning yang mengestimasi tingkat distres dari faktor akademik, finansial, dan gaya hidup, lalu membungkusnya dalam aplikasi web sederhana yang menampilkan hasil beserta faktor yang berasosiasi dengannya.

## 2. Tujuan

**Tujuan umum**
Membangun prototipe sistem skrining awal yang membantu pihak kampus memprioritaskan perhatian bagi mahasiswa yang mungkin mengalami distres.

**Tujuan khusus**
1. Menganalisis pola data mahasiswa (akademik, finansial, gaya hidup) terhadap tingkat distres.
2. Membandingkan model klasifikasi multi-kelas (Logistic Regression, Decision Tree, Random Forest, Gradient Boosting) dengan metrik yang sesuai.
3. Mengidentifikasi dan menangani kebocoran data (*data leakage*) pada dataset.
4. Menentukan ambang keputusan (*threshold*) yang memprioritaskan deteksi mahasiswa dengan distres berat.
5. Menjelaskan faktor yang berasosiasi dengan prediksi pada tiap mahasiswa (SHAP).
6. Menyajikan hasil dalam aplikasi Streamlit dengan disclaimer, batasan, dan prinsip privasi yang jelas.

## 3. Rumusan masalah

1. Faktor apa yang paling berasosiasi dengan tingkat keparahan distres pada data mahasiswa ini?
2. Model klasifikasi mana yang memberi kinerja terbaik untuk memprediksi empat tingkat keparahan?
3. Bagaimana menentukan ambang keputusan agar mahasiswa dengan distres berat tidak terlewat?
4. Bagaimana menyajikan hasil prediksi secara bertanggung jawab dalam sebuah aplikasi?

---

## 4. Dataset

| Item | Keterangan |
|---|---|
| Nama | Kesehatan Mental Mahasiswa Gen-Z Indonesia 2026 |
| Penulis | Luthfi Muth'athohirin |
| Sumber | https://www.kaggle.com/datasets/luthfimuthathohirin/indonesia-kesehatan-mental-gen-z-akademik-2026 |
| Berkas | `indonesia_kesehatan_mental_gen_z_akademik_enriched_2026.csv` |
| Ukuran | 10.000 baris, 29 kolom, tanpa nilai kosong dan tanpa duplikat |
| Lisensi | CC0 1.0 (domain publik) |
| Target | `kategori_keparahan_depresi_kecemasan` (4 kelas) |

**Distribusi target**

| Kelas | Proporsi |
|---|---|
| Minimal | 9,7% |
| Ringan | 22,2% |
| Sedang | 53,7% |
| Berat / Kritis | 14,4% |

Kelas tidak seimbang dan berurutan (ordinal).

**Sitasi**
```bibtex
@misc{luthfi_mental_health_genz_indonesia_2026,
  author    = {Luthfi Muth'athohirin},
  title     = {Survei Kesehatan Mental Mahasiswa & Gen-Z Indonesia 2026},
  year      = {2026},
  publisher = {Kaggle},
  howpublished = {\url{https://www.kaggle.com/datasets/luthfimuthathohirin/indonesia-kesehatan-mental-gen-z-akademik-2026}}
}
```

### 4.1 Catatan penting tentang keaslian data dan label

Berdasarkan deskripsi dataset di Kaggle:
- Label keparahan dan beberapa kolom psikometrika dihasilkan oleh **model AI** (satu model sebagai pengekstrak indikator, satu model sebagai penengah), bukan oleh psikolog atau kuesioner klinis baku.
- Nilai Cohen's Kappa yang dilaporkan (0,8621) adalah kesepakatan **antar model**, bukan antar ahli.
- Deskripsi tidak menyebut institusi pengumpul data, metode perekrutan responden, atau izin etik.

Pengamatan dari data:
- Hanya sekitar 1.800 teks refleksi unik dari 10.000 baris.
- Label sangat mudah diprediksi dari kolom angka: dengan kolom `indeks_beban_stres_kumulatif` dan `skor_resiliensi_psikologis`, akurasi uji cepat mencapai sekitar 99%; dengan fitur mentah saja sekitar 88,5% (pembanding: tebakan kelas mayoritas sekitar 54%).

**Kesimpulan kerja:** keaslian data survei tidak dapat diverifikasi, dan label adalah anotasi model. Karena itu project ini diposisikan sebagai **prototipe teknis**, dan model dipahami sebagai pendekatan terhadap anotasi tersebut, **bukan** pendeteksi kondisi klinis sesungguhnya.

### 4.2 Kolom yang dipakai dan dibuang

**Dibuang dari model (alasan di kanan)**

| Kolom | Alasan |
|---|---|
| `responden_id`, `timestamp_survei` | tidak relevan untuk prediksi |
| `teks_refleksi_kondisi_mental`, `panjang_karakter_refleksi`, `jumlah_kata_refleksi` | teks hasil generasi, bukan fitur terstruktur |
| `penalaran_psikologis_cot`, `posterior_confidence` | keluaran model anotator, bocoran label |
| `indeks_beban_stres_kumulatif`, `skor_resiliensi_psikologis` | turunan yang hampir menentukan label |
| `rasio_defisit_tidur_terhadap_layar` | turunan dari tidur dan screen time, redundan |

**Dipakai sebagai fitur (kandidat)**

| Kelompok | Kolom |
|---|---|
| Akademik | `jenjang_dan_rumpun_studi`, `status_perguruan_tinggi`, `semester_studi`, `indeks_prestasi_kumulatif_ipk`, `beban_sks_semester_ini` |
| Finansial | `golongan_ukt`, `pengeluaran_bulanan_total_idr`, `aktivitas_pekerjaan_sampingan`, `skor_tekanan_finansial` |
| Gaya hidup | `durasi_layar_harian_jam`, `durasi_tidur_harian_jam`, `kondisi_tempat_tinggal` |
| Psikososial | `skor_kecemasan_akademik`, `skor_tekanan_masa_depan_karir`, `skor_kesepian_dan_isolasi_sosial`, `frekuensi_keluhan_somatik_mingguan` |
| Layanan | `akses_layanan_konseling` (dipertimbangkan, lihat keputusan terbuka) |

Catatan: `skor_kecemasan_akademik` dan `frekuensi_keluhan_somatik_mingguan` sudah mendekati gejala itu sendiri; bahas dampaknya di bagian keterbatasan.

---

## 5. Metodologi

| Tahap | Yang dikerjakan | Hasil untuk laporan |
|---|---|---|
| 1. Rumusan masalah | Tentukan tujuan, tipe tugas (klasifikasi multi-kelas ordinal), dan metrik | Bab pendahuluan |
| 2. EDA | Distribusi target, perbandingan per kelas, korelasi, pemeriksaan kebocoran | Grafik dan temuan awal |
| 3. Preprocessing | Buang kolom bocor, encoding kategori, scaling, split stratified (80/20) | Pipeline rapi |
| 4. Baseline | Logistic Regression (multinomial) | Angka patokan |
| 5. Model pembanding | Decision Tree, Random Forest, Gradient Boosting | Tabel perbandingan |
| 6. Ketidakseimbangan kelas | `class_weight="balanced"`, bandingkan sebelum dan sesudah | Analisis |
| 7. Tuning | `RandomizedSearchCV` dengan cross-validation terstratifikasi | Parameter terbaik |
| 8. Threshold | Tentukan ambang untuk kelas risiko tinggi, fokus recall | Grafik recall vs false alarm |
| 9. Interpretasi | Feature importance, SHAP, analisis bias | Faktor berasosiasi |
| 10. Mini-deployment | Simpan model, bungkus dengan Streamlit, deploy | Aplikasi demo |

**Prinsip yang dijaga**
- Split data **sebelum** preprocessing; seluruh transformasi berada di dalam `Pipeline` agar tidak ada kebocoran.
- Test set hanya dipakai sekali di akhir.
- Semua model dievaluasi dengan skema cross-validation yang sama.

### 5.1 Metrik evaluasi

| Metrik | Alasan |
|---|---|
| **Macro-F1** | adil terhadap kelas yang tidak seimbang |
| **Recall per kelas** (terutama Berat/Kritis) | melewatkan kasus berat lebih berbahaya daripada false alarm |
| **Quadratic Weighted Kappa (QWK)** | memperhitungkan urutan tingkat keparahan |
| **Balanced accuracy** | pelengkap |
| **Confusion matrix** | melihat jenis kesalahan |

Akurasi biasa tidak dijadikan metrik utama.

### 5.2 Threshold untuk skrining

Pada klasifikasi 4 kelas, ambang keputusan dapat diterapkan pada probabilitas kelas risiko tertentu. Opsi yang akan dievaluasi:
- **Opsi A:** tandai "perlu perhatian" bila P(Berat/Kritis) di atas ambang.
- **Opsi B:** tandai bila P(Sedang) + P(Berat/Kritis) di atas ambang.

Pilihan akhir ditentukan setelah EDA dan evaluasi, dengan alasan yang dicatat di laporan. Aplikasi menyediakan slider threshold agar konselor dapat mengatur keseimbangan antara jumlah kasus terdeteksi dan jumlah false alarm.

### 5.3 Model

| Model | Peran |
|---|---|
| Logistic Regression | Baseline sederhana dan mudah dijelaskan |
| Decision Tree | Mudah divisualisasikan, rawan overfitting |
| Random Forest | Kandidat model utama, stabil |
| Gradient Boosting | Pembanding, sering paling akurat |

Model final ditentukan oleh hasil perbandingan. Jika selisih kinerja kecil, model yang lebih sederhana dan mudah dijelaskan boleh dipilih, dengan alasan tertulis.

---

## 6. Rancangan aplikasi (Streamlit)

**Halaman**

| Halaman | Isi |
|---|---|
| Skrining | Form input satu mahasiswa, probabilitas tiap tingkat, kategori hasil, faktor SHAP, saran tindak lanjut |
| Batch | Upload CSV berisi banyak mahasiswa, keluaran daftar prioritas yang dapat diunduh |
| Dashboard | Ringkasan data, distribusi, perbandingan model |
| Tentang model | Metrik, threshold, keterbatasan, sumber dan lisensi data |
| Etika dan privasi | Disclaimer, apa yang tidak disimpan, batas penggunaan |

**Prinsip desain**
- Disclaimer ditampilkan di bagian atas dan selalu terlihat.
- Faktor ditulis sebagai yang **berasosiasi** dengan hasil, bukan penyebab.
- Tidak ada kolom nama atau NIM, dan data input tidak disimpan.
- Saran tindak lanjut mengarahkan ke layanan konseling profesional, bukan kesimpulan klinis.
- Halaman "Tentang model" menyatakan bahwa data latih berasal dari dataset publik dengan label anotasi model AI.

---

## 7. Etika, privasi, dan keterbatasan

**Etika dan privasi**
- Hasil prediksi bukan diagnosis dan tidak boleh dipakai untuk menghukum, menyeleksi, atau mengucilkan mahasiswa.
- Tidak menyimpan data pribadi; aplikasi diproses tanpa penyimpanan input.
- Penggunaan nyata di kampus memerlukan persetujuan responden, anonimisasi, izin institusi, dan keterlibatan konselor profesional.
- Tinjau potensi bias pada fitur seperti golongan UKT, provinsi, dan jenis perguruan tinggi; bahas apakah layak dipakai.

**Keterbatasan**
1. Label dihasilkan oleh anotasi model AI, bukan oleh ahli klinis atau kuesioner baku.
2. Keaslian data survei tidak dapat diverifikasi; kemungkinan data sintetis atau sangat diolah model.
3. Model belajar pola dalam dataset ini dan belum divalidasi pada mahasiswa nyata, termasuk mahasiswa Universitas Bina Insani.
4. Beberapa fitur (kecemasan akademik, keluhan somatik) sudah mendekati gejala itu sendiri.
5. Label gabungan depresi dan kecemasan, sehingga tidak dapat dibaca sebagai depresi saja.
6. Dataset tidak dilengkapi dokumentasi etik dan metode pengumpulan.

**Saran pengembangan**
- Validasi dengan data kuesioner baku berbahasa Indonesia (misalnya PHQ-9 atau DASS-21; cek versi dan izin pemakaian), dengan persetujuan responden dan anonimisasi.
- Kerja sama dengan layanan konseling kampus untuk menilai kegunaan nyata.
- Perbandingan pola dengan dataset lain yang dokumentasinya lebih jelas.

---

## 8. Struktur repositori

```
student-depression-risk/
├── data/
│   └── indonesia_kesehatan_mental_gen_z_akademik_enriched_2026.csv
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_modeling.ipynb
├── src/
├── models/
│   └── model.joblib
├── app/
│   └── app.py
├── requirements.txt
├── TODO.md
├── LICENSE
└── README.md
```

Lisensi kode: MIT. Dataset berlisensi CC0 sehingga boleh disertakan di repositori; tetap cantumkan sitasi di README.

---

## 9. Checklist pengerjaan

**Persiapan**
- [x] Buat repositori GitHub dan struktur folder
- [x] Ganti dataset di `data/` dengan dataset Indonesia
- [x] Perbarui README (judul, sumber, disclaimer)

**Analisis dan model**
- [x] EDA: distribusi 4 kelas, pola per fitur, pemeriksaan kebocoran (`notebooks/01_eda.ipynb` selesai dieksekusi & terverifikasi)
- [x] Buang kolom bocor, bangun `Pipeline` (`src/preprocessing.py` & `src/metrics.py` teruji)
- [x] Baseline Logistic Regression (`Macro-F1 = 0,8241`, `QWK = 0,8644` pada 5-Fold CV)
- [x] Bandingkan 4 model (macro-F1, recall per kelas, QWK) — Default vs Balanced selesai dieksekusi
- [x] Tuning dengan `RandomizedSearchCV` (`Gradient Boosting (Tuned)` terpilih; test set `Macro-F1 = 0,9116`, `QWK = 0,9422`)
- [x] Tentukan threshold dan catat alasannya (**Opsi A, ambang `0,40`** → test set Recall `Berat / Kritis = 87,80%`, False Alarm `1,05%`)
- [x] SHAP dan analisis bias (global/lokal SHAP + audit subgrup `golongan_ukt`, `status_perguruan_tinggi`, & 38 provinsi selesai)

**Aplikasi**
- [x] Halaman Skrining dan Batch (`app/app.py` siap & terhubung ke artefak `models/`)
- [x] Dashboard dan Tentang model (`app/app.py`)
- [x] Halaman Etika dan privasi (`app/app.py`)
- [ ] Deploy ke Streamlit Community Cloud *(memerlukan login akun GitHub & Streamlit Community Cloud Anda)*

**Laporan dan presentasi**
- [x] **Tulis disclaimer dan bagian keterbatasan dengan tegas** (laporan, README, aplikasi)
- [x] Susun laporan: pendahuluan, data, metode, hasil, pembahasan, kesimpulan (`docs/laporan_proyek.md` lengkap dengan angka aktual Bab 4–6 & `docs/hasil_eksperimen_aktual.md`)
- [x] Siapkan slide (`docs/slide_presentasi.md` lengkap dengan angka aktual + ekspor dek visual PPTX)
- [ ] Latihan demo presentasi lisan

---

## 10. Alur presentasi

1. Masalah: distres mahasiswa dan keterbatasan akses konseling.
2. Data dan temuan EDA, termasuk temuan kebocoran kolom.
3. Model yang dibandingkan dan hasilnya.
4. Model terpilih, threshold, dan alasannya.
5. Demo aplikasi Streamlit.
6. Etika, keterbatasan, dan saran pengembangan.

## 11. Keputusan terbuka (Status Final Berbasis Eksperimen)

| Keputusan | Opsi | Keputusan Final | Alasan Berbasis Data |
|---|---|---|---|
| Model final | Random Forest, Gradient Boosting, atau Logistic Regression | **`Gradient Boosting (Tuned)`** | Unggul jelas atas Logistic Regression Tuned (`+0,072` Macro-F1 CV) dan teratas pada `Macro-F1` (`0,8996` CV; `0,9116` & `QWK = 0,9422` pada test set, 0 error jarak ≥ 2 kelas). |
| Threshold | Opsi A atau B (bagian 5.2) | **Opsi A, ambang default `0,40`** | Opsi A mencapai Recall `Berat / Kritis` `85,2%` OOF (`87,8%` test set) dengan False Alarm `1,05%` dan hanya `13,5%` populasi tertandai; Opsi B menandai >61% mahasiswa sehingga melampaui kapasitas konselor. |
| `akses_layanan_konseling` sebagai fitur | pakai atau buang | **Dibuang** | Indikasi *reverse causality* pada EDA (yang pernah konseling justru punya proporsi `Berat / Kritis` lebih tinggi 16,8%–18,8%) dan penghapusannya sedikit menaikkan `Macro-F1` CV (`0,9058 → 0,9063`). |
| Fitur sensitif (provinsi, golongan UKT, status PT) | pakai atau buang | **Buang `provinsi_domisili_kampus` & `status_perguruan_tinggi`; pertahankan `golongan_ukt`** | Provinsi ($p=0,125$) & status PT ($p=0,927$) tidak signifikan dan membuangnya menaikkan `Macro-F1` CV (`0,9076`) sekaligus menghindari profiling wilayah/jenis kampus. Sebaliknya, membuang `golongan_ukt` menurunkan `Macro-F1` ~7 poin dan menjatuhkan Recall UKT 7–8 ke `52,5%`. |
| Sebutan "depresi" di judul aplikasi | gunakan "distres" untuk konsistensi dengan label | **Gunakan "distres"** | Konsisten dengan target gabungan depresi–kecemasan dan menghindari kesan alat diagnosis depresi klinis. |
