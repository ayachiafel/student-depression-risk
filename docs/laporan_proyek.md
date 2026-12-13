# Prediksi Tingkat Keparahan Distres (Depresi dan Kecemasan) Mahasiswa Indonesia dengan Perbandingan Model Klasifikasi Multi-Kelas dan Penjelasan Faktor Risiko

> **Disclaimer.** Sistem yang dikembangkan dalam laporan ini adalah **prototipe alat bantu skrining**, bukan alat diagnosis medis maupun psikologis. Model dilatih dari dataset publik yang label keparahannya dihasilkan melalui anotasi model AI, bukan penilaian psikolog atau kuesioner klinis baku. Hasil prediksi tidak boleh dipakai untuk mengambil keputusan tentang individu (menghukum, menyeleksi, menilai akademik, atau mengucilkan mahasiswa). Mahasiswa yang merasa membutuhkan bantuan disarankan menghubungi konselor kampus atau tenaga kesehatan mental profesional.

---

## Bab 1. Pendahuluan

### 1.1 Latar Belakang
Mahasiswa menghadapi tekanan multidimensional selama masa studi, mulai dari biaya pendidikan (UKT) dan biaya hidup, beban SKS dan target akademik, ketidakpastian prospek karier pasca-kelulusan, hingga pola hidup digital yang memengaruhi kualitas tidur. Meskipun risiko distres psikologis cukup tinggi, sebagian besar mahasiswa tidak mengakses layanan konseling karena kendala biaya, ketidaktahuan layanan, maupun rasa malu dan stigma.

Dari sudut pandang institusi pendidikan tinggi, dibutuhkan pendekatan skrining awal yang membantu pihak kampus memprioritaskan perhatian dan pendampingan secara lebih dini. Proyek ini membangun **prototipe sistem skrining berbasis machine learning** untuk mengestimasi empat tingkat keparahan distres mahasiswa berdasarkan indikator akademik, finansial, gaya hidup, dan psikososial, sekaligus menampilkan faktor yang **berasosiasi** dengan prediksi dalam aplikasi web interaktif yang memperhatikan prinsip etika dan privasi.

### 1.2 Rumusan Masalah
1. Faktor apa yang paling berasosiasi dengan tingkat keparahan distres pada data mahasiswa Indonesia ini?
2. Model klasifikasi multi-kelas mana yang memberikan kinerja terbaik untuk memprediksi empat tingkat keparahan (`Minimal`, `Ringan`, `Sedang`, `Berat / Kritis`)?
3. Bagaimana menentukan ambang keputusan (*threshold*) skrining agar mahasiswa pada kategori `Berat / Kritis` tidak terlewat dengan tetap mempertimbangkan tingkat *false alarm*?
4. Bagaimana menyajikan hasil prediksi, penjelasan faktor, serta batasan sistem secara bertanggung jawab dalam sebuah aplikasi web?

### 1.3 Tujuan
- **Tujuan umum:** Membangun prototipe sistem skrining awal yang membantu pihak kampus memprioritaskan perhatian bagi mahasiswa yang berpotensi mengalami distres.
- **Tujuan khusus:**
  1. Menganalisis pola data mahasiswa (akademik, finansial, gaya hidup, psikososial) terhadap empat tingkat keparahan distres.
  2. Mengidentifikasi dan menangani kebocoran data (*data leakage*) pada dataset.
  3. Membandingkan empat model klasifikasi multi-kelas (Logistic Regression, Decision Tree, Random Forest, Gradient Boosting) dengan metrik evaluasi yang sesuai untuk kelas ordinal tidak seimbang.
  4. Menentukan ambang keputusan (*threshold*) yang memprioritaskan deteksi kategori `Berat / Kritis`.
  5. Menjelaskan faktor yang berasosiasi dengan prediksi secara global maupun individu menggunakan SHAP.
  6. Membungkus model ke dalam aplikasi web Streamlit 5 halaman dengan disclaimer tegas, tanpa penyimpanan data pribadi, dan dokumentasi keterbatasan yang transparan.

---

## Bab 2. Data dan Pemeriksaan Kebocoran (*Data Leakage*)

### 2.1 Deskripsi Dataset
Proyek ini menggunakan satu dataset publik berbahasa Indonesia:

| Item | Keterangan |
|---|---|
| Nama Dataset | Kesehatan Mental Mahasiswa Gen-Z Indonesia 2026 |
| Penulis | Luthfi Muth'athohirin |
| Sumber | https://www.kaggle.com/datasets/luthfimuthathohirin/indonesia-kesehatan-mental-gen-z-akademik-2026 |
| Berkas | `data/indonesia_kesehatan_mental_gen_z_akademik_enriched_2026.csv` |
| Ukuran | 10.000 baris, 29 kolom, 0 nilai kosong, 0 duplikat penuh |
| Lisensi | CC0 1.0 (Domain Publik) |
| Target | `kategori_keparahan_depresi_kecemasan` (4 kelas ordinal) |

**Distribusi Target (4 Kelas Ordinal Tidak Seimbang):**

| Kelas | Kode Ordinal | Proporsi |
|---|---|---|
| `Minimal` | 0 | 9,7% |
| `Ringan` | 1 | 22,2% |
| `Sedang` | 2 | 53,7% |
| `Berat / Kritis` | 3 | 14,4% |

### 2.2 Catatan Kritis Keaslian Data dan Label
Berdasarkan deskripsi resmi sumber dataset dan observasi eksploratori:
- Label keparahan dan beberapa indikator psikometrika dihasilkan oleh **model AI** (satu model sebagai pengekstrak indikator dan satu model sebagai penengah), bukan oleh psikolog atau instrumen klinis baku. Nilai Cohen's Kappa `0,8621` yang tercantum di sumber merepresentasikan kesepakatan antar model, bukan antar klinisi.
- Tidak ditemukan dokumentasi institusi pengumpul data, metode perekrutan responden, maupun izin etik.
- Teks refleksi unik hanya sekitar ~1.800 baris dari 10.000 baris total.

Oleh sebab itu, proyek ini diposisikan secara jujur sebagai **prototipe teknis** yang mempelajari pola anotasi dataset, bukan pendeteksi kondisi klinis sesungguhnya.

### 2.3 Identifikasi Kebocoran Data (*Data Leakage*) dan Seleksi Kolom
Sepuluh kolom dibuang sebelum pemodelan karena tidak relevan, berupa teks hasil generasi, turunan redundan, atau membocorkan label target:

| Kolom Dibuang | Alasan |
|---|---|
| `responden_id`, `timestamp_survei` | Identitas baris dan stempel waktu, tidak relevan untuk prediksi |
| `teks_refleksi_kondisi_mental`, `panjang_karakter_refleksi`, `jumlah_kata_refleksi` | Teks hasil generasi/template, bukan fitur terstruktur survei |
| `penalaran_psikologis_cot`, `posterior_confidence` | Keluaran langsung model anotator (*label leakage*) |
| `indeks_beban_stres_kumulatif`, `skor_resiliensi_psikologis` | Skor turunan yang hampir menentukan label secara langsung (~99% pada uji cepat) |
| `rasio_defisit_tidur_terhadap_layar` | Rasio turunan dari durasi tidur dan durasi layar (redundan) |

Delapan belas kolom mentah dipertahankan sebagai fitur kandidat:
- **Akademik (5):** `jenjang_dan_rumpun_studi`, `status_perguruan_tinggi`, `semester_studi`, `indeks_prestasi_kumulatif_ipk`, `beban_sks_semester_ini`
- **Finansial (4):** `golongan_ukt`, `pengeluaran_bulanan_total_idr`, `aktivitas_pekerjaan_sampingan`, `skor_tekanan_finansial`
- **Gaya hidup (3):** `durasi_layar_harian_jam`, `durasi_tidur_harian_jam`, `kondisi_tempat_tinggal`
- **Psikososial (4):** `skor_kecemasan_akademik`, `skor_tekanan_masa_depan_karir`, `skor_kesepian_dan_isolasi_sosial`, `frekuensi_keluhan_somatik_mingguan`
- **Layanan & Lokasi (2 — dievaluasi pada keputusan terbuka & analisis bias):** `akses_layanan_konseling`, `provinsi_domisili_kampus`

---

## Bab 3. Metodologi

### 3.1 Arsitektur Pipeline Bebas Kebocoran Data
Implementasi pada `src/preprocessing.py` menjaga tiga prinsip ketat:
1. **Split sebelum preprocessing:** dataset dibagi dengan `train_test_split` terstratifikasi **80% latih (8.000 baris) / 20% uji (2.000 baris)** sebelum dilakukan imputasi, scaling, maupun encoding.
2. **Isolasi hold-out test set:** seluruh perbandingan model, penanganan ketidakseimbangan kelas, tuning hyperparameter, uji ablasi fitur, dan penentuan threshold dilakukan hanya pada data latih melalui **Stratified 5-Fold Cross-Validation** yang sama. Test set hanya digunakan **satu kali di akhir**.
3. **Transformasi terenkapsulasi dalam `Pipeline`:** fitur numerik melalui `SimpleImputer(median)` + `StandardScaler` (untuk model linear), sedangkan fitur kategorikal melalui `SimpleImputer(most_frequent)` + `OneHotEncoder(handle_unknown="ignore")`.

### 3.2 Model yang Dibandingkan
1. **Logistic Regression (Baseline):** model linear multinomial yang sederhana dan mudah dijelaskan.
2. **Decision Tree:** model berbasis aturan pohon yang transparan namun rawan *overfitting*.
3. **Random Forest:** ansambel pohon yang stabil dan mendukung interpretasi `TreeExplainer`.
4. **Gradient Boosting:** ansambel *boosting* sebagai pembanding akurasi/F1.

Untuk ketidakseimbangan kelas, keempat model dibandingkan antara pengaturan default dan pembobotan seimbang (`class_weight="balanced"`, serta `compute_sample_weight("balanced")` untuk Gradient Boosting). Kandidat terkuat kemudian dioptimasi dengan `RandomizedSearchCV` (`refit="macro_f1"`).

### 3.3 Metrik Evaluasi dan Threshold Skrining
Karena target bersifat **ordinal dan tidak seimbang**, akurasi biasa tidak dijadikan metrik utama. Evaluasi menggunakan `src/metrics.py`:
- **Macro-F1:** bobot setara bagi keempat kelas.
- **Recall per kelas (prioritas `Berat / Kritis`):** meminimalkan kasus berat yang terlewat (*false negative*).
- **Quadratic Weighted Kappa (QWK):** menghukum kesalahan prediksi yang berjauhan secara ordinal lebih berat dibandingkan kesalahan kelas bersebelahan.
- **Balanced Accuracy** dan **Confusion Matrix**.

Untuk skrining, dua definisi ambang dievaluasi pada probabilitas *out-of-fold* data latih:
- **Opsi A:** tandai "Perlu Prioritas Perhatian" bila `P(Berat / Kritis) >= threshold`.
- **Opsi B:** tandai bila `P(Sedang) + P(Berat / Kritis) >= threshold`.

### 3.4 Interpretasi, Analisis Bias, dan Rancangan Aplikasi
- **SHAP:** dihitung untuk kelas `Berat / Kritis` secara global (Mean `|SHAP|`) dan lokal per responden, disajikan secara eksplisit sebagai faktor yang **berasosiasi**, bukan hubungan sebab-akibat.
- **Analisis bias:** membandingkan Macro-F1, Recall `Berat / Kritis`, dan persentase penandaan antar subgrup `golongan_ukt`, `status_perguruan_tinggi`, dan variasi `provinsi_domisili_kampus`.
- **Aplikasi Streamlit (`app/app.py`):** 5 halaman (**Skrining**, **Batch**, **Dashboard**, **Tentang model**, **Etika dan privasi**) dengan disclaimer permanen di atas, slider threshold interaktif, tanpa kolom nama/NIM, dan tanpa penyimpanan data input.

---

## Bab 4. Hasil Eksperimen

Seluruh angka pada bab ini bersumber langsung dari eksekusi [notebooks/01_eda.ipynb](../notebooks/01_eda.ipynb), [notebooks/02_modeling.ipynb](../notebooks/02_modeling.ipynb), dan ekspor otomatis `models/model_metadata.json` ke [docs/hasil_eksperimen_aktual.md](hasil_eksperimen_aktual.md).

### 4.1 Temuan EDA dan Pembuktian *Data Leakage*

1. **Kualitas dan keaslian data:** Dataset berisi `10.000` baris × `29` kolom dengan `0` nilai kosong, `0` baris duplikat penuh, dan `10.000` ID responden unik. Namun, jumlah `teks_refleksi_kondisi_mental` unik hanya **1.834 dari 10.000 baris (18,3%)**, memperkuat catatan bahwa data sangat mungkin sintetis/diolah model dan label merupakan anotasi AI.
2. **Distribusi target aktual:** `Minimal` = 969 (`9,69%`), `Ringan` = 2.223 (`22,23%`), `Sedang` = 5.371 (`53,71%`), dan `Berat / Kritis` = 1.437 (`14,37%`). Proporsi Opsi A (`Berat / Kritis`) adalah `14,37%`, sedangkan Opsi B (`Sedang + Berat / Kritis`) mencapai `68,08%`.
3. **Pembuktian *data leakage* (split terstratifikasi 80/20):**

| Skenario Uji Cepat | Accuracy | Macro-F1 | Recall `Berat / Kritis` | QWK |
| --- | ---: | ---: | ---: | ---: |
| Baseline mayoritas (`DummyClassifier`) | 0,5370 | 0,1747 | 0,0000 | 0,0000 |
| LR — Fitur mentah kandidat (tanpa kolom bocor) | 0,8415 | 0,8258 | 0,8885 | 0,8656 |
| LR — Hanya 2 kolom bocor (`indeks_beban_stres_kumulatif` + `skor_resiliensi_psikologis`) | 0,7180 | 0,6693 | 0,8955 | 0,7498 |
| LR — Fitur kandidat + 2 kolom bocor | 0,8445 | 0,8279 | 0,8920 | 0,8679 |
| **RF (non-linear) — Fitur kandidat + 2 kolom bocor** | **0,9890** | **0,9852** | **0,9617** | **0,9907** |

Pada model non-linear (*Random Forest*), menyertakan 2 kolom turunan (`indeks_beban_stres_kumulatif` dan `skor_resiliensi_psikologis`) langsung melambungkan akurasi menjadi **98,90%** (`QWK = 0,9907`), membuktikan kebocoran target secara hampir deterministik. Oleh karena itu seluruh 10 kolom di `DROP_COLUMNS` dibuang secara ketat oleh `src/preprocessing.py`.

4. **Ranking korelasi Spearman fitur numerik kandidat terhadap target ordinal (`0..3`):**

| Peringkat | Fitur Numerik | Spearman $r$ | Catatan |
| ---: | --- | ---: | --- |
| 1 | `frekuensi_keluhan_somatik_mingguan` | +0,660 | Sangat kuat (mendekati gejala) |
| 2 | `skor_kecemasan_akademik` | +0,631 | Sangat kuat (mendekati gejala) |
| 3 | `skor_tekanan_masa_depan_karir` | +0,331 | Sedang |
| 4 | `skor_kesepian_dan_isolasi_sosial` | +0,300 | Sedang |
| 5 | `skor_tekanan_finansial` | +0,283 | Sedang |
| 6 | `semester_studi` | +0,255 | Lemah–sedang |
| 7 | `durasi_tidur_harian_jam` | -0,245 | Negatif (tidur lebih singkat → distres lebih tinggi) |
| 8 | `indeks_prestasi_kumulatif_ipk` | -0,080 | Sangat lemah |
| 9 | `durasi_layar_harian_jam` | +0,058 | Sangat lemah |
| 10 | `pengeluaran_bulanan_total_idr` | +0,051 | Sangat lemah |
| 11 | `beban_sks_semester_ini` | -0,027 | Hampir nol (namun berpengaruh non-linear di model pohon) |

5. **Asosiasi fitur kategorikal (`Cramer's V` & uji Chi-Square):** `golongan_ukt` memiliki asosiasi terkuat (`V = 0,1846`, $p < 10^{-6}$, proporsi `Berat / Kritis` naik dari `5,6%` pada UKT 1–2 dan `6,2%` pada penerima beasiswa KIP-Kuliah hingga `21,9%` pada UKT 5–6 dan `31,0%` pada UKT 7–8), diikuti `kondisi_tempat_tinggal` (`V = 0,0709`, $p < 10^{-6}$). Sebaliknya, `provinsi_domisili_kampus` (`V = 0,0654`, $p = 0,1254$) dan `status_perguruan_tinggi` (`V = 0,0139`, $p = 0,9269$) tidak signifikan secara statistik. Sementara itu, `akses_layanan_konseling` (`V = 0,0412`, $p = 10^{-6}$) menunjukkan indikasi *reverse causality*: mahasiswa yang pernah konseling telemedisin (`18,8%`) atau psikolog kampus (`16,8%`) justru memiliki proporsi `Berat / Kritis` lebih tinggi daripada yang belum pernah konseling (`13,1%–14,1%`).

### 4.2 Perbandingan 4 Model (Default vs Balanced — Stratified 5-Fold CV)

Keempat model dievaluasi pada skema **Stratified 5-Fold CV** yang sama di data latih (`n = 8.000`):

| Model | Macro-F1 | Macro-F1 (std) | Recall `Berat / Kritis` | QWK | Balanced Acc |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Gradient Boosting** | **0,9058** | 0,0052 | 0,8235 | **0,9386** | 0,9026 |
| Gradient Boosting (Balanced SW) | 0,8859 | 0,0067 | 0,9252 | 0,9227 | **0,9190** |
| Random Forest (Balanced) | 0,8804 | 0,0062 | 0,8357 | 0,9208 | 0,8894 |
| Random Forest | 0,8510 | 0,0064 | 0,6583 | 0,9068 | 0,8197 |
| Decision Tree | 0,8253 | 0,0053 | 0,7939 | 0,8859 | 0,8266 |
| Logistic Regression (Baseline) | 0,8241 | 0,0068 | 0,8765 | 0,8644 | 0,8155 |
| Logistic Regression (Balanced) | 0,8218 | 0,0095 | **0,9522** | 0,8565 | 0,8602 |
| Decision Tree (Balanced) | 0,8206 | 0,0177 | 0,7904 | 0,8847 | 0,8195 |

Pembobotan seimbang (`class_weight="balanced"` / `sample_weight`) meningkatkan `Recall Berat / Kritis` secara drastis pada Random Forest (`0,6583 → 0,8357`), Gradient Boosting (`0,8235 → 0,9252`), dan Logistic Regression (`0,8765 → 0,9522`). Namun pada Gradient Boosting, pembobotan seimbang sedikit menurunkan `Macro-F1` (`0,9058 → 0,8859`) karena peningkatan *false positive* di kelas minoritas, sehingga kendali sensitivitas kelas berat lebih tepat ditangani melalui **penyesuaian threshold probabilitas** pada model yang terkalibrasi baik.

### 4.3 Uji Ablasi Keputusan Fitur, Hasil Tuning (`RandomizedSearchCV`), dan Model Terpilih

Sebelum tuning, dilakukan uji ablasi 5 skenario fitur pada `Gradient Boosting` (Stratified 5-Fold CV di data latih) untuk menjawab **Keputusan Terbuka**:

| Skenario Fitur | Jumlah Fitur | Macro-F1 | Recall `Berat / Kritis` | QWK | Balanced Acc |
| --- | ---: | ---: | ---: | ---: | ---: |
| Semua 18 fitur kandidat | 18 | 0,9058 | 0,8235 | 0,9386 | 0,9026 |
| Tanpa `akses_layanan_konseling` | 17 | 0,9063 | 0,8183 | 0,9390 | 0,9032 |
| **Tanpa konseling, provinsi, & status PT — pertahankan UKT** | **15** | **0,9076** | **0,8200** | **0,9399** | **0,9032** |
| Tanpa semua fitur sensitif (termasuk UKT) | 15 | 0,8380 | 0,7391 | 0,8985 | 0,8342 |
| Tanpa konseling & semua fitur sensitif | 14 | 0,8371 | 0,7374 | 0,8980 | 0,8340 |

Berdasarkan tabel ablasi dan analisis bias *out-of-fold*, **15 fitur bersih** dipilih sebagai konfigurasi final: membuang `akses_layanan_konseling` (*reverse causality*), `provinsi_domisili_kampus` ($p = 0,1254$), dan `status_perguruan_tinggi` ($p = 0,9269$) justru sedikit **meningkatkan** `Macro-F1` (`0,9058 → 0,9076`) dan `QWK` (`0,9386 → 0,9399`), sedangkan membuang `golongan_ukt` menurunkan `Macro-F1` sebesar `-0,070` poin dan menjatuhkan `Recall Berat / Kritis` subgrup UKT 7–8 pada OOF train set dari `78,8%` menjadi `52,5%`.

Selanjutnya, tiga kandidat terkuat di-tuning menggunakan `RandomizedSearchCV` (`refit="macro_f1"`, Stratified 5-Fold CV pada 15 fitur terpilih):

| Model (Tuned) | Macro-F1 (CV) | Recall `Berat / Kritis` (CV) | QWK (CV) | Balanced Acc (CV) |
| --- | ---: | ---: | ---: | ---: |
| **Gradient Boosting (Tuned)** | **0,8996** | 0,7974 | 0,9335 | 0,8916 |
| Random Forest (Tuned) | 0,8955 | 0,8035 | 0,9340 | 0,8921 |
| Logistic Regression (Tuned) | 0,8275 | 0,9539 | 0,8582 | 0,8677 |

- **Model final terpilih:** `Gradient Boosting (Tuned)` dengan parameter terbaik `n_estimators=200`, `learning_rate=0,05`, `max_depth=4`, `min_samples_leaf=20`, `subsample=0,8`, `max_features="sqrt"`.
- **Alasan pemilihan (`Project.md` bagian 5.3):** Selisih kinerja antara ansambel pohon (`Gradient Boosting (Tuned)`, `Macro-F1 = 0,8996`, `QWK = 0,9335`) dan baseline linear sederhana (`Logistic Regression (Tuned)`, `Macro-F1 = 0,8275`, `QWK = 0,8582`) cukup lebar (`+0,072` pada Macro-F1 dan `+0,075` pada QWK), sehingga model linear tidak dipilih. Dibandingkan `Random Forest (Tuned)` (`0,8955`), `Gradient Boosting (Tuned)` unggul pada kriteria utama `Macro-F1` dan memiliki keteraturan regularisasi (`subsample=0,8`, `min_samples_leaf=20`) yang teruji kuat saat generalisasi ke test set. *(Catatan metodologis: pada 8 iterasi acak, ruang pencarian tidak menyertakan `min_samples_leaf=1` sehingga skor CV tuning `0,8996` sedikit di bawah default `0,9076`; sesuai prinsip isolasi test set, tidak dilakukan tuning ulang setelah evaluasi test set.)*

### 4.4 Evaluasi Threshold Skrining (Opsi A vs Opsi B)

Evaluasi ambang keputusan dilakukan murni pada probabilitas *out-of-fold* (OOF) data latih (`n = 8.000`):

- **Opsi A (`P(Berat / Kritis) >= threshold`):**
  - `threshold = 0,25` → Recall `Berat / Kritis` = `0,9400`, Precision = `0,8634`, False Alarm Rate = `2,50%`, Flagged = `15,7%`.
  - `threshold = 0,30` → Recall `Berat / Kritis` = `0,9096`, Precision = `0,8986`, False Alarm Rate = `1,72%`, Flagged = `14,6%`.
  - **`threshold = 0,40` (terpilih)** → Recall `Berat / Kritis` = **`0,8522`**, Precision = **`0,9324`**, False Alarm Rate = **`1,04%`**, Flagged = **`13,1%`**.
  - `threshold = 0,50` → Recall `Berat / Kritis` = `0,7948`, Precision = `0,9472`, False Alarm Rate = `0,74%`, Flagged = `12,1%`.
- **Opsi B (`P(Sedang) + P(Berat / Kritis) >= threshold`):**
  - Karena kelas `Sedang` mencakup `53,71%` populasi, pada `threshold = 0,50` sebanyak **`66,2%`** mahasiswa ditandai perlu perhatian (dan pada `threshold = 0,85` masih **`61,3%`**), yang berisiko melampaui kapasitas layanan konseling kampus.

**Keputusan threshold:** **Opsi A** dengan ambang default **`0,40`** dipilih sebagai ambang tertinggi yang memenuhi target operasional `Recall Berat / Kritis >= 0,85` pada OOF train set sambil menjaga proporsi mahasiswa tertandai (`13,1%`) tetap realistis. Pada aplikasi Streamlit, konselor tetap diberi opsi berpindah ke Opsi B atau menggeser slider threshold (`0,10–0,90`) sesuai kapasitas unit konseling.

**Kinerja Threshold Terpilih (Opsi A, `0,40`) pada Hold-out Test Set (`n = 2.000`):**

| Opsi | Threshold | Recall `Berat / Kritis` | Precision | False Alarm Rate | Flagged Rate | TP | FP | FN | TN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 0,40 | **0,8780** | **0,9333** | **0,0105** | **0,1350** | 252 | 18 | 35 | 1.695 |

### 4.5 Evaluasi Final pada Hold-out Test Set (20%)

Evaluasi dilakukan **satu kali** di akhir pada 2.000 data uji yang terisolasi sejak awal:

| Metrik Evaluasi Final | Nilai Test Set |
| --- | ---: |
| **Macro-F1** | **0,9116** |
| **Recall `Berat / Kritis` (argmax 4 kelas)** | **0,8362** *(naik ke **0,8780** dengan threshold Opsi A `0,40`)* |
| **Quadratic Weighted Kappa (QWK)** | **0,9422** |
| **Balanced Accuracy** | **0,9081** |
| Recall kelas `Minimal` (`n = 194`) | 0,9124 |
| Recall kelas `Ringan` (`n = 445`) | 0,9461 |
| Recall kelas `Sedang` (`n = 1.074`) | 0,9376 |
| Recall kelas `Berat / Kritis` (`n = 287`) | 0,8362 |

**Confusion Matrix (Test Set, `n = 2.000`):**

| Aktual \ Prediksi | Prediksi: `Minimal` | Prediksi: `Ringan` | Prediksi: `Sedang` | Prediksi: `Berat / Kritis` |
| --- | ---: | ---: | ---: | ---: |
| **Aktual: `Minimal`** | **177** | 17 | 0 | 0 |
| **Aktual: `Ringan`** | 15 | **421** | 9 | 0 |
| **Aktual: `Sedang`** | 0 | 53 | **1.007** | 14 |
| **Aktual: `Berat / Kritis`** | 0 | 0 | 47 | **240** |

Terlihat pola kesalahan ordinal yang sangat rapi: **tidak ada satu pun kesalahan prediksi dengan jarak ≥ 2 tingkat keparahan** (0 kasus `Berat / Kritis` yang salah diprediksi sebagai `Minimal` atau `Ringan`, dan 0 kasus `Minimal` yang salah diprediksi sebagai `Sedang` atau `Berat / Kritis`). Seluruh 47 kasus `Berat / Kritis` yang meleset oleh argmax jatuh ke kelas bersebelahan (`Sedang`), dan 12 di antaranya berhasil ditangkap kembali oleh ambang skrining `0,40` sehingga `TP` meningkat dari `240` menjadi `252` (`87,8%`).

### 4.6 Faktor Risiko (SHAP) dan Analisis Bias Subgrup

**Top-15 Faktor yang Paling Berasosiasi dengan Kelas `Berat / Kritis` (Global Mean `|SHAP|`, bukan klaim sebab-akibat):**

| Peringkat | Fitur | Mean `|SHAP|` |
| ---: | --- | ---: |
| 1 | `frekuensi_keluhan_somatik_mingguan` | 0,0938 |
| 2 | `durasi_tidur_harian_jam` | 0,0398 |
| 3 | `golongan_ukt: UKT Golongan 7-8 (> Rp 9jt)` | 0,0311 |
| 4 | `skor_kesepian_dan_isolasi_sosial` | 0,0304 |
| 5 | `skor_tekanan_masa_depan_karir` | 0,0229 |
| 6 | `skor_kecemasan_akademik` | 0,0222 |
| 7 | `skor_tekanan_finansial` | 0,0193 |
| 8 | `beban_sks_semester_ini` | 0,0167 |
| 9 | `golongan_ukt: Penerima Beasiswa KIP-Kuliah / Penuh` | 0,0153 |
| 10 | `golongan_ukt: UKT Golongan 5-6 (Rp 5jt - 8jt)` | 0,0128 |
| 11 | `semester_studi` | 0,0078 |
| 12 | `golongan_ukt: UKT Golongan 3-4 (Rp 2jt - 4jt)` | 0,0068 |
| 13 | `golongan_ukt: UKT Golongan 1-2 (Rp 500rb - 1jt)` | 0,0038 |
| 14 | `indeks_prestasi_kumulatif_ipk` | 0,0030 |
| 15 | `durasi_layar_harian_jam` | 0,0028 |

**Ringkasan Analisis Bias Subgrup pada Hold-out Test Set (`n = 2.000`):**

1. **Subgrup `golongan_ukt`:**

| Grup | `n` | Macro-F1 | Recall `Berat / Kritis` | Flagged (%) |
| --- | ---: | ---: | ---: | ---: |
| `UKT Golongan 7-8 (> Rp 9jt)` | 275 | 0,8506 | 0,8171 | 25,8% |
| `UKT Golongan 5-6 (Rp 5jt - 8jt)` | 491 | 0,8934 | 0,8261 | 22,2% |
| `UKT Golongan 3-4 (Rp 2jt - 4jt)` | 687 | 0,9005 | 0,8333 | 8,0% |
| `Penerima Beasiswa KIP-Kuliah / Penuh` | 319 | 0,9410 | 0,9091 | 8,2% |
| `UKT Golongan 1-2 (Rp 500rb - 1jt)` | 228 | 0,9532 | 1,0000 | 3,9% |

2. **Subgrup `status_perguruan_tinggi` (tidak dimasukkan sebagai fitur model, tetap diaudit keadilannya):**

| Grup | `n` | Macro-F1 | Recall `Berat / Kritis` | Flagged (%) |
| --- | ---: | ---: | ---: | ---: |
| `Perguruan Tinggi Keagamaan` | 103 | 0,8487 | 0,6364 | 16,5% |
| `PTN Badan Hukum (PTN-BH)` | 738 | 0,9215 | 0,8090 | 11,4% |
| `Politeknik Negeri / Vokasi` | 186 | 0,8739 | 0,8286 | 16,7% |
| `PTS Akreditasi Unggul` | 390 | 0,9290 | 0,8462 | 12,6% |
| `PTN BLU / Satker` | 583 | 0,9074 | 0,9101 | 15,3% |

3. **Subgrup `provinsi_domisili_kampus` (38 provinsi, tidak dimasukkan sebagai fitur model, `n = 39–68` per provinsi di test set):** rata-rata `Macro-F1 = 0,909` (`std = 0,051`), median `Recall Berat / Kritis = 0,866` (rata-rata `0,842`, `std = 0,149`), dan rata-rata `Flagged = 13,5%`.

---

## Bab 5. Pembahasan, Etika, Privasi, dan Keterbatasan

### 5.1 Pembahasan Temuan Utama
- **Keselarasan EDA dan SHAP:** Seluruh faktor dominan pada SHAP global (`frekuensi_keluhan_somatik_mingguan`, `durasi_tidur_harian_jam`, `golongan_ukt`, `skor_kesepian_dan_isolasi_sosial`, `skor_tekanan_masa_depan_karir`, `skor_kecemasan_akademik`, dan `skor_tekanan_finansial`) selaras dengan pola EDA. Perlu dicatat secara kritis bahwa `frekuensi_keluhan_somatik_mingguan` (`Mean |SHAP| = 0,0938`, Spearman `r = 0,660`) dan `skor_kecemasan_akademik` (`Mean |SHAP| = 0,0222`, Spearman `r = 0,631`) sudah mendekati manifestasi gejala distres itu sendiri, sehingga kinerja tinggi model (`Macro-F1 = 0,9116`) tidak boleh disalahartikan sebagai kemampuan memprediksi distres jauh sebelum gejala muncul.
- **Penetapan Akhir Keputusan Terbuka (`Project.md` Bagian 11):**
  1. **Model final:** `Gradient Boosting (Tuned)` dipilih karena unggul jelas atas baseline linear (`+0,072` Macro-F1 CV) dan terkuat pada kriteria utama `Macro-F1`.
  2. **Threshold skrining:** **Opsi A (`P(Berat / Kritis) >= 0,40`)** dipilih agar prioritas skrining tetap fokus pada kelompok berisiko tertinggi (`13,5%` tertandai di test set, `Recall = 87,8%`, `False Alarm = 1,05%`), alih-alih Opsi B yang menandai >61% mahasiswa.
  3. **`akses_layanan_konseling`:** **Dibuang** karena menunjukkan indikasi *reverse causality* pada EDA (mahasiswa yang telah mengakses konseling memiliki proporsi `Berat / Kritis` lebih tinggi 16,8%–18,8%) dan penghapusannya justru sedikit menaikkan `Macro-F1` CV (`0,9058 → 0,9063`).
  4. **Fitur sensitif (`provinsi_domisili_kampus`, `status_perguruan_tinggi`, `golongan_ukt`):** **Dipisahkan berdasarkan bukti empiris & etika.** `provinsi_domisili_kampus` ($p = 0,1254$) dan `status_perguruan_tinggi` ($p = 0,9269$) **dibuang** karena tidak signifikan, menyumbang puluhan kolom *one-hot* berisik, dan penghapusannya menaikkan `Macro-F1` CV (`0,9076`) sekaligus mencegah profiling wilayah/jenis kampus. Sebaliknya, `golongan_ukt` **dipertahankan** sebagai indikator beban biaya kuliah karena penghapusannya menurunkan `Macro-F1` ~7 poin dan merusak keadilan deteksi (menjatuhkan Recall `Berat / Kritis` subgrup UKT 7–8 ke `52,5%`). Meski demikian, disparitas laju penandaan (`Flagged` 3,9% pada UKT 1–2 vs 25,8% pada UKT 7–8, mengikuti prevalensi dataset 5,6% vs 31,0%) serta penurunan recall pada subgrup kecil `Perguruan Tinggi Keagamaan` (`n = 103`, Recall argmax `0,6364`, namun `Flagged = 16,5%`) wajib terus dipantau apabila sistem dikembangkan ke data nyata.
  5. **Penamaan istilah:** Digunakan istilah **"tingkat distres"** secara konsisten pada judul aplikasi, README, dan laporan agar selaras dengan target gabungan depresi–kecemasan dan menghindari kesan diagnosis depresi klinis.
- **Keseimbangan operasional bagi konselor:** Pada simulasi 2.000 mahasiswa (test set), ambang Opsi A `0,40` menandai `270` mahasiswa (`13,5%`) yang `252` di antaranya benar-benar berada pada kelas `Berat / Kritis` (`Precision = 93,3%`) dengan hanya `18` *false alarm*. Jika unit konseling memiliki kapasitas lebih luas untuk meminimalkan kasus terlewat, menggeser slider threshold ke `0,25`–`0,30` dapat menaikkan recall hingga `91%–94%` dengan tambahan beban penandaan yang tetap terkendali (`14,6%–15,7%`).

### 5.2 Etika dan Privasi
- Hasil skrining tidak boleh dipakai untuk menyeleksi, menghukum, memberi sanksi akademik, atau mengucilkan mahasiswa.
- Aplikasi dirancang **tanpa identitas pribadi** (tanpa nama/NIM) dan **tanpa penyimpanan input**; pada unggahan batch, kolom identitas umum yang tidak sengaja disertakan akan diabaikan.
- Penggunaan nyata di lingkungan kampus mensyaratkan persetujuan responden (*informed consent*), anonimisasi, izin institusi/komite etik, dan pendampingan konselor profesional.

### 5.3 Keterbatasan Penelitian
1. **Label anotasi AI:** label keparahan dihasilkan oleh anotasi model AI, bukan ahli klinis maupun kuesioner baku.
2. **Keaslian survei belum terverifikasi:** tidak tersedia dokumentasi metode sampling, institusi pengumpul, maupun izin etik; data berpotensi sintetis atau sangat diproses model.
3. **Belum tervalidasi di populasi nyata:** model belum diuji pada mahasiswa nyata di kampus (termasuk mahasiswa Universitas Bina Insani).
4. **Kedekatan fitur dengan gejala:** `skor_kecemasan_akademik` dan `frekuensi_keluhan_somatik_mingguan` sudah dekat dengan manifestasi gejala target.
5. **Target gabungan:** label menyatukan depresi dan kecemasan sehingga tidak dapat ditafsirkan sebagai depresi tunggal.
6. **Potensi bias subgrup:** disparitas kinerja atau laju penandaan antar kelompok UKT, jenis perguruan tinggi, atau provinsi harus terus diawasi.

---

## Bab 6. Kesimpulan dan Saran Pengembangan

### 6.1 Kesimpulan
- Prototipe sistem skrining tingkat distres mahasiswa Indonesia berbasis klasifikasi multi-kelas ordinal berhasil dibangun secara *end-to-end* mulai dari deteksi dan pembersihan *data leakage*, pipeline preprocessing terstratifikasi, perbandingan 4 model, uji ablasi fitur terbuka (18 → 15 fitur bersih), optimasi threshold berbasis recall kelas `Berat / Kritis`, penjelasan asosiasi fitur (SHAP), analisis bias subgrup, hingga aplikasi web Streamlit 5 halaman.
- Model final **`Gradient Boosting (Tuned)`** mencapai kinerja hold-out test set **`Macro-F1 = 0,9116`**, **`QWK = 0,9422`**, **`Balanced Accuracy = 0,9081`**, dengan **0 kesalahan prediksi berjarak ≥ 2 kelas ordinal**. Dengan ambang skrining **Opsi A (`0,40`)**, deteksi kelas prioritas `Berat / Kritis` meningkat menjadi **`87,80%`** (`252/287` kasus) dengan `Precision = 93,33%`, `False Alarm Rate = 1,05%`, dan `13,5%` populasi tertandai.
- Faktor dengan asosiasi SHAP tertinggi terhadap `Berat / Kritis` adalah `frekuensi_keluhan_somatik_mingguan`, `durasi_tidur_harian_jam`, `golongan_ukt` (khususnya UKT 7–8), `skor_kesepian_dan_isolasi_sosial`, `skor_tekanan_masa_depan_karir`, `skor_kecemasan_akademik`, dan `skor_tekanan_finansial`. Seluruh hasil tetap diposisikan sebagai **prototipe teknis skrining**, bukan diagnosis klinis.

### 6.2 Saran Pengembangan
1. Melakukan validasi ulang menggunakan kuesioner baku berbahasa Indonesia yang tervalidasi (seperti **PHQ-9** atau **DASS-21**, dengan memeriksa versi dan izin penggunaan), disertai *informed consent* dan anonimisasi.
2. Bekerja sama dengan unit layanan konseling kampus untuk menilai kegunaan praktis serta kalibrasi ambang skrining terhadap kapasitas konselor nyata.
3. Membandingkan pola dan generalisasi model pada dataset kesehatan mental mahasiswa lain yang memiliki dokumentasi metodologi dan etik yang jelas.

---

## Daftar Pustaka / Sitasi Dataset

```bibtex
@misc{luthfi_mental_health_genz_indonesia_2026,
  author       = {Luthfi Muth'athohirin},
  title        = {Survei Kesehatan Mental Mahasiswa & Gen-Z Indonesia 2026},
  year         = {2026},
  publisher    = {Kaggle},
  howpublished = {\url{https://www.kaggle.com/datasets/luthfimuthathohirin/indonesia-kesehatan-mental-gen-z-akademik-2026}}
}
```
