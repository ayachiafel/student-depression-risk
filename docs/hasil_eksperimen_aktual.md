# Ringkasan Angka Hasil Eksperimen Aktual

Dokumen ini dihasilkan otomatis dari `models/model_metadata.json`.

## 1. Ringkasan Konfigurasi Model Terpilih
- **Model final:** `Gradient Boosting (Tuned)`
- **Parameter terbaik:** `{'classifier__subsample': 0.8, 'classifier__n_estimators': 200, 'classifier__min_samples_leaf': 20, 'classifier__max_features': 'sqrt', 'classifier__max_depth': 4, 'classifier__learning_rate': 0.05}`
- **Jumlah fitur bersih:** 15 kolom (`include_counseling=False`, `include_sensitive=True`, `include_location_and_pt=False`, fitur terbuka dibuang: `['status_perguruan_tinggi', 'provinsi_domisili_kampus', 'akses_layanan_konseling']`)
- **Threshold skrining default:** Opsi `A` dengan ambang `0.4`

## 1b. Uji Ablasi Keputusan Fitur Terbuka (Gradient Boosting, Stratified 5-Fold CV)
| Model | Jumlah Fitur | Macro-F1 | Recall Berat/Kritis | QWK | Balanced Acc |
| --- | --- | --- | --- | --- | --- |
| Semua 18 fitur kandidat | 18 | 0.9058 | 0.8235 | 0.9386 | 0.9026 |
| Tanpa akses_layanan_konseling (17) | 17 | 0.9063 | 0.8183 | 0.939 | 0.9032 |
| Tanpa konseling, provinsi, & status PT — pertahankan UKT (15) | 15 | 0.9076 | 0.82 | 0.9399 | 0.9032 |
| Tanpa semua fitur sensitif (15) | 15 | 0.838 | 0.7391 | 0.8985 | 0.8342 |
| Tanpa konseling & semua fitur sensitif (14) | 14 | 0.8371 | 0.7374 | 0.898 | 0.834 |

## 2. Perbandingan 4 Model (Default vs Balanced — Stratified 5-Fold CV)
| Model | Macro-F1 | Macro-F1 (std) | Recall Berat/Kritis | QWK | Balanced Acc |
| --- | --- | --- | --- | --- | --- |
| Gradient Boosting | 0.9058 | 0.0052 | 0.8235 | 0.9386 | 0.9026 |
| Gradient Boosting (Balanced SW) | 0.8859 | 0.0067 | 0.9252 | 0.9227 | 0.919 |
| Random Forest (Balanced) | 0.8804 | 0.0062 | 0.8357 | 0.9208 | 0.8894 |
| Random Forest | 0.851 | 0.0064 | 0.6583 | 0.9068 | 0.8197 |
| Decision Tree | 0.8253 | 0.0053 | 0.7939 | 0.8859 | 0.8266 |
| Logistic Regression (Baseline) | 0.8241 | 0.0068 | 0.8765 | 0.8644 | 0.8155 |
| Logistic Regression (Balanced) | 0.8218 | 0.0095 | 0.9522 | 0.8565 | 0.8602 |
| Decision Tree (Balanced) | 0.8206 | 0.0177 | 0.7904 | 0.8847 | 0.8195 |

## 3. Hasil Hyperparameter Tuning (`RandomizedSearchCV`)
| Model | Macro-F1 | Recall Berat/Kritis | QWK | Balanced Acc |
| --- | --- | --- | --- | --- |
| Gradient Boosting (Tuned) | 0.8996 | 0.7974 | 0.9335 | 0.8916 |
| Random Forest (Tuned) | 0.8955 | 0.8035 | 0.934 | 0.8921 |
| Logistic Regression (Tuned) | 0.8275 | 0.9539 | 0.8582 | 0.8677 |

## 4. Evaluasi Final pada Hold-out Test Set (20%)
| Metrik | Nilai |
| --- | --- |
| macro_f1 | 0.9116 |
| recall_berat_kritis | 0.8362 |
| qwk | 0.9422 |
| balanced_accuracy | 0.9081 |
| recall_Minimal | 0.9124 |
| recall_Ringan | 0.9461 |
| recall_Sedang | 0.9376 |
| recall_Berat / Kritis | 0.8362 |

## 5. Kinerja Threshold Skrining Terpilih di Test Set
| option | threshold | recall | recall_berat_kritis | precision | false_alarm_rate | flagged_rate | tp | fp | fn | tn |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 0.4 | 0.878 | 0.878 | 0.9333 | 0.0105 | 0.135 | 252 | 18 | 35 | 1695 |

## 6. Confusion Matrix (Test Set)
| Aktual / Prediksi | Prediksi: Minimal | Prediksi: Ringan | Prediksi: Sedang | Prediksi: Berat / Kritis |
| --- | --- | --- | --- | --- |
| Aktual: Minimal | 177 | 17 | 0 | 0 |
| Aktual: Ringan | 15 | 421 | 9 | 0 |
| Aktual: Sedang | 0 | 53 | 1007 | 14 |
| Aktual: Berat / Kritis | 0 | 0 | 47 | 240 |

## 7. Top-15 Faktor yang Berasosiasi dengan Kelas 'Berat / Kritis' (Mean |SHAP|)
| Fitur | Mean |SHAP| |
| --- | --- |
| frekuensi_keluhan_somatik_mingguan | 0.0938 |
| durasi_tidur_harian_jam | 0.0398 |
| golongan_ukt_UKT Golongan 7-8 (> Rp 9jt) | 0.0311 |
| skor_kesepian_dan_isolasi_sosial | 0.0304 |
| skor_tekanan_masa_depan_karir | 0.0229 |
| skor_kecemasan_akademik | 0.0222 |
| skor_tekanan_finansial | 0.0193 |
| beban_sks_semester_ini | 0.0167 |
| golongan_ukt_Penerima Beasiswa KIP-Kuliah / Penuh | 0.0153 |
| golongan_ukt_UKT Golongan 5-6 (Rp 5jt - 8jt) | 0.0128 |
| semester_studi | 0.0078 |
| golongan_ukt_UKT Golongan 3-4 (Rp 2jt - 4jt) | 0.0068 |
| golongan_ukt_UKT Golongan 1-2 (Rp 500rb - 1jt) | 0.0038 |
| indeks_prestasi_kumulatif_ipk | 0.003 |
| durasi_layar_harian_jam | 0.0028 |

## 8. Ringkasan Analisis Bias Subgrup (Test Set)
### Subgrup `golongan_ukt`
| Grup | n | Macro-F1 | Recall Berat/Kritis | Flagged (%) |
| --- | --- | --- | --- | --- |
| UKT Golongan 7-8 (> Rp 9jt) | 275 | 0.8506 | 0.8171 | 25.8 |
| UKT Golongan 5-6 (Rp 5jt - 8jt) | 491 | 0.8934 | 0.8261 | 22.2 |
| UKT Golongan 3-4 (Rp 2jt - 4jt) | 687 | 0.9005 | 0.8333 | 8.0 |
| Penerima Beasiswa KIP-Kuliah / Penuh | 319 | 0.941 | 0.9091 | 8.2 |
| UKT Golongan 1-2 (Rp 500rb - 1jt) | 228 | 0.9532 | 1.0 | 3.9 |

### Subgrup `status_perguruan_tinggi`
| Grup | n | Macro-F1 | Recall Berat/Kritis | Flagged (%) |
| --- | --- | --- | --- | --- |
| Perguruan Tinggi Keagamaan | 103 | 0.8487 | 0.6364 | 16.5 |
| PTN Badan Hukum (PTN-BH) | 738 | 0.9215 | 0.809 | 11.4 |
| Politeknik Negeri / Vokasi | 186 | 0.8739 | 0.8286 | 16.7 |
| PTS Akreditasi Unggul | 390 | 0.929 | 0.8462 | 12.6 |
| PTN BLU / Satker | 583 | 0.9074 | 0.9101 | 15.3 |
