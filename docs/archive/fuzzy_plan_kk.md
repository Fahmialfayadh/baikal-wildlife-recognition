# Rencana Implementasi: TSK Fuzzy Ensemble Rule Aggregation untuk Klasifikasi & Triage Satwa Liar (Baikal Dataset)

## 1. Tujuan & Posisi Proyek (FP Kecerdasan Komputasional)

Proyek ini berfokus pada **pengambilan keputusan di bawah ketidakpastian (*decision-making under uncertainty*) dan *risk triage*** dengan menggabungkan prediksi dari dua paradigma model yang berbeda dari *pipeline* Data Mining:

* **Model 1 (`M1` — XGBoost):** Kuat pada fitur tabular metadata deteksi (*bounding box*, rasio aspek, skor detektor) dan *frozen visual embeddings* (membantu mendeteksi kelas yang sering lolos detektor seperti `hare` atau `badger`).

* **Model 2 (`M2` — Fine-Tuned Deep Learning: `ConvNeXt-V2` / `DINOv2`):** Kuat pada ekstraksi fitur visual/tekstur tingkat tinggi pada citra *camera trap* siang (RGB) maupun malam (IR).

Alih-alih menggabungkan kedua model tersebut dengan rata-rata statis (*simple soft voting*) atau mengekstrak fitur kualitas citra manual yang rumit, sistem ini menggunakan **Takagi-Sugeno-Kang (TSK) Fuzzy Inference System** dengan dua metode **Ensemble Rule Aggregation** sejajar (**Bagging** dan **AdaBoost.R2**) mengacu pada metodologi **Wang, Gault, & Greer (2025)**.

### Kontribusi Utama Sistem Fuzzy:

1. **Arbitrase Multi-Model:** Menentukan bobot kepercayaan optimal ketika `DL` dan `XGBoost` sepakat maupun saling bertentangan.

2. **Data-Driven Rule Aggregation & Interpretability:** Mengadu dua mekanisme ensemble pada aturan TSK—**Bagging** (menekan *overfitting* melalui *bootstrap* MF) dan **AdaBoost.R2** (memberi bobot suara/voting strength pada aturan terakurat serta mengekstrak *star rules*).

3. **Burst-Level Aggregation & Human-in-the-Loop Triage:** Menggunakan keluaran TSK dari model pemenang sebagai bobot *pooling* antar-frame dalam satu kejadian beruntun (`burst_group_id`) sekaligus menyaring prediksi meragukan ke antrean verifikasi manual (*Triage*).

## 2. Arsitektur Alur Kerja (*End-to-End Pipeline*)

```
[Output Stage 2 Datmin: Calibrated Probabilities DL & XGBoost + Metadata Burst]
                                      │
                                      ▼
         ┌────────────────────────────────────────────────────────┐
         │ 1. EKSTRAKSI INPUT FUZZY RINGKAS (3 Fitur Numerik)     │
         │    • x1: Margin Keyakinan DL (p1_DL - p2_DL)           │
         │    • x2: Margin Keyakinan XGBoost (p1_XGB - p2_XGB)    │
         │    • x3: Konsensus Antar-Model (Cosine Similarity)     │
         └────────────────────────────────────────────────────────┘
                                      │
               ┌──────────────────────┴──────────────────────┐
               ▼                                             ▼
    [fuzzy_val.parquet (10%)]                     [fuzzy_test.parquet (15%)]
     (Khusus Training & Tuning                     (Terkunci Penuh untuk
      MF, Consequent, Bagging,                      Evaluasi & Pemilihan
      & AdaBoost — Anti-Leakage)                    Model Pemenang)
               │                                             │
               ▼                                             │
         ┌────────────────────────────────────────────────────────┐
         │ 2. KOMPARASI PROGRESIF ARSITEKTUR TSK ENSEMBLE         │
         │    • Tahap 0 (B-0): Baseline Non-Fuzzy (Soft Voting)   │
         │    • Tahap 1 (TSK-Base): TSK Standar (Summation)       │
         │         ├──► Tahap 2A (TSK-Bag): TSK + Bagging         │
         │         └──► Tahap 2B (TSK-Ada): TSK + AdaBoost.R2     │
         └────────────────────────────────────────────────────────┘
                                      │
                                      ▼
         ┌────────────────────────────────────────────────────────┐
         │ 3. PEMILIHAN MODEL TERBAIK -> BURST POOLING & TRIAGE   │
         │    • Pilih 1 Varian TSK Terbaik (Champion Model)       │
         │    • Weighted Prob/Logit Pooling per burst_group_id    │
         │    • Penentuan Zona Triage (Auto / Standard / Critical)│
         └────────────────────────────────────────────────────────┘



```

## 3. Spesifikasi Input, Basis Aturan, & Target Pembelajaran

### 3.1 Variabel Input Fuzzy ($X \in \mathbb{R}^3$)

Mengikuti protokol Wang et al. (2025) yang membatasi dimensi input maksimal $\le 5$ fitur untuk mencegah *rule explosion*, sistem TSK menggunakan **3 fitur numerik** yang diekstrak langsung dari keluaran terkalibrasi (`Temperature Scaling` pada data `Val`):

1. $x_1$ **(`margin_dl`)** $\in [0, 1]$: Selisih peluang kelas ke-1 dan ke-2 dari model DL ($p^{(DL)}_1 - p^{(DL)}_2$).

2. $x_2$ **(`margin_xgb`)** $\in [0, 1]$: Selisih peluang kelas ke-1 dan ke-2 dari model XGBoost ($p^{(XGB)}_1 - p^{(XGB)}_2$).

3. $x_3$ **(`model_agreement`)** $\in [0, 1]$: Keselarasan distribusi prediksi antara DL dan XGBoost (diukur dengan *Cosine Similarity* antara vektor probabilitas $\mathbf{p}^{(DL)}$ dan $\mathbf{p}^{(XGB)}$).

*Catatan Preprocessing:* Seluruh fitur input dinormalisasi menggunakan parameter statistik (`mean`/`std` atau `min`/`max`) yang dihitung **hanya pada `Val`**.

### 3.2 Fungsi Keanggotaan (*Membership Functions* / MF) & Basis Aturan

* **Bentuk Kurva MF:** Menggunakan **Gaussian MF** sebagai konfigurasi utama (dengan pengaman $\epsilon = 10^{-8}$ agar bebas dari *zero-firing* / `NaN`), serta uji perbandingan **Trapezoidal MF** jika diperlukan.

* **Jumlah Himpunan & Aturan (dengan 3 input** $x_1, x_2, x_3$**):**

  * **2 Himpunan Linguistik** (*Low*, *High*): terbentuk $2^3 = \mathbf{8\text{ aturan}}$ (ringkas dan sangat mudah diinterpretasikan).

  * **3 Himpunan Linguistik** (*Low*, *Medium*, *High*): terbentuk $3^3 = \mathbf{27\text{ aturan}}$ (resolusi lebih halus).

* **Struktur Aturan TSK Orde-1:**

  $$
  \text{IF } x_1 \text{ is } A_{r,1} \text{ AND } x_2 \text{ is } A_{r,2} \text{ AND } x_3 \text{ is } A_{r,3} \text{ THEN } y_r(X) = b_{r,0} + b_{r,1} x_1 + b_{r,2} x_2 + b_{r,3} x_3
  $$

### 3.3 Target Pelatihan ($Y_i$) pada Data `Val`

Karena algoritma **AdaBoost.R2** pada paper Wang et al. (2025) melatih aturan untuk target regresi kontinu $Y_i \in [0, 1]$, target latih pada `fuzzy_val.parquet` didefinisikan sebagai **Skor Keandalan Prediksi (*Prediction Reliability Target*)**:

* $Y_i = P(y = y_{\text{true}} \mid X_i)$ atau $Y_i = 1.0$ jika tebakan kelas teratas model fusi sesuai dengan *ground truth* spesies asli ($y_{\text{pred}} = y_{\text{true}}$), dan $Y_i = 0.0$ jika salah.

* Dengan target ini, sistem TSK belajar memprediksi seberapa besar bobot kepercayaan yang layak diberikan pada setiap frame ($w_t = \hat{y}_t$).

## 4. Desain Eksperimen Komparatif (Fokus Arsitektur TSK Ensemble)

Sesuai struktur eksperimen pada **Wang, Gault, & Greer (2025)**, pengujian disusun secara progresif mulai dari *baseline* non-fuzzy, berlanjut ke TSK standar, lalu bercabang ke dua metode agregasi ensemble sejajar (**Bagging** vs. **AdaBoost.R2**):

| Tahap | Kode Model | Nama Metode | Mekanisme & Peran dalam Eksperimen | 
| ----- | ----- | ----- | ----- | 
| **Tahap 0** | **B-0** | **Non-Fuzzy Baseline** | Rata-rata probabilitas statis ($0.5 P_{\text{DL}} + 0.5 P_{\text{XGB}}$) dan *pooling* seragam per *burst* ($w_t = 1$). Pembanding utama sebelum menggunakan logika fuzzy. | 
| **Tahap 1** | **TSK-Base** | **TSK Standar (*Summation*)** | Agregasi standar memakai rata-rata tertimbang *firing strength* $f_r(X)$ dengan optimasi MBGD-RDA / Ridge. Mengukur efek aturan fuzzy murni tanpa ensemble. | 
| **Tahap 2A** | **TSK-Bag** | **TSK + Bagging Aggregation** | *Bootstrap sampling* pada himpunan keanggotaan (MF) aturan TSK untuk menekan *overfitting*, meredam *noise* frame malam/buram, dan menjaga generalisasi. | 
| **Tahap 2B** | **TSK-Ada** | **TSK + AdaBoost.R2 Aggregation** | Memperlakukan tiap aturan TSK sebagai *weak learner* yang di-boosting secara sekuensial; menghitung *voting strength* $\ln(1/\beta_r)$ untuk fokus pada kasus sulit & mengekstrak *star rules*. | 

## 5. Protokol Pemilihan Model Pemenang & Integrasi Output Akhir

### 5.1 Pemilihan Varian Terbaik (*Champion Model Selection*)

Ketiga varian TSK (`TSK-Base`, `TSK-Bag`, dan `TSK-Ada`) **tidak digabungkan lagi menjadi satu**, melainkan diadu pada data `Test` (15% terkunci) untuk menghasilkan tabel perbandingan kinerja. **Satu varian TSK terbaik** dipilih berdasarkan keunggulan metrik evaluasi utama (Bagian 6) dan dikunci sebagai mesin inferensi final untuk menghitung bobot akhir pada demonstrasi/aplikasi sistem.

### 5.2 Fusi Frame, Burst Pooling, & Sistem Triage

1. **Bobot Kepercayaan Tingkat Frame (**$w_t$**):**
   Keluaran dari model TSK pemenang $\hat{y}_t \in [0, 1]$ digunakan sebagai bobot kepercayaan frame:

   $$
   w_t = \text{clip}(\hat{y}_t, \epsilon, 1.0)
   $$

2. **Agregasi *Burst* (`burst_group_id`):**
   Seluruh frame dalam satu *burst* digabung menggunakan rata-rata tertimbang skor kepercayaan fuzzy:

   $$
   P_{\text{burst}} = \frac{\sum_{t \in \text{burst}} w_t \cdot P_{\text{fused}, t}}{\sum_{t \in \text{burst}} w_t}
   $$

   *Efeknya:* Frame malam yang buram atau saat `DL` dan `XGBoost` bertentangan akan mendapat $w_t$ kecil sehingga tidak merusak prediksi satu *burst*.

3. **Sistem Prioritas *Triage* (**$s_{\text{burst}}$**):**
   Menggabungkan ketidakpastian rata-rata *burst* ($1 - \bar{w}_{\text{burst}}$) dan konflik prediksi antar-frame dalam satu *burst*:

   * **Auto-Accept (**$s_{\text{burst}} \le 35$**):** `DL` dan `XGBoost` sepakat dengan margin tinggi $\to$ otomatis masuk basis data konservasi.

   * **Standard Review (**$35 < s_{\text{burst}} \le 70$**):** Keyakinan menengah atau perbedaan ringan antar-model $\to$ verifikasi rutin.

   * **Critical Review (**$s_{\text{burst}} > 70$**):** Konflik tajam antara `DL` dan `XGBoost` atau margin sangat rendah $\to$ prioritas pengecekan ahli ekologi.

## 6. Metrik Evaluasi Eksperimen & Pemilihan Fuzzy Terbaik

Evaluasi dilakukan pada `fuzzy_test.parquet` (15%) mencakup aspek akurasi internal TSK, performa klasifikasi hilir, kalibrasi, efisiensi *triage*, dan interpretabilitas:

| Kategori Evaluasi | Metrik Utama | Fungsi & Kriteria Pemilihan Pemenang | 
| ----- | ----- | ----- | 
| **1. Akurasi Prediksi Skor Fuzzy (Internal)** | **RMSE & MAE** (terhadap target reliabilitas $Y_i$) | Metrik standar dari paper Wang et al. (2025) untuk mengukur akurasi TSK dalam memprediksi bobot kepercayaan frame. Nilai lebih rendah lebih baik. | 
| **2. Performa Klasifikasi Spesies (Dampak Hilir)** | **Burst Macro-F1 & Rare-Class Recall** (`wolf`, `lynx`, `badger`, `hare`) | Penentu utama apakah bobot $w_t$ dari Fuzzy meningkatkan ketepatan klasifikasi setelah *burst pooling* dibanding `B-0`. | 
| **3. Kalibrasi Keyakinan** | **ECE (*Expected Calibration Error*) & Brier Score** | Mengukur keselarasan skor probabilitas akhir terhadap akurasi aktual (mencegah prediksi yang terlalu percaya diri saat salah). | 
| **4. Efisiensi Triage Manusia** | **Error Capture Rate (@20% / @30% Review)** | Mengukur persentase kesalahan prediksi yang berhasil dijaring ke zona *Critical Review* saat kurator memeriksa 20%–30% data teratas. | 
| **5. Interpretabilitas & Stabilitas** | **Rule Compactness & Voting Strength Ranking** | Menganalisis aturan paling dominan (via *voting strength* $\ln(1/\beta_r)$ pada `TSK-Ada`) serta kesesuaiannya dengan intuisi domain. | 

## 7. Pembagian Tahap Pengerjaan (*Action Plan*)

* **Tahap 1 — Ekspor Artefak dari Datmin:** Kumpulkan file prediksi terkalibrasi (`fuzzy_val.parquet` dan `fuzzy_test.parquet`) yang memuat probabilitas 8 kelas dari `DL` dan `XGBoost`, label asli (`y_true`), dan `burst_group_id`.

* **Tahap 2 — Konstruksi 3 Fitur Input & Normalisasi Anti-Leakage:** Hitung $x_1$ (`margin_dl`), $x_2$ (`margin_xgb`), $x_3$ (`model_agreement`), dan target reliabilitas $Y_i$; simpan parameter skaler dari `Val`.

* **Tahap 3 — Implementasi Inti TSK (`TSK-Base`, `TSK-Bag`, `TSK-Ada`):** Bangun modul Python untuk ketiganya di atas data `Val`.

* **Tahap 4 — Evaluasi, Pemilihan Champion Model, & Ekstraksi *Star Rules*:** Jalankan evaluasi pada `fuzzy_test.parquet`, bandingkan seluruh metrik pada tabel evaluasi untuk memilih satu varian terbaik, dan dokumentasikan *star rules*-nya.

## 8. Referensi

1. **Wang, H., Gault, R., & Greer, D. (2025).** *Ensemble rule aggregation for Takagi-Sugeno-Kang fuzzy systems*. Fuzzy Sets and Systems (atau publikasi terkait arsitektur TSK Rule Ensemble dengan *Bagging* dan *AdaBoost.R2*). — **Referensi Utama Metodologi.**

2. **Takagi, T., & Sugeno, M. (1985).** *Fuzzy identification of systems and its applications to modeling and control*. IEEE Transactions on Systems, Man, and Cybernetics, SMC-15(1), 116–132. — **Fondasi Sistem Inferensi Fuzzy TSK.**