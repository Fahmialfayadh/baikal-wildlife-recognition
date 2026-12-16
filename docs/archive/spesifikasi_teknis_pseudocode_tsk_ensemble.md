# Spesifikasi Teknis & Pseudocode: TSK Fuzzy Ensemble Rule Aggregation
**Proyek:** Final Project Kecerdasan Komputasional (KK) — Baikal Rare Species Recognition  
**Referensi Utama:** Wang, Gault, & Greer (2025), *"Ensemble rule aggregation for Takagi-Sugeno-Kang fuzzy systems"*

---

## 1. Spesifikasi Data & Pra-pemrosesan (`Anti-Leakage`)

### 1.1 Struktur Input Fitur ($X \in \mathbb{R}^{N \times 3}$)
Setiap sampel $i$ (frame deteksi dari split `Val` atau `Test`) direpresentasikan oleh 3 fitur numerik:
* $x_{i,1}$ (`margin_dl`): Selisih probabilitas top-1 dan top-2 keluaran Deep Learning (`ConvNeXt-V2` / `DINOv2`), $p^{(1)}_{\text{DL}} - p^{(2)}_{\text{DL}} \in [0, 1]$.
* $x_{i,2}$ (`margin_xgb`): Selisih probabilitas top-1 dan top-2 keluaran `XGBoost` (tabular metadata + *frozen features*), $p^{(1)}_{\text{XGB}} - p^{(2)}_{\text{XGB}} \in [0, 1]$.
* $x_{i,3}$ (`cosine_sim`): Keselarasan distribusi probabilitas lintas kelas antara DL dan XGBoost:
  $$x_{i,3} = \frac{\mathbf{p}_{\text{DL}} \cdot \mathbf{p}_{\text{XGB}}}{\|\mathbf{p}_{\text{DL}}\|_2 \|\mathbf{p}_{\text{XGB}}\|_2} \in [0, 1]$$

### 1.2 Target Pembelajaran di Split `Val` ($Y \in [0, 1]^N$)
Untuk melatih konsekuen aturan TSK dan menghitung galat per aturan di `Val`, didefinisikan target reliabilitas kontinu $Y_i$:
$$Y_i = \frac{1}{2} \left( \mathbb{I}(\hat{y}_{i,\text{DL}} = y_i^*) \cdot p_{i,\text{DL}}(y_i^*) + \mathbb{I}(\hat{y}_{i,\text{XGB}} = y_i^*) \cdot p_{i,\text{XGB}}(y_i^*) \right)$$
*(Di mana $y_i^*$ adalah label spesies ground-truth. Sampel yang diprediksi benar dengan keyakinan tinggi bernilai mendekati $1.0$, sedangkan sampel yang salah bernilai $0.0$).*

### 1.3 Normalisasi Fitur
Parameter normalisasi $\mu_j, \sigma_j$ (atau $\min_j, \max_j$) **hanya dihitung dari `Val`** lalu diterapkan ke `Val` dan `Test`:
$$\tilde{x}_{i,j} = \text{clip}\left(\frac{x_{i,j} - \min(X_{\text{val}, j})}{\max(X_{\text{val}, j}) - \min(X_{\text{val}, j}) + \epsilon}, 0, 1\right)$$

---

## 2. Arsitektur Dasar TSK Fuzzy System (First-Order)

### 2.1 Fuzzification (Gaussian Membership Functions)
Setiap dimensi input $j \in \{1, 2, 3\}$ dibagi menjadi $M = 3$ himpunan linguistik: **Rendah ($L$)**, **Sedang ($M$)**, dan **Tinggi ($H$)** menggunakan fungsi keanggotaan Gaussian:
$$\mu_{j,m}(\tilde{x}_{i,j}) = \exp\left( -\frac{(\tilde{x}_{i,j} - c_{j,m})^2}{2\sigma_{j,m}^2} \right), \quad m \in \{1, 2, 3\}$$
* Inisialisasi pusat $c_{j,m} \in \{0.15, 0.50, 0.85\}$ (atau via *Fuzzy C-Means* / kuantil `Val`) dan lebar $\sigma_{j,m} = 0.20$.

### 2.2 Rule Base ($R = 27$ Aturan) & Firing Strength
Kombinasi penuh $3^3 = 27$ aturan dibentuk. Untuk aturan ke-$r$ dengan indeks himpunan $(m_1, m_2, m_3)$:
$$f_r(\mathbf{x}_i) = \prod_{j=1}^{3} \mu_{j, m_j}(\tilde{x}_{i,j})$$
Normalized firing strength:
$$\bar{f}_r(\mathbf{x}_i) = \frac{f_r(\mathbf{x}_i)}{\sum_{k=1}^{R} f_k(\mathbf{x}_i) + \epsilon}$$

### 2.3 Konsekuen Linear & Estimasi Parameter (Ridge Least Squares)
Setiap aturan $r$ memiliki keluaran linear lokal:
$$y_r(\mathbf{x}_i) = b_{r,0} + b_{r,1}\tilde{x}_{i,1} + b_{r,2}\tilde{x}_{i,2} + b_{r,3}\tilde{x}_{i,3} = \mathbf{z}_i^\top \mathbf{b}_r$$
dengan $\mathbf{z}_i = [1, \tilde{x}_{i,1}, \tilde{x}_{i,2}, \tilde{x}_{i,3}]^\top$.  
Parameter $\mathbf{B} = [\mathbf{b}_1^\top, \dots, \mathbf{b}_R^\top]^\top \in \mathbb{R}^{4R}$ diestimasi secara tertutup (*closed-form*) di data `Val` menggunakan **Weighted Ridge Regression**:
$$\hat{\mathbf{B}} = \left(\Phi^\top \Phi + \lambda I\right)^{-1} \Phi^\top \mathbf{Y}$$
di mana baris ke-$i$ dari matriks desain $\Phi \in \mathbb{R}^{N \times 4R}$ adalah $\phi_i = [\bar{f}_1(\mathbf{x}_i)\mathbf{z}_i^\top, \dots, \bar{f}_R(\mathbf{x}_i)\mathbf{z}_i^\top]$.

---

## 3. Pseudocode 3 Varian TSK Fuzzy

### 3.1 Varian A: TSK Standar (`Summation` Baseline)

```text
ALGORITHM 1: Standard TSK Fuzzy Inference (Summation)
INPUT:  X_val, Y_val, X_test, lambda_reg
OUTPUT: Y_hat_test

1. FIT_MF(X_val) -> dapatkan parameter (c_{j,m}, sigma_{j,m}) untuk j=1..3, m=1..3
2. BUILD_DESIGN_MATRIX(X):
     Untuk setiap sampel i = 1..N:
       Hitung f_r(x_i) untuk r = 1..27
       Normalisasi f_bar_r(x_i) = f_r(x_i) / sum_k f_k(x_i)
       Susun phi_i = concat_{r=1..27}( f_bar_r(x_i) * [1, x_{i,1}, x_{i,2}, x_{i,3}] )
     Return Phi
3. Phi_val <- BUILD_DESIGN_MATRIX(X_val)
4. B_hat   <- solve((Phi_val.T @ Phi_val + lambda_reg * I), Phi_val.T @ Y_val)
5. Phi_test <- BUILD_DESIGN_MATRIX(X_test)
6. Y_hat_test <- clip(Phi_test @ B_hat, 0.0, 1.0)
7. RETURN Y_hat_test
```

---

### 3.2 Varian B: TSK + Bagging Aggregation (`Bootstrap MF & Sub-Rules`)

```text
ALGORITHM 2: TSK + Bagging Rule Aggregation
INPUT:  X_val, Y_val, X_test, K_estimators = 25, sample_ratio = 0.8, sub_rule_ratio = 0.85
OUTPUT: Y_hat_bagging

1. Inisialisasi list ensemble_models <- []
2. FOR k = 1 TO K_estimators:
     a. Bootstrap sampling dengan pengembalian pada indeks data Val:
        idx_boot <- random_choice(1..N_val, size=int(sample_ratio * N_val), replace=True)
     b. Perturbasi / Bagging pada Membership Functions (MF) & Aturan:
        - Fit atau jitter ringan pusat MF (c_{j,m}) pada X_val[idx_boot]
        - Pilih acak subset aturan aktif S_k subset {1..27} dengan |S_k| = floor(sub_rule_ratio * 27)
     c. Bangun Phi_boot hanya menggunakan aturan aktif S_k
     d. Estimasi parameter konsekuen B_k pada (Phi_boot, Y_val[idx_boot]) via Ridge Regression
     e. Simpan model_k = (MF_k, S_k, B_k) ke ensemble_models
3. INFERENSI PADA X_test:
     Untuk setiap model_k dalam ensemble_models:
       Phi_test_k <- BUILD_DESIGN_MATRIX(X_test, MF_k, active_rules=S_k)
       Y_pred_k   <- clip(Phi_test_k @ B_k, 0.0, 1.0)
4. Agregasi rata-rata seluruh estimator bootstrap:
     Y_hat_bagging <- (1 / K_estimators) * sum_{k=1..K_estimators} Y_pred_k
5. RETURN Y_hat_bagging
```

---

### 3.3 Varian C: TSK + AdaBoost.R2 Rule Aggregation (`Rules as Weak Learners`)

```text
ALGORITHM 3: TSK + AdaBoost.R2 Rule Aggregation
INPUT:  X_val, Y_val, X_test, R = 27 aturan TSK, max_iter = 27
OUTPUT: Y_hat_adaboost, rule_voting_strength (alpha_r)

1. Latih 27 aturan TSK dasar pada (X_val, Y_val) untuk mendapatkan fungsi lokal y_r(x)
   dan matriks firing strength F_val[i, r] = f_bar_r(x_i).
2. Inisialisasi bobot sampel D_1[i] <- 1 / N_val untuk i = 1..N_val.
3. Inisialisasi himpunan aturan terpilih Selected_Rules <- [] dan bobot suara Alpha <- [].

4. FOR t = 1 TO max_iter:
     a. Evaluasi setiap kandidat aturan r yang belum terpilih sebagai weak learner:
        - Prediksi lokal aturan r pada sampel i: pred_{r,i} = y_r(x_i)
        - Hitung galat absolut: L_{r,i} = |Y_val[i] - pred_{r,i}|
        - Normalisasi galat linear (AdaBoost.R2):
          E_r = max_i(L_{r,i}) + eps
          e_{r,i} = L_{r,i} / E_r
        - Hitung weighted loss aturan r (berbobot firing strength & distribusi sampel D_t):
          loss_r = sum_{i=1..N_val} D_t[i] * (e_{r,i})
     b. Pilih aturan terbaik r* = argmin_r (loss_r) dengan error eps_t = loss_{r*}.
     c. IF eps_t >= 0.5:
          BREAK (hentikan iterasi jika tidak ada aturan yang lebih baik dari tebakan acak)
     d. Hitung faktor kepercayaan aturan beta_t = eps_t / (1 - eps_t + eps)
     e. Hitung voting strength aturan r*:
          alpha_t = ln(1 / (beta_t + eps))
     f. Update bobot sampel D_{t+1} (naikkan bobot sampel yang galatnya masih besar):
          Untuk i = 1..N_val:
            D_{t+1}[i] = D_t[i] * (beta_t ** (1 - e_{r*, i}))
          Normalisasi: D_{t+1} = D_{t+1} / sum(D_{t+1})
     g. Simpan (r*, alpha_t) ke Selected_Rules.

5. INFERENSI PADA X_test (Weighted Median / Weighted Average berbobot Firing Strength & Alpha):
     Untuk setiap sampel uji x_i:
       Untuk setiap (r*, alpha_t) dalam Selected_Rules:
         w_{i, t} = alpha_t * f_bar_{r*}(x_i)
       Y_hat_adaboost[i] = sum_t (w_{i, t} * y_{r*}(x_i)) / (sum_t w_{i, t} + eps)
6. RETURN clip(Y_hat_adaboost, 0.0, 1.0), Selected_Rules
```

---

## 4. Pseudocode Hilir: Fusi Probabilitas, Burst Pooling, & Triage

Setelah model TSK pemenang (*Champion Model*) menghasilkan skor reliabilitas frame $\hat{w}_t = \hat{Y}_t \in [0, 1]$:

```text
ALGORITHM 4: Downstream Fusion, Burst Aggregation & Human Triage
INPUT:  P_dl[t, C], P_xgb[t, C], x1_margin_dl[t], x2_margin_xgb[t], w_fuzzy[t], burst_id[t]
OUTPUT: Sequence_Predictions, Triage_Queue

1. FUSI PROBABILITAS LEVEL FRAME (P_fused):
     Untuk setiap frame t:
       # Rasio bobot dinamis antara DL dan XGB berdasarkan margin keyakinan relatif
       gamma_t = x1_margin_dl[t] / (x1_margin_dl[t] + x2_margin_xgb[t] + eps)
       P_fused[t] = gamma_t * P_dl[t] + (1 - gamma_t) * P_xgb[t]

2. BURST AGGREGATION (Fuzzy-Weighted Sequence Pooling):
     Untuk setiap grup sekuens B dalam unique(burst_id):
       T_B = indeks seluruh frame dalam burst B
       # Bobot frame menggunakan output TSK Fuzzy (dengan floor minimal 0.05)
       alpha_seq[t] = max(w_fuzzy[t], 0.05) untuk t dalam T_B
       P_seq[B] = sum_{t in T_B} (alpha_seq[t] * P_fused[t]) / sum_{t in T_B} alpha_seq[t]
       y_pred_seq[B] = argmax(P_seq[B])

3. KALKULASI SKOR TRIAGE & ROUTING KURATOR:
     Untuk setiap burst B:
       w_bar_B = mean_{t in T_B}(w_fuzzy[t])
       # Skor prioritas review (semakin tinggi s_B, semakin wajib dicek manusia)
       s_B = 100.0 * (1.0 - w_bar_B)
       
       IF s_B >= 65.0:
         status[B] = "CRITICAL_REVIEW"   # Ambigu / konflik DL vs XGB tinggi
       ELSE IF s_B >= 30.0:
         status[B] = "STANDARD_REVIEW"   # Keyakinan menengah
       ELSE:
         status[B] = "AUTO_ACCEPT"       # Lolos otomatis

4. RETURN (y_pred_seq, P_seq), (s_B, status)
```

---

## 5. Struktur Direktori Implementasi Kode

```text
fp-kk-fuzzy-ensemble/
├── data/
│   ├── val_predictions.parquet      # Output DL & XGBoost pada split Val (10%)
│   └── test_predictions.parquet     # Output DL & XGBoost pada split Test (15%)
├── src/
│   ├── features.py                  # Ekstraksi x1, x2, x3, target Y_i, & min-max scaler (fit Val)
│   ├── tsk_base.py                  # Gaussian MF, 27-rule firing strength, & Ridge Least Squares
│   ├── tsk_bagging.py               # Implementasi Algorithm 2 (Bootstrap MF & Sub-rules)
│   ├── tsk_adaboost.py              # Implementasi Algorithm 3 (AdaBoost.R2 Rule Aggregation)
│   ├── downstream.py                # Implementasi Algorithm 4 (Burst Pooling & Triage)
│   └── evaluate.py                  # Kalkulasi RMSE, MAE, Macro-F1, ECE, & Error Capture Rate
├── notebooks/
│   └── 01_experiment_comparison.ipynb  # Eksekusi eksperimen, tabel perbandingan, & plot star rules
└── outputs/
    ├── comparison_metrics.csv       # Tabel hasil Baseline vs TSK Standar vs Bagging vs AdaBoost
    └── star_rules_ranking.csv       # Peringkat voting strength aturan dari TSK + AdaBoost
```