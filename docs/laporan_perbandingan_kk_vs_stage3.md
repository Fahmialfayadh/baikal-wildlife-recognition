# Laporan Perbandingan: Simple Average vs Fuzzy TSK Aggregation

Perbandingan pipeline Stage 3 (Datmin — simple average / uniform weighting) dengan pipeline KK (Kecerdasan Komputasional — TSK fuzzy rule aggregation) pada **test split yang sama** (794 burst, 5.580 frame).

---

## Ringkasan

1. **Klasifikasi sudah jenuh.** Macro-F1 (0.9591) dan Rare-Class Recall (1.0000) **identik** di keempat varian KK — baseline simple average maupun ketiga varian TSK. Fuzzy tidak mengubah satu pun keputusan kelas.
2. **Satu-satunya keuntungan fuzzy ada di kalibrasi.** TSK + AdaBoost.R2 menurunkan **ECE 0.0183 → 0.0122 (−33.3%)** dan **Brier 0.0338 → 0.0308 (−8.9%)** dibanding simple average. Pemilihan champion memakai ECE sebagai tie-breaker karena Macro-F1 seri.
3. **Flag triage menangkap error tanpa mengungguli baseline.** Pada threshold 30/65 semua varian KK menangkap **9/15 error (60%)**; champion TSK + AdaBoost.R2 meninjau 38 burst (4,8%). Pada budget tetap 25%, ECR tetap **0.8667** di semua varian. Rincian per-status, per-varian, dan simulasi threshold ada di §4.
4. **Stage 3 vs KK berbeda tipis karena strategi fusi frame, bukan karena fuzzy.** Stage 3 merata-ratakan 3 model (DL1+DL2+XGB) dengan bobot seragam; KK memakai fusi dinamis DL/XGB berbasis margin (`gamma_t`) sebelum pooling. Selisih Macro-F1 0.9544 vs 0.9591 berasal dari sini.

---

## 1. Metode dan data

Perbandingan memakai test split yang sama untuk Stage 3 dan KK (794 burst, 5.580 frame); model TSK dilatih pada split val (557 burst, 3.678 frame). ECE dihitung dengan 10 bin lebar-sama dan Brier sebagai skor multiclass, dengan definisi yang sama untuk semua pipeline.

Komposisi test split (level burst; frame memakai label burst-nya):

| Kelas | Burst | Frame |
|---|---|---|
| badger | 27 | 160 |
| bear | 29 | 1.224 |
| boar | 195 | 337 |
| deer | 281 | 1.400 |
| hare | 4 | 331 |
| lynx | 12 | 61 |
| no_animals | 242 | 2.033 |
| wolf | 4 | 34 |

Median jumlah frame per burst adalah 1: 434 burst (54,7%) berisi satu frame dan hanya memegang 7,8% frame, sedangkan burst terbesar berisi 522 frame (`no_animals_b02324`). Konsekuensinya, agregasi per burst hanya benar-benar bekerja pada 360 burst multi-frame, dan dua kelas langka (`hare`, `wolf`) masing-masing hanya punya 4 burst uji.

---

## 2. Tabel perbandingan — dalam harness KK (apple-to-apple)

Keempat varian memakai dataset, fitur, split, dan pipeline downstream yang sama; hanya pembobotan burst yang berbeda.

| Metode | Macro-F1 | Rare Recall | ECE ↓ | Brier ↓ |
| --- | --- | --- | --- | --- |
| 0. Non-Fuzzy Baseline (Uniform Avg) | 0.9591 | 1.0000 | 0.0183 | 0.0338 |
| 1. TSK Standar (Summation) | 0.9591 | 1.0000 | 0.0128 | 0.0315 |
| 2. TSK + Bagging Aggregation | 0.9591 | 1.0000 | 0.0128 | 0.0315 |
| 3. TSK + AdaBoost.R2 Aggregation ★ | 0.9591 | 1.0000 | **0.0122** | **0.0308** |

★ = champion terpilih.

Kompleksitas model: TSK Standar dan TSK + Bagging memakai 27 aturan; TSK + AdaBoost.R2 memilih 18 dari 27 aturan.

Signifikansi perbaikan kalibrasi diuji dengan paired bootstrap (1.000× resample burst, seed 0; selisih AdaBoost − baseline): ΔECE = −0.0061 dengan 95% CI [−0.0119, −0.0003] dan ΔBrier = −0.0031 dengan 95% CI [−0.0055, −0.0006]. Kedua interval tidak melewati nol (ECE tipis di batas), jadi penurunan ECE/Brier bukan sekadar artefak resample.

**Gambar 1 — Kalibrasi keempat varian KK (ECE dan Brier; lebih rendah lebih baik).**

![Kalibrasi KK](figures/fig1_kk_calibration.png)

Per-class F1 pada test split (KK champion vs Stage 3 final; support per kelas ada di §1), berikut confusion matrix champion:

**Gambar 2 — Confusion matrix KK champion (% per kelas sebenarnya).**

![Confusion matrix KK champion](figures/fig2_confusion_matrix_kk.png)

**Gambar 3 — Per-class F1: KK champion vs Stage 3 final.**

![Per-class F1](figures/fig3_per_class_f1.png)

Perbedaan per kelas kecil dan tersebar dua arah (KK lebih tinggi di badger/bear/boar, Stage 3 lebih tinggi tipis di deer/no_animals), konsisten dengan selisih strategi fusi di §3 — bukan efek fuzzy, karena keempat varian KK menghasilkan prediksi identik. `hare` dan `wolf` sama-sama F1 0.8889 dengan support hanya 4 burst, jadi satu burst setara 25 poin recall kelas tersebut.

---

## 3. Lintas pipeline: Stage 3 vs KK

| Pipeline | Macro-F1 | Rare Recall | ECE ↓ | Brier ↓ |
| --- | --- | --- | --- | --- |
| Stage 3 — Burst Simple Avg (final Datmin) | 0.9544 | 0.9907 | 0.0190\* | 0.0361 |
| KK — Non-Fuzzy Baseline (Uniform Avg) | 0.9591 | 1.0000 | 0.0183 | 0.0338 |
| KK — TSK + AdaBoost.R2 | 0.9591 | 1.0000 | **0.0122** | **0.0308** |

\* ECE Stage 3 memakai definisi yang sama (10 bin). Accuracy Stage 3 = 0.9798; accuracy KK champion = 0.9811 (15 error dari 794 burst).

Perbedaan baseline KK dan Stage 3 final terletak pada titik perata-ratanya:

- **Stage 3:** `p_frame = mean(p_dl1, p_dl2, p_xgb)` → `p_burst = mean_t(p_frame)`. Bobot ketiga model selalu 1/3.
- **KK:** `p_fused = gamma_t · p_dl + (1 − gamma_t) · p_xgb` dengan `gamma_t = margin_dl / (margin_dl + margin_xgb)` → `p_burst = Σ w_t · p_fused,t / Σ w_t`, `w_t = 1` untuk baseline.

Jadi selisih 0.47 poin Macro-F1 adalah efek **fusi dinamis per frame**, bukan efek fuzzy. Efek fuzzy murni adalah baris 2 → baris 3 pada tabel di atas: hanya ECE dan Brier yang bergerak.

---

## 4. Triage, threshold, dan stress test

Konteks agregasi (ablation Stage 3, hanya kontras levelnya):

| Varian Stage 3 | Level | Accuracy | Macro-F1 | Rare Recall | Brier |
| --- | --- | --- | --- | --- | --- |
| Frame Simple Avg (All Models) | Frame | 0.8833 | 0.8845 | 0.9850 | 0.2256 |
| **Burst Simple Avg (Stage 3 Final)** | Burst | **0.9798** | **0.9544** | **0.9907** | **0.0361** |

Agregasi frame → burst menaikkan Macro-F1 sebesar 6,99 poin (0.8845 → 0.9544); di atas titik tersebut simple average dan fuzzy TSK sama-sama mencapai plafon test split.

### Kualitas flag triage

Pada threshold 30/65, keempat varian KK menangkap 9 dari 15 error (60%) dengan beban review 3,5–5,7%, tanpa mengubah prediksi kelas. Metrik flag dihitung pada test split; split val digunakan untuk melatih TSK.

Status triage champion (TSK + AdaBoost.R2) beserta error aktualnya:

| Status | Burst | Error | Error rate |
|---|---|---|---|
| AUTO_ACCEPT | 756 | 6 | 0,8% |
| STANDARD_REVIEW | 28 | 5 | 17,9% |
| CRITICAL_REVIEW | 10 | 4 | 40,0% |

CRITICAL saja menangkap 4/15 error (26,7%) hanya dengan 10 review; menambah STANDARD menaikkan total menjadi 60% dengan precision antrian gabungan 9/38 = 23,7%. Base rate error adalah 15/794 = 1,9%, jadi antrian ter-flag memperkaya error sekitar 12,5× dan bucket CRITICAL sekitar 21×. Dengan base rate 1,9%, precision antrian 23,7% berarti enrichment sekitar 12,5×; secara absolut, 76% burst ter-flag pada champion tetap benar.

Perbandingan flag pada threshold 30/65 yang sama, semua varian KK:

| Metode | Ditinjau | Tertangkap | Precision | Burden | Error-AUC* | PR-AUC* | STANDARD (error/burst) | CRITICAL (error/burst) |
|---|---|---|---|---|---|---|---|---|
| 0. Non-Fuzzy Baseline (Uniform Avg) | 28 | 9/15 | 0.3214 | 3,5% | 0.9065 | 0.2500 | 9/28 | 0/0 |
| 1. TSK Standar (Summation) | 45 | 9/15 | 0.2000 | 5,7% | 0.9023 | 0.2868 | 5/35 | 4/10 |
| 2. TSK + Bagging Aggregation | 44 | 9/15 | 0.2045 | 5,5% | 0.9039 | 0.3165 | 6/35 | 3/9 |
| 3. TSK + AdaBoost.R2 Aggregation ★ | 38 | 9/15 | 0.2368 | 4,8% | 0.8778 | 0.2651 | 5/28 | 4/10 |

\* Dihitung dari `triage_score` varian tersebut sebagai skor pendeteksi error. Jika ranking memakai `1 − confidence` dari varian yang sama, Error-AUC keempat varian berada di 0.9074–0.9111 — juga tidak ada varian yang menang. Baseline tidak memiliki bucket CRITICAL karena skor triagenya maksimum 52,5 (< 65); enam error yang lolos ke AUTO_ACCEPT berjumlah sama di semua varian (rate 0,78–0,80%).

Hubungan skor triage dengan confidence: untuk baseline, skor triage nyaris identik dengan confidence-threshold — secara konstruksi ia adalah `100 × (1 − rata-rata max-probability frame)`, yang monoton terhadap confidence burst pada 54,7% burst ber-frame tunggal (Spearman 0.9990). Untuk varian fuzzy, skor memakai rata-rata reliabilitas terprediksi per frame — fungsi dari margin DL, margin XGBoost, dan kesepakatan DL–XGBoost (`cosine`) — sehingga hubungannya dengan confidence hanya kuat, tidak sempurna (Spearman: Standar 0.9915, Bagging 0.9927, AdaBoost 0.9273). Praktisnya ada burst yang terpisah oleh kedua sinyal: `lynx_b00038` berstatus CRITICAL (skor 73,3) dengan confidence 0.871, sedangkan `deer_b00745` berstatus AUTO_ACCEPT (skor 7,8) dengan confidence 0.501. Perbedaan ini tidak diterjemahkan menjadi deteksi yang lebih baik di test split: ranking `1 − confidence` champion memiliki Error-AUC lebih tinggi (0.9111 vs 0.8778), dan threshold confidence sederhana (`conf ≤ 0.8`, 24 burst ditinjau) menangkap 9 error yang sama dengan precision lebih tinggi daripada flag fuzzy pada threshold 30/65 (38 burst). Perbedaan skor fuzzy dengan confidence-threshold dengan demikian bersifat semantik — skor reliabilitas per frame yang dapat diaudit — bukan empiris.

Simulasi oracle per-bucket (burst ter-flag yang salah diasumsikan dikoreksi reviewer sempurna ke kelas seharusnya): Macro-F1 champion naik 0.9591 → 0.9611 jika hanya CRITICAL yang dikoreksi (4 error), 0.9637 jika hanya STANDARD (5 error), dan 0.9657 jika keduanya (9 error; 6 error sisanya tidak pernah masuk antrian review). Pola yang sama berlaku untuk semua varian (koreksi semua burst ter-flag menghasilkan 0.9657 untuk semua). Angka ini langit-langit dengan asumsi reviewer sempurna, bukan hasil operasional yang diharapkan.

**Gambar 4 — Kurva threshold semua varian KK: error tertangkap terhadap burst ditinjau (Stage 3 ditampilkan sebagai referensi ranking `1 − confidence`, karena pipeline Stage 3 tidak memiliki flag triage).**

![Kurva threshold triage semua varian](figures/fig4_triage_risk_coverage.png)

Sumbu-x dibatasi 0–200 burst (budget 25%); pada budget tersebut semua varian KK mencapai 13/15 error (86,7%). Titik pada kurva champion menandai operating point threshold 30/65 saat ini (38 ditinjau, 60% tertangkap). Persentase Stage 3 memakai denominator 16 error, varian KK memakai 15 error.

**Gambar 5 — Error rate per status triage champion (label di bawah sumbu-x: burst/error).**

![Error rate per status triage](figures/fig5_triage_bucket_error_rate.png)

#### Simulasi: threshold dapat digeser tanpa menjalankan ulang pipeline

Threshold hanya cutoff pada distribusi skor: burst ter-flag jika `triage_score >= threshold bawah` (STANDARD) dan berstatus CRITICAL jika `>= 65`. Sensitivitasnya untuk skor champion (threshold CRITICAL tetap 65):

| Threshold bawah | Ditinjau | Tertangkap | Catch | Precision | Burden |
|---|---|---|---|---|---|
| 26 | 41 | 10/15 | 66,7% | 0.244 | 5,2% |
| **30 (saat ini)** | **38** | **9/15** | **60,0%** | **0.237** | **4,8%** |
| 40 | 31 | 9/15 | 60,0% | 0.290 | 3,9% |
| 45 | 26 | 8/15 | 53,3% | 0.308 | 3,3% |
| 50 | 21 | 7/15 | 46,7% | 0.333 | 2,6% |
| 60 | 13 | 5/15 | 33,3% | 0.385 | 1,6% |

Menaikkan threshold bawah menghemat review dan menaikkan precision, tetapi mengorbankan error yang tertangkap; menurunkannya ke 26 menambah 1 error dengan 3 review tambahan. Mengubah hanya threshold CRITICAL (threshold bawah tetap 30) tidak mengubah total yang tertangkap — ia hanya membagi ulang 38 burst yang sama: CRITICAL ≥60 berisi 5/13 error (38,5%) dan STANDARD 4/25 (16,0%); ≥65 (saat ini) berisi 4/10 (40,0%) dan 5/28 (17,9%); ≥70 berisi 4/8 (50,0%) dan 5/30 (16,7%). Sweep ini dihitung di test split untuk menunjukkan tradeoff-nya; threshold operasional final harus dipilih di split val, bukan di test.

#### Stress test: degradasi DL di level probabilitas

Stress test berikut menguji sensitivitas terhadap degradasi DL di level probabilitas. Protokolnya di level probabilitas — *bukan* degradasi gambar: pada fraksi frame terpilih (subset acak bersarang, seed 7), probabilitas DL diganti `0.15·p_dl + 0.85·uniform` (margin DL runtuh, mensimulasikan frame yang tidak informatif dari sisi DL), sedangkan probabilitas XGBoost tidak diubah. Fitur, fusi per frame, dan bobot fuzzy dihitung ulang dari probabilitas terkorupsi memakai model yang sama.

| Frame korup | Baseline: Macro-F1 / ECE / Brier | AdaBoost: Macro-F1 / ECE / Brier | Error (semua varian) |
|---|---|---|---|
| 0% | 0.9591 / 0.0183 / 0.0338 | 0.9591 / 0.0122 / 0.0308 | 15 |
| 20% | 0.9565 / 0.0835 / 0.0569 | 0.9565 / 0.0269 / 0.0341 | 16 |
| 40% | 0.9565 / 0.1548 / 0.0850 | 0.9565 / 0.0459 / 0.0368 | 16 |
| 60% | 0.9575 / 0.2263 / 0.1149 | 0.9575 / 0.0641 / 0.0387 | 14 |

**Gambar 6 — ECE di bawah degradasi DL (semua varian memiliki Macro-F1 dan accuracy yang identik pada tiap level korup, sehingga kurva klasifikasinya saling tindih persis dan tidak digambarkan terpisah).**

![Stress test ECE](figures/fig6_stress_test_ece.png)

Klasifikasi hampir tidak bergerak: error hanya berubah 15 → 16 → 16 → 14 dan identik antar-varian pada tiap level, karena fusi `gamma` otomatis menggeser bobot ke XGBoost yang utuh ketika margin DL runtuh (penurunan ke 14 error pada 60% adalah efek samping satu burst yang kebetulan terbantu pergeseran itu). Kalibrasi baseline runtuh, sedangkan varian fuzzy tertahan: pada 60% frame korup ECE baseline mencapai 0.2263 (Brier 0.1149), sementara ketiga varian TSK berada di ECE 0.0577–0.0641 (Brier ±0.039). Jadi di bawah degradasi DL level probabilitas, pembobotan fuzzy melindungi *kualitas probabilitas*, bukan akurasi — sejalan dengan temuan utama laporan ini. Degradasi piksel nyata belum dievaluasi.

---

## 5. Kesimpulan

- **Untuk klasifikasi:** simple average sudah cukup. Fuzzy TSK tidak memberi keuntungan terukur (Macro-F1 dan Rare Recall sama persis sampai 4 desimal), sehingga kompleksitas 18–27 aturan fuzzy + ensemble tidak terbayar jika tujuannya hanya akurasi/F1.
- **Untuk kalibrasi & pelaporan keyakinan:** fuzzy TSK + AdaBoost.R2 layak dipakai — ECE turun sepertiga (0.0183 → 0.0122) dan Brier turun ~9%, dengan interval bootstrap berpasangan yang tidak melewati nol (§2). Keunggulan ini juga yang paling tahan di stress test: pada 60% frame terdegradasi, ECE baseline mencapai 0.2263 sedangkan varian fuzzy tertahan di 0.0577–0.0641, meski akurasi tidak berubah (§4). Ini relevan karena skor keyakinan dipakai untuk triage dan pelaporan kurator, bukan hanya untuk argmax.
- **Untuk triage:** flag berhasil menangkap 60% error dengan meninjau 3,5–5,7% burst (tergantung varian), tetapi ranking fuzzy tidak mengungguli baseline uniform (Error-AUC `triage_score` 0.8778–0.9065; ECR@25% tetap 0.8667 untuk semua). Perbedaan antar-varian pada threshold yang sama hanya beban review (28–45 burst) dan kemurnian bucket, bukan error yang tertangkap. Nilai fuzzy untuk triage adalah skor reliabilitas yang dapat diaudit, bukan deteksi error yang lebih baik; threshold 30/65 adalah cutoff operasional yang dapat digeser sepanjang kurva tradeoff di §4, dengan kalibrasi final di val.

Implikasinya, simple average memadai sebagai model produksi (hasil klasifikasi setara), sedangkan TSK + AdaBoost.R2 terbatas manfaatnya pada probabilitas yang dipakai untuk keputusan berbasis ambang (mis. pelaporan confidence ke kurator).

---

## 6. Keterbatasan

- Test set hanya 794 burst dengan **15 error**; perbedaan 1–2 prediksi bisa menggeser Macro-F1 beberapa poin. Semua varian KK kebetulan menghasilkan prediksi identik, jadi klaim "tidak berubah" kuat, tapi klaim "lebih baik" untuk F1 tidak bisa diuji di set ini.
- Rare-class recall 1.0000 di KK berarti tidak ada rare species yang terlewat, bukan berarti presisinya sempurna: `hare` dan `wolf` masing-masing hanya punya 4 sampel uji (F1 0.8889 di Stage 3).
- Angka berasal dari satu seed (`5054251004`) dan satu split terkunci. Bootstrap di §2 hanya menguji signifikansi delta ECE/Brier; tidak ada uji signifikansi klasifikasi karena prediksi antar-varian identik.
- ECE Stage 3 adalah hasil hitung ulang, bukan angka resmi dari pipeline Datmin — definisi binnya disamakan dengan KK agar bisa dibandingkan.
- Stress test di §4 beroperasi di level probabilitas (DL diratakan ke uniform), bukan degradasi piksel nyata; efek blur/noise gambar yang sebenarnya terhadap DL dan XGBoost belum diukur. Pemilihan frame korup dan bootstrap juga memakai satu seed masing-masing.
- Metrik flag triage di §4 berbasis 15 error yang sama; satu burst setara 6,7 poin ECR, sehingga perbedaan Error-AUC/PR-AUC antar-varian bersifat indikatif. Sweep threshold di §4 adalah simulasi cutoff pada skor test split untuk menunjukkan tradeoff, bukan prosedur pemilihan threshold final.

---
