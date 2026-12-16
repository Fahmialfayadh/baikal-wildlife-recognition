# Pengenalan Satwa Baikal pada Kamera Jebak *Long-Tail*

Repositori implementasi pengenalan 8 kelas satwa (`wolf`, `lynx`, `badger`, `hare`, `boar`, `bear`, `deer`, `no_animals`) pada subset **Baikal** dari benchmark kamera jebak **PACTraD** ([Zenodo 20475463](https://zenodo.org/records/20475463)).

![Alur Pipeline](docs/diagrams/flowchart_master.svg)

## Ringkasan Metode

1. **Kurasi Data & Anti-Leakage (`src/stage0/`)** — Rekonstruksi *burst* dari urutan frame, pengklasteran proksi lokasi berbasis pHash DCT 64-bit (*complete linkage*, ambang Hamming `0,10`), pembagian *location-disjoint* (`val`) dan *group-stratified* (`test`), filter *rescue* deteksi rendah, serta *water-filling pruning* pada data latih (`25.191` citra akhir: `15.933` latih, `3.678` validasi, `5.580` uji).
2. **Routing Dual-Path & Fitur (`src/data/`, `src/preprocess/`)** — Citra beranotasi atau lolos deteksi `MDV6-yolov10-e` (`conf >= 0,15`) masuk **Path A** (crop kotak dominan + margin `18%`), sisanya masuk **Path B** (*full-frame* dengan pemangkasan strip bawah `10%`). Seluruh input di-letterbox ke `384×384` disertai ekstraksi 10 fitur kualitas dan geometri ROI.
3. **Ensemble Heterogen (`src/stage2/`)** — Penggabungan dua model *deep learning* berarsitektur *unified dual-path* dengan *Logit Adjustment* (`τ = 0,75`)—**M2a** (`ConvNeXt-V2-Tiny`) dan **M2b** (`DINOv2-Base`)—bersama **M1** (XGBoost pada PCA-128 *frozen embedding* DINOv2-Base + 10 fitur tabular).
4. **Agregasi Burst & Reliabilitas Fuzzy (`src/stage3/`, `src/kk/`)** — Kalibrasi suhu per *backbone* (`T_a = 1,9453`, `T_b = 2,0782`) dilanjutkan perataan probabilitas per *burst* (*simple average*). Pada alur reliabilitas, sistem fuzzy **TSK *first-order* + AdaBoost.R2** (`18/27` aturan terpilih) memetakan margin prediksi dan kesepakatan model menjadi bobot keandalan frame, fusi adaptif, dan skor *triage* kurator (ambang `30` / `65`).

## Ringkasan Hasil Evaluasi

### Pemodelan Frame-Level (Stage 2)

| Model | Val Macro-F1 | Test Macro-F1 | Test Balanced Acc. | Test Tail Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| **M1** XGBoost (PCA-128 + Tabular) | 0,8133 | 0,8596 | 0,9078 | 0,7797 |
| **M2a** ConvNeXt-V2-Tiny | 0,8804 | **0,8751** | **0,9351** | **0,8200** |
| **M2b** DINOv2-Base | **0,9494** | 0,8540 | 0,9136 | 0,8135 |

### Agregasi Burst & Pipeline Reliabilitas (Test Split: 794 Burst / 5.580 Frame)

| Konfigurasi | Level | Macro-F1 | Rare Recall | ECE | Brier |
| --- | --- | ---: | ---: | ---: | ---: |
| Simple Average Ensemble | Frame | 0,8845 | 0,9850 | — | 0,2256 |
| **Stage 3 Simple Average** | Burst | 0,9544 | 0,9907 | 0,0190 | 0,0361 |
| Baseline Reliabilitas (0,5/0,5 + Uniform) | Burst | **0,9591** | **1,0000** | 0,0183 | 0,0338 |
| Fusi Adaptif (Margin-Weighted + Uniform) | Burst | **0,9591** | **1,0000** | **0,0093** | 0,0311 |
| **TSK + AdaBoost.R2** | Burst | **0,9591** | **1,0000** | 0,0122 | **0,0308** |

Pada ambang *triage* `30`/`65`, konfigurasi TSK + AdaBoost.R2 menandai **38 dari 794 *burst* (4,79%)** dan menangkap **9 dari 15 error** uji, dengan laju error kategori kritis **40,0%** dibandingkan **0,79%** pada kategori lolos otomatis.

## Struktur Repositori

```text
├── configs/        # Konfigurasi preprocessing dan Stage 2 (YAML)
├── src/            # Implementasi modul pipeline (stage0, data, preprocess, stage2, stage3, kk)
├── script/         # Notebook EDA dan eksekusi per tahap
├── tests/          # Unit test (schema, stage0, preprocess, stage2)
├── docs/           # Spesifikasi klastering, peta artefak, dan diagram pipeline
├── outputs/        # Tabel metrik evaluasi, grafik ringkasan, dan keluaran Stage 3 / TSK
└── laporan/        # Naskah laporan akhir (laporan/main.pdf)
```

## Instalasi & Pengujian

```bash
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
pytest
```

Pelatihan dan inferensi Stage 2 memerlukan dependensi tambahan `torch`, `torchvision`, `timm>=1.0`, `xgboost>=2.0`, dan `scikit-learn>=1.4` sesuai perangkat CPU/CUDA yang digunakan.

## Sumber Dataset

Samarin, A., et al. (2026). *PACTraD: Multi-Task Benchmark and Domain-Specific Attention Mechanism for Wildlife Classification, Detection, and Segmentation in Protected Area Camera Trap Data*. Zenodo record `20475463`.
