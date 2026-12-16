# Pengenalan Satwa Baikal pada Kamera Jebak *Long-Tail*

Pipeline *end-to-end* untuk pengenalan 8 kelas satwa pada subset **Baikal** dari dataset **PACTraD** ([Zenodo record 20475463](https://zenodo.org/records/20475463)): tujuh kelas mamalia (`wolf`, `lynx`, `badger`, `hare`, `boar`, `bear`, `deer`) serta satu kelas latar belakang (`no_animals`).

![Alur Pipeline Utama](docs/diagrams/flowchart_master.svg)

## Masalah Data yang Ditangani

1. **Tanpa metadata kamera dan timestamp** — berkas anotasi (`dataset.json`, 116.973 citra) tidak memuat `camera_id` maupun `sequence_id`, sehingga split acak berisiko membocorkan *burst* dan latar kamera antar-partisi.
2. **Anomali deteksi pada kelas ekor** — 92,7% citra `hare` dan 49,7% citra `badger` tidak memiliki *bounding box* anotasi awal, sehingga penyaringan berbasis detektor (*detector-first*) akan membuang kelas minoritas.
3. **Ketimpangan kelas dan panjang *burst* ekstrem** — rasio kelas terbanyak terhadap tersedikit mencapai 413,2:1 pada anotasi mentah (`deer` 73,12% dengan rata-rata 42,9 frame/*burst*).

## Ringkasan Pipeline

| Tahap | Modul | Peran Utama |
|---|---|---|
| **Stage 0** | `src/stage0/` | Rekonstruksi `burst_group_id`, klasterisasi proksi lokasi (`camera_cluster_id` via pHash DCT + *complete linkage*), split *group-stratified* / *location-disjoint*, filter *rescue*, dan *water-filling pruning* pada `train` (25.191 citra akhir: 15.933 `train`, 3.678 `val`, 5.580 `test`). |
| **Stage 1 & Preprocess** | `src/data/`, `src/preprocess/` | *Dual-path routing* dengan `MDV6-yolov10-e` (`conf >= 0,15`): **Path A** (crop kotak dominan + margin 18%) dan **Path B** (*full-frame* dengan pemangkasan 10% strip bawah), letterbox `384×384`, serta ekstraksi 10 fitur kualitas ROI. |
| **Stage 2** | `src/stage2/` | Pelatihan *ensemble* heterogen: **M1** (XGBoost pada PCA-128 *frozen embedding* DINOv2-Base + 10 fitur tabular), **M2a** (`ConvNeXt-V2-Tiny`, *Logit Adjustment* $\tau=0{,}75$), dan **M2b** (`DINOv2-Base`, *Logit Adjustment* $\tau=0{,}75$). |
| **Stage 3** | `src/stage3/` | Kalibrasi suhu per backbone DL (`T_a = 1,9453`, `T_b = 2,0782`) dan agregasi *burst* (*simple average*). |
| **Reliabilitas Fuzzy** | `src/kk/` | Sistem TSK *first-order* + AdaBoost.R2 (18 dari 27 aturan terpilih) menggunakan margin DL, margin XGBoost, dan *cosine similarity* untuk fusi adaptif, pembobotan frame, dan skor *triage* kurator (ambang `30` / `65`). |

## Hasil Utama (Test Split: 794 Burst / 5.580 Frame)

- **Agregasi Burst (Stage 3):** Macro-F1 naik dari **0,8845** (level frame) menjadi **0,9544** (level *burst*, `Rare_Macro_Recall` **0,9907**).
- **Pipeline Reliabilitas Fuzzy (TSK + AdaBoost.R2):**
  - Macro-F1 *burst* **0,9591** (`Rare_Class_Recall` **1,0000**), dengan fusi adaptif berbasis margin menurunkan ECE dari **0,0183** menjadi **0,0093** (*uniform*) / **0,0122** (*fuzzy* TSK, Brier **0,0308**).
  - **Triage kurator:** menandai **38 dari 794 burst (4,79%)** dan menangkap **9 dari 15 error** (*error rate* kategori kritis **40,0%** dibanding **0,79%** pada kategori lolos otomatis).

Evaluasi perbandingan tersedia di [docs/laporan_perbandingan_kk_vs_stage3.md](docs/laporan_perbandingan_kk_vs_stage3.md), dokumentasi klastering di [docs/stage0_camera_clustering.md](docs/stage0_camera_clustering.md), dan naskah laporan di [laporan/main.typ](laporan/main.typ).

## Struktur Repositori

```text
├── configs/        # Konfigurasi preprocessing & pemodelan Stage 2 (YAML)
├── src/            # Kode pipeline (stage0, data, preprocess, stage2, stage3, kk)
├── script/         # Notebook eksekusi per tahap (Colab & lokal)
├── tests/          # Unit test untuk schema, stage0, preprocess, stage2
├── docs/           # Dokumentasi teknis, diagram alur (diagrams/), grafik (figures/), & arsip (archive/)
├── outputs/        # Metrik evaluasi, tabel perbandingan, dan artefak handoff Stage 3
└── laporan/        # Naskah laporan akhir (Typst)
```

## Setup & Pengujian

Gunakan `uv` untuk lingkungan Python (`>= 3.10`):

```bash
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

Untuk pelatihan/inferensi model Stage 2 (`M1`, `M2a`, `M2b`), pasang tambahan `torch`, `torchvision`, `timm>=1.0`, `xgboost>=2.0`, dan `scikit-learn>=1.4` sesuai lingkungan CPU/CUDA.

Jalankan unit test lokal:

```bash
pytest
```
