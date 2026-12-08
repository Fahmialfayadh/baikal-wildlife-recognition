# Log Progres Proyek: Baikal Wildlife Recognition

Catatan kronologis progres pengembangan pipeline, hasil tiap tahap, serta kesesuaiannya terhadap [architecture_plan v2.md](docs/architecture_plan%20v2.md) dan spesifikasi kurasi data pada [IMPORTANT.md](IMPORTANT.md). Anggota tim dapat menambahkan entri baru di bagian bawah sesuai format log yang sama.

---

## Ringkasan Status Pipeline

| Tahap | Deskripsi | Status | Output Utama |
| --- | --- | --- | --- |
| **Data Download & Recovery** | Unduh arsip Zenodo + pemulihan selektif (`DEER_MAX_PER_BURST = 12`), perbaikan `deer.tar` -> `deer_part00.tar`, chunk maks. `3,5 GiB` | **Selesai** | `available_images_in_tars.parquet`, `deer_part00.tar`, `<class>_recovered_XX.tar` |
| **Stage 1** | Kalibrasi `MDV6-yolov10-e` + *Hybrid Detection* (`0-det` rescue) resumable | **Selesai** | `stage1_sample_calibration.csv`, `stage1_hybrid_detections.parquet` (`35.923` citra aktif) |
| **Stage 0** | Rekonstruksi `camera_cluster_id` (pHash `complete` linkage) + Split `75/10/15` + Pruning GDP-CT `train`-only | **Selesai (Issue #9)** | `src/stage0/`, `script/stage0/build_manifest.ipynb`, `stage0/manifest_splits.parquet` (`25.191` `keep=True`) |
| **Preprocessing** | Materialisasi Dual-Path (`384x384` JPEG WebDataset shards) + fitur kualitas ROI | **Kode Siap** | `src/preprocess/`, `configs/preprocess_v1.yaml`, `script/preprocess/run_preprocess.ipynb` |
| **Stage 2** | *Unified Dual-Path Classifier* (`ConvNeXt-V2-Tiny` / `DINOv2-Base`) + *Frozen-Embedding XGBoost* | **Dalam Pengerjaan (Issue #7)** | Branch `stage2`, checkpoint model & logits Val/Test |
| **Stage 3 & Evaluasi** | *Temperature Scaling* + Ablasi *Sequence Aggregation* (Baseline vs Sugeno FIS) | **Belum** | Tabel metrik M0–M3b |

---

## Log Progres

### [Log #01] Akuisisi Dataset & Audit Awal
- **Waktu:** `2026-11-30 09:35 – 11:58 WIB`
- **Bagian:** Persiapan Data (`script/_download_gdrive/download_baikal_to_gdrive.ipynb`, `dataset/dataset.json`)
- **Dikerjakan:**
  - Mengaudit [dataset.json](dataset/dataset.json): `116.973` record (6 kolom, 0 duplikat `image_name`, seluruh `xyxy` sudah ternormalisasi `[0, 1]`), dengan tingkat `0-det` tinggi pada `hare` (`92,7%`) dan `badger` (`49,7%`), serta korelasi *burst* berurutan yang kuat (`99,87%` resolusi identik, mean IoU `0,9363`).
  - Memverifikasi 12 arsip Zenodo Record `20475463` (`40,01 GiB` terkompresi; `pt_05.zip` berformat RAR5) dan mengunduhkannya ke Google Drive sebagai **8 file `.tar` per class** + `metadata.csv` (memuat `5.449` `burst_group_id`).
- **Hasil:**
  - Total citra aktual yang tersimpan di arsip `.tar` GDrive: **`110.305` citra** (`6.668` citra tidak ada di arsip `.tar`, mayoritas `no_animals` `5.355` dan `hare` `706`).
- **Kesesuaian Plan:** Sesuai. Karena `dataset.json` tidak menyediakan `camera_id` dan `sequence_id`, ditambahkan **Stage 0** di `docs/architecture_plan.md` untuk rekonstruksi grup dan klaster lokasi sebelum *splitting*.

---

### [Log #02] Stage 1 — Kalibrasi Sampel & *Hybrid Detection* (`MDV6-yolov10-e`)
- **Waktu:** `2026-11-30 15:16 – 18:17 WIB`
- **Bagian:** Stage 1 (`script/stage1/stage1_megadetector.ipynb`, `script/stage1/inspect_stage1_samples.ipynb`)
- **Dikerjakan:**
  - Menggunakan `sparrow-engine-gpu` (`MDV6-yolov10-e`) sebagai pengganti resmi `PytorchWildlife`.
  - Uji kalibrasi pada **467 sampel terstratifikasi** ([stage1_sample_calibration.csv](stage1_sample_calibration.csv), `threshold = 0.05`) untuk membandingkan $\tau_{\text{det}} \in \{0{,}10, 0{,}15, 0{,}20\}$ terhadap deteksi bawaan `dataset.json`.
  - Menjalankan **Strategi *Hybrid* Stage 1**: mempertahankan `98.481` citra `>=1-det` bawaan `dataset.json` dan menjalankan `MDV6-yolov10-e` khusus pada subset `0-det`, dilanjutkan inspeksi visual bounding box pada `wolf`.
- **Hasil:**
  - **Kalibrasi Sampel (467 citra):** pada `@0,20`, `MDV6-yolov10-e` menurunkan deteksi `hare` (`24,7% -> 12,4%`), tetapi pada subset `0-det` menyelamatkan `wolf` (`3/4` di `@0,20`) dan `badger` (`11/75` di `@0,15`).
  - **Output *Hybrid Stage 1* (`stage1_hybrid_detections.parquet`, total `110.305` citra):**

| Class | Total Tersedia | `orig_PathA_%` | `hybrid@0.10_%` | `hybrid@0.15_%` | `hybrid@0.20_%` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `badger` | 740 | 59,59% | 64,46% | 63,51% | 62,70% |
| `bear` | 7.171 | 99,79% | 99,92% | 99,90% | 99,89% |
| `boar` | 2.234 | 98,84% | 100,00% | 99,91% | 99,82% |
| `deer` | 85.083 | 99,98% | 99,99% | 99,99% | 99,99% |
| `hare` | 1.466 | 10,85% | 14,94% | 13,78% | 12,69% |
| `lynx` | 400 | 99,25% | 99,50% | 99,50% | 99,50% |
| `no_animals` | 13.006 | 22,20% | 41,01% | 38,17% | 36,08% |
| `wolf` | 205 | 93,17% | 100,00% | 99,02% | 97,56% |

  - **Inspeksi Visual (`wolf` malam IR):** serigala asli terdeteksi di `conf = 0,41–0,44`, sedangkan `conf = 0,19–0,21` pada beberapa frame merupakan *false positive* vegetasi terang IR di tepi frame.
- **Kesesuaian Plan:** Masih sesuai [architecture_plan.md](docs/architecture_plan.md) dengan dua penyesuaian yang sudah didokumentasikan: (1) Stage 1 memakai rute *hybrid* (`0-det` saja pada `@0,15`), dan (2) saat training **Stage 2A** nanti, crop satwa hasil *rescue* `MDV6` perlu disaring `conf >= 0,30` sementara `no_animals` tetap memakai `>= 0,15` sebagai *hard negatives*.
- **Langkah Berikutnya:** Lanjut ke **Stage 0** (`camera_cluster_id` + Split 75 / 10 / 15) menggunakan `110.305` citra yang tersedia pada `stage1_hybrid_detections.parquet`.

---

### [Log #03] Pemulihan Selektif Dataset, Konsolidasi Stage 1, & Pipeline Preprocessing
- **Waktu:** `2026-12-05 – 2026-12-07`
- **Bagian:** Recovery, Stage 1, & Preprocessing (`script/_download_gdrive/recover_missing_and_stage1.ipynb`, `script/stage1/stage1_megadetector.ipynb`, `script/stage1/inspect_stage1_samples.ipynb`, `src/common/`, `src/data/`, `src/preprocess/`, `configs/preprocess_v1.yaml`)
- **Dikerjakan:**
  - Memperbaiki arsip `deer.tar` terpotong `[EOF]` menjadi `deer_part00.tar` (`3.246` citra utuh) dan menyinkronkan indeks lokasi aktual pada `available_images_in_tars.parquet`.
  - Menjalankan pemulihan selektif berbasis *HTTP Range Central Directory* (`DEER_MAX_PER_BURST = 12`, 100% untuk 7 kelas non-`deer`, packing chunk maks. `3,5 GiB` ke `<class>_recovered_XX.tar`) serta mengonsolidasikan *checkpointed Stage 1 resume* (`BATCH_SIZE = 500`) ke `script/stage1/stage1_megadetector.ipynb` §7.
  - Memperbarui `script/stage1/inspect_stage1_samples.ipynb` agar membaca `actual_tar` dari `available_images_in_tars.parquet` dan mencocokkan anggota arsip berdasarkan `image_name`.
  - Membangun pipeline materialisasi preprocessing WebDataset (`384x384` RGB letterbox, JPEG q92, sharding deterministik `crc32`, ekstraksi fitur kualitas/geometri ROI, QC otomatis, serta 47 unit test).
- **Hasil:**
  - Populasi aktif siap Stage 0 pada `stage1_hybrid_detections.parquet`: **`34.440` citra** — 100% untuk 6 kelas satwa non-`deer` (`badger` `877`, `bear` `7.177`, `boar` `2.249`, `hare` `2.172`, `lynx` `402`, `wolf` `207`), `9.333` `deer` (mencakup 100% seluruh `1.994` burst), dan `12.023` `no_animals` (sisa `6.338` `0-det` sengaja dihentikan agar terbebas dari batas kuota GPU tanpa *train-serve skew*).
  - Pipeline preprocessing lulus seluruh unit test (`pytest`), siap dijalankan segera setelah `stage0/manifest_splits.parquet` final tersedia.
- **Kesesuaian Plan:** Selaras dengan [architecture_plan v2.md](docs/architecture_plan%20v2.md); rincian teknis dan implikasi kurasi dicatat pada [IMPORTANT.md](IMPORTANT.md).

---

### [Log #04] Implementasi Awal Stage 0 & Audit Split / Pruning
- **Waktu:** `2026-12-07`
- **Bagian:** Stage 0 (`src/stage0/cluster.py`, `src/stage0/manifest.py`, `src/stage0/run.py`, `script/stage0/build_manifest.ipynb`, `tests/test_stage0.py`)
- **Dikerjakan:**
  - Membangun pipeline Stage 0 end-to-end: *join* 3 sumber input, ekstraksi thumbnail latar belakang ter-masking (`32x32` grayscale + 64-bit pHash DCT, resumable `.npz` cache per tar), *hierarchical clustering* per resolusi, *group-based split* `75/10/15`, pruning khusus `train`, serta unit test (`52` test lulus total di repositori).
  - Melakukan audit kuantitatif atas hasil eksekusi awal pada `34.440` citra (`4.958` burst, `444` klaster kamera).
- **Hasil & Temuan Audit:**
  - Kontrak `validate_manifest`, nol *burst leakage*, nol overlap `camera_cluster_id` antara `train` dan `val`, serta distribusi `test` (`5.434` citra) sudah berjalan sesuai spesifikasi.
  - Ditemukan dua isu yang perlu diperbaiki sebelum materialisasi preprocessing (tercatat pada **Issue #9**):
    1. *Flat cap* `bear: 20` memotong `bear` di `train` dari `5.052 -> 334` karena `bear` hanya memiliki `77` burst dengan 3 mega-burst besar (`1.956`, `1.138`, `1.072`).
    2. Veto keras `val_class_cap = 0.15` pada `split_groups()` menyebabkan kelas langka kosong/ekstrem di `val` (`wolf = 0`, `lynx = 1`, `hare = 23`, `badger = 36`).
- **Langkah Berikutnya:**
  - Menyelesaikan **Issue #9** (mengadopsi *Two-Stage Water-Filling* adaptasi GDP-CT — Sha et al., 2026 — dengan `R_prune = 40%` serta memperbaiki *greedy scored selection* untuk `val`), menjalankan ulang `build_manifest.ipynb`, lalu mengeksekusi materialisasi preprocessing (`script/preprocess/run_preprocess.ipynb`) dan melanjutkan **Stage 2** (**Issue #7**).

---

### [Log #05] Perbaikan Stage 0 (Issue #9: GDP-CT Water-Filling & Greedy Val Split)
- **Waktu:** `2026-12-08`
- **Bagian:** Stage 0 (`src/stage0/manifest.py`, `src/stage0/cluster.py`, `src/stage0/run.py`, `script/stage0/build_manifest.ipynb`, `tests/test_stage0.py`, `docs/flowchart_data_to_aug.svg`)
- **Dikerjakan:**
  - Mengganti *flat burst cap* manual (`bear: 20`, `deer: 4`) dengan `water_fill_keep()` dan 2-stage GDP-CT pruning (`R_prune = 0,40`) di `src/stage0/manifest.py`: Step 1 kuota kelas ($\tau_C$), Step 2 kuota burst ($\tau_P^c$) dengan prioritas 100% `Path_A` pada `no_animals`, Step 3 `_spread_top()`.
  - Memperbaiki `split_groups()` menggunakan *greedy scored selection* per `camera_cluster_id` (`val_class_cap = 0,35`, fallback `0,50` bila `< 2` frame, serta penjaga sisa klaster/burst untuk `train + test`) dan menambahkan validasi kelengkapan kelas di `finalize()`.
  - Menambahkan opsi `method` linkage (`"average"` / `"complete"`) di `cluster_hashes()` & `run()`, logging transparansi jumlah per tahap, serta tabel audit waterfall & diagnostik klaster per kelas di `script/stage0/build_manifest.ipynb`.
  - Menambahkan 5 unit test baru (heavy-tailed `bear`, klaster multi-kelas/besar `wolf` & `hare`, `complete` linkage, validasi `finalize()`) dan flowchart alur data terbaru di `docs/flowchart_data_to_aug.svg`.
- **Hasil:**
  - Verifikasi lokal: **`59` unit test lulus (`pytest -v`)** dan `build_manifest.ipynb` lulus `ipynb_validate`.
  - **Iterasi Audit & Finalisasi di Colab (`35.923` citra aktif, `5.327` burst):**
    - Audit awal menemukan 2 celah (`no_animals` `Path_B = 0` di `train`, serta *chaining* `"average"` linkage yang menggabungkan `98,6%` `wolf` dan `98,9%` `hare` ke 1 klaster).
    - Setelah perbaikan `NO_ANIMALS_PATH_A_SHARE = 0.60`, bobot `_val_score` (`min_val_frac = 0,05`), dan **`THRESHOLD = 0,10` + `LINKAGE_METHOD = "complete"`**, seluruh DoD Issue #9 lulus:
      - `ManifestReport(rows=35.923, kept=25.191)` | `0` *burst leakage* | `0` overlap `camera_cluster_id` antara `train` dan `val`.
      - **`val` (utuh, `3.678` / `10,2%`):** `wolf 35` (`16,9%`), `lynx 51` (`12,7%`), `badger 88` (`10,0%`), `hare 217` (`10,0%`), `boar 226` (`10,0%`), `bear 718` (`10,0%`), `deer 984` (`10,5%`), `no_animals 1.359` (`10,1%`).
      - **`test` (utuh, `5.580` / `15,5%`):** seluruh 8 kelas di `15,0%–18,2%`.
      - **`train` (`26.665` raw → `−110` `drop_rescue` → `−10.622` `drop_gdpct` → `15.933` kept):** 5 kelas ekor `drop_gdpct = 0`, mayoritas seimbang (`bear 3.875`, `deer 3.875`, `no_animals 3.876` dengan `60% Path_A / 40% Path_B`), rasio max/min `73,3x -> 30,5x`.
    - Tabel lengkap per kelas & spesifikasi final disinkronkan di acuan tunggal [IMPORTANT.md](IMPORTANT.md) (§4) dan [docs/flowchart_data_to_aug.svg](docs/flowchart_data_to_aug.svg).
- **Kesesuaian Plan:** Selaras penuh dengan [IMPORTANT.md](IMPORTANT.md), [docs/architecture_plan v2.md](docs/architecture_plan%20v2.md), dan seluruh DoD Issue #9.
- **Langkah Berikutnya:**
  - Jalankan `script/preprocess/run_preprocess.ipynb` di Colab di atas `stage0/manifest_splits.parquet` final (`25.191` citra `keep=True`) untuk menghasilkan WebDataset shards `384×384` + `index.parquet` (sekaligus audit proporsi RGB vs IR dari kolom `is_ir_grayscale`), lalu lanjut ke training **Stage 2** (**Issue #7**).

---

## Template Log Tahap Berikutnya (Untuk Tim)

```markdown
### [Log #0X] Nama Stage / Eksperimen
- **Waktu:** `YYYY-MM-DD HH:MM – HH:MM WIB`
- **Bagian:** Mis. Stage 0 / Stage 2A / Stage 3 (`script/...`)
- **Dikerjakan:**
  - ...
- **Hasil:**
  - ...
- **Kesesuaian Plan:** ...
- **Langkah Berikutnya:** ...
```
