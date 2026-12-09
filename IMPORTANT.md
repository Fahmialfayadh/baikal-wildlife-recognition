# Dataset Curation, Split, & Pruning Specification

Acuan tunggal (*single source of truth*) alur data, parameter final Stage 0, dan distribusi akhir **`stage0/manifest_splits.parquet`** untuk proyek *Baikal Wildlife Recognition*.

---

## 1. Alur Data End-to-End & Hasil Final (`25.191` Citra)

![Alur Data: Akuisisi hingga Augmentasi Stage 2](docs/flowchart_data_to_aug.svg)

**Parameter final Stage 0:** `seed = 42` · `PER_GROUP = 3` · `THRESHOLD = 0.10` · `LINKAGE_METHOD = "complete"` · `R_prune = 40%` ($\tau_C = 3.875$) · `NO_ANIMALS_PATH_A_SHARE = 0.60` · `0` *burst leakage* · `0` overlap kamera `train`/`val`.

### Distribusi Final Siap Latih & Evaluasi (`keep = True`)

| Class | `train` (Final) | `val` (Utuh) | `test` (Utuh) | Total Dipakai (`keep=True`) |
| --- | ---: | ---: | ---: | ---: |
| `wolf` | 127 (0,80%) | 35 (16,9%) | 34 (16,4%) | 196 |
| `lynx` | 290 (1,82%) | 51 (12,7%) | 61 (15,2%) | 402 |
| `badger` | 616 (3,87%) | 88 (10,0%) | 160 (18,2%) | 864 |
| `hare` | 1.592 (9,99%) | 217 (10,0%) | 331 (15,2%) | 2.140 |
| `boar` | 1.682 (10,56%) | 226 (10,0%) | 337 (15,0%) | 2.245 |
| `bear` | 3.875 (24,32%) | 718 (10,0%) | 1.224 (17,1%) | 5.817 |
| `deer` | 3.875 (24,32%) | 984 (10,5%) | 1.400 (15,0%) | 6.259 |
| `no_animals` | 3.876 (24,33%) | 1.359 (10,1%) | 2.033 (15,1%) | 7.268 |
| **Total** | **15.933 (63,2%)** | **3.678 (14,6%)** | **5.580 (22,2%)** | **25.191 (100%)** |
| **Rasio max/min** | **30,5x** | 38,8x | 59,8x | — |

---

## 2. Detail Pruning Khusus `train` (`26.665 → 15.933`)

![Detail Mekanisme Pruning Stage 0](docs/flowchart_pruning.svg)

### Audit Pemangkasan per Kelas (`val` & `test` Tidak Di-prune)

| Class | `train` Awal | Filter Rescue (`0,15–0,30`) | `train` Layak | Pruning GDP-CT (`40%`) | `train` Final |
| --- | ---: | ---: | ---: | ---: | ---: |
| `wolf` | 138 | -11 | 127 | 0 | 127 |
| `lynx` | 290 | 0 | 290 | 0 | 290 |
| `badger` | 629 | -13 | 616 | 0 | 616 |
| `hare` | 1.624 | -32 | 1.592 | 0 | 1.592 |
| `boar` | 1.686 | -4 | 1.682 | 0 | 1.682 |
| `bear` | 5.235 | -1 | 5.234 | -1.359 | 3.875 |
| `deer` | 6.949 | -49 | 6.900 | -3.025 | 3.875 |
| `no_animals` | 10.114 | 0 | 10.114 | -6.238 | 3.876 |
| **Total** | **26.665** | **-110** | **26.555** | **-10.622** | **15.933** |

**Ringkasan aturan & alasan:**
1. **Filter Rescue (`-110` frame, `train`-only):** membuang *crop* satwa hasil rescue `MDV6-yolov10-e` pada rentang `0,15 <= conf < 0,30` karena audit visual menunjukkan tingginya *false positive* vegetasi/tepi IR malam yang terlanjur masuk jalur crop `Path_A`. `no_animals >= 0,15` tetap dipertahankan sebagai *hard negatives*.
2. **GDP-CT Two-Stage Water-Filling (`R_prune = 40%`, Sha et al., 2026):** mempertahankan `60% × 26.555 = 15.933` citra (pas dengan anggaran Colab T4 `14.000–16.000`). Seluruh 5 kelas ekor berada di bawah $\tau_C = 3.875$ sehingga **`drop_gdpct = 0` (100% utuh)**; 3 kelas mayoritas seimbang di `3.875–3.876` (rasio max/min turun `73,3x → 30,5x`).
3. **Pembagian rute `no_animals` (`60% Path_A / 40% Path_B`):** karena stok `Path_A` (`~4.044`) melebihi $\tau_C$ (`3.876`), kuota dibagi `60%` *hard negatives* (`~2.326`) dan `40%` *empty full-frame* (`~1.550`) agar `Path_B` tidak kosong (`0`) dan seimbang terhadap `hare` `Path_B`.
4. **Seleksi frame per burst (`_spread_top(group, k)`):** burst kecil tetap 100% utuh; pada mega-burst, frame diurutkan berdasarkan indeks baris asli `dataset.json` (`seq_idx`, tanpa timestamp), dipotong menjadi $k$ blok sama besar, lalu diambil 1 frame dengan `max_animal_conf` tertinggi per blok.

---

## 3. Asal-Usul Populasi Aktif & Protokol Split (`116.973 → 35.923`)

| Class | Mentah (`dataset.json`) | Populasi Aktif (Stage 1) | `train` Awal (`74,2%`) | `val` (`10,2%`, Utuh) | `test` (`15,5%`, Utuh) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `wolf` | 207 (0,18%) | 207 | 138 | 35 (16,9%) | 34 (16,4%) |
| `lynx` | 402 (0,34%) | 402 | 290 | 51 (12,7%) | 61 (15,2%) |
| `badger` | 877 (0,75%) | 877 | 629 | 88 (10,0%) | 160 (18,2%) |
| `hare` | 2.172 (1,86%) | 2.172 | 1.624 | 217 (10,0%) | 331 (15,2%) |
| `boar` | 2.249 (1,92%) | 2.249 | 1.686 | 226 (10,0%) | 337 (15,0%) |
| `bear` | 7.177 (6,14%) | 7.177 | 5.235 | 718 (10,0%) | 1.224 (17,1%) |
| `deer` | 85.528 (73,12%) | 9.333 | 6.949 | 984 (10,5%) | 1.400 (15,0%) |
| `no_animals` | 18.361 (15,70%) | 13.506 | 10.114 | 1.359 (10,1%) | 2.033 (15,1%) |
| **Total** | **116.973** | **35.923** | **26.665** | **3.678** | **5.580** |
| **Rasio max/min** | **413,2x** | **65,2x** | 73,3x | 38,8x | 59,8x |

**Ringkasan kurasi & rekonstruksi grup:**
- **Pre-pruning `deer` saat recovery (`85.528 → 9.333`, `-76.195`):** pada dataset mentah (`41,55 GiB`), `deer` saja mencapai `73,12%` dengan rata-rata `42,9` frame/burst (redundansi sangat tinggi) dan `deer.tar` (>30 GiB) terpotong `[EOF]` di Drive FUSE. Mengunduh ulang seluruh `85.528` frame tidak efisien kuota Drive & Colab karena di Stage 0 `deer` pada akhirnya juga akan dipangkas ke `~3–4` frame/burst (`3.875` citra di `train`). Batas **`DEER_MAX_PER_BURST = 12`** (`np.linspace` per burst) dipilih **~3× lebih besar dari target akhir `train`** agar tetap memberi ruang seleksi kualitas (`_spread_top`) dan cadangan sekuens `val`/`test`, sambil mempertahankan **100% seluruh `1.994` burst `deer`** dan **100% seluruh 7 kelas non-`deer` (termasuk `bear` `7.177`)**.
- **Stop sisa `no_animals` `0-det` (`-4.855`):** dihentikan karena batas kuota GPU Colab setelah seluruh 7 kelas satwa selesai 100% di Stage 1; `13.506` `no_animals` aktif (`73,6%`) lolos Stage 1 secara seragam tanpa *train-serve skew*.
- **Rekonstruksi grup (tanpa `camera_id`/`sequence_id` resmi):**
  - `burst_group_id` (`5.327` burst aktif): frame berurutan dengan kelas & resolusi identik dan IoU `xyxy[0] >= 0,50` (atau sama-sama `0-det`). Dipakai untuk split **`test`** (*group-stratified*, 0 burst overlap).
  - `camera_cluster_id` (`src/stage0/cluster.py`): mask bbox satwa pada `3` frame per burst → pHash 64-bit latar belakang → *hierarchical clustering* per resolusi dengan **`method = "complete"`** pada `THRESHOLD = 0.10` (mencegah *chaining* kamera malam IR). Dipakai untuk split **`val`** (*location-disjoint*, 0 overlap kamera dengan `train`).

<details>
<summary>Detail teknis pemulihan arsip (Google Drive FUSE, HTTP Range, &amp; chunking)</summary>

- Sumber data: Zenodo Record `20475463` (~41,55 GiB dalam `pt_01.zip..pt_12.zip`, dengan `pt_05.zip` berformat RAR5).
- Pada transfer awal ke Drive FUSE (`script/_download_gdrive/download_baikal_to_gdrive.ipynb`), `23.986` citra tersimpan utuh sedangkan `deer.tar` (>30 GiB) terpotong `[EOF]` di `3.246` citra.
- Pemulihan dilakukan via `script/_download_gdrive/recover_missing_and_stage1.ipynb` dan `script/stage1/stage1_megadetector.ipynb` (§7):
  1. `clean_truncated_deer_tar`: menyelamatkan `3.246` file utuh ke `deer_part00.tar` dan menghapus `deer.tar` korup.
  2. `peek_zip_needed_count`: membaca ~2,5 MB *Central Directory* via HTTP Range agar hanya mengunduh arsip yang berisi file target.
  3. Pengemasan ulang ke `<class>_recovered_XX.tar` (`MAX_TAR_BYTES = 3,5 GiB`) dengan peta lokasi fisik pada `available_images_in_tars.parquet` (`image_name`, `actual_tar`).
  4. Inferensi `MDV6-yolov10-e` bertahap (`BATCH_SIZE = 500`, *atomic parquet checkpoint*) ke `stage1_mdv6/stage1_hybrid_detections.parquet`.

</details>

---

## 4. Konfigurasi Augmentasi Stage 2 (`train`-only)

Diimplementasikan di `src/stage2/augmentation.py` (`build_train_augmentation`, `albumentations>=2.0.8,<2.1`) untuk citra `384×384` RGB `uint8` sebelum `Normalize`/`ToTensor`. Split **`val` & `test` tidak memakai augmentasi acak** (hanya `Normalize + ToTensor`).

| Transformasi | Probabilitas (`p`) | RGB Siang (`is_ir_grayscale=False`) | IR Malam (`is_ir_grayscale=True`) |
| :--- | :--- | :--- | :--- |
| `HorizontalFlip` | `0,50` | Aktif (`Path_A` & `Path_B`) | Aktif (`Path_A` & `Path_B`) |
| `RandomBrightnessContrast` | `0,40` | `bright ±0,15 · contrast ±0,15` (`brightness_by_max=False`) | `bright −0,05..0,15 · contrast ±0,08` |
| `OneOf(MotionBlur, Defocus)` | `0,20` (`Path_A`) · `0,10` (`Path_B`) | `MotionBlur(3)` / `Defocus(r=2..3)` | Sama |
| Sensor Noise | `0,15` | `ISONoise(shift 0,005..0,02, int 0,05..0,15)` | `GaussNoise(std 0,04..0,07, per_channel=False)` |
| `ToGray` | `0,25` | `num_output_channels=3` | No-op (sudah grayscale 3-ch) |
| `CoarseDropout` | `0,20` (`Path_A`) · `0,10` (`Path_B`) | `1–2 hole (1–2,5%), fill=114` | Sama |

---

## 5. Implikasi Evaluasi & Referensi

- **Integritas kelas ekor & penanganan *long-tail*:** 6 kelas satwa non-`deer` utuh 100% dari Zenodo pada populasi aktif dan 5 kelas ekor memiliki `drop_gdpct = 0`. Sisa ketimpangan `30,5x` pada `train` ditangani *Logit Adjustment Cross-Entropy* (Menon et al., 2021) di Stage 2.
- **Perbandingan terhadap PACTraD (`M0`):** karena `deer` di-pre-prune sebelum split (`~26%` di `val`/`test` dibanding `73%` pada dataset penuh PACTraD), evaluasi difokuskan pada **Macro-F1**, **Balanced Accuracy**, dan **per-class Recall/F1**, bukan *Accuracy* atau *Weighted-F1* mentah.

**Referensi:**
- **Sha, L., Tian, Y., & Zhang, J. (2026).** *GDP-CT: Grouped data pruning for camera trap*. *Expert Systems with Applications*, 299, 130234. DOI: `10.1016/j.eswa.2025.130234`.
- **Samarin, A., et al. (2026).** *PACTraD: Multi-Task Benchmark and Domain-Specific Attention Mechanism for Wildlife Classification, Detection, and Segmentation in Protected Area Camera Trap Data*. *Big Data and Cognitive Computing (MDPI)*, 10(11), 363. DOI: `10.3390/bdcc10110363`.
- **Cunha, F., dos Santos, E. M., & Colonna, J. G. (2023).** *Bag of Tricks for Long-Tail Visual Recognition of Animal Species in Camera-Trap Images*. *Ecological Informatics*, 76, 102060.
- **Menon, A. K., et al. (2021).** *Long-Tail Learning via Logit Adjustment*. *ICLR 2021*.
