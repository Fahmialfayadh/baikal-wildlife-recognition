# Dataset Curation, Recovery, & Split Specification

Dokumen ini merupakan **acuan tunggal (*single source of truth*)** spesifikasi teknis pemulihan arsip (*recovery*), pra-pemangkasan (*pre-pruning*), rekonstruksi pengelompokan, pembagian `train / val / test`, serta angka final hasil eksekusi Stage 0 (`stage0/manifest_splits.parquet`) untuk proyek *Baikal Wildlife Recognition*. Ringkasan visual alur data dari akuisisi hingga augmentasi tersedia di [docs/flowchart_data_to_aug.svg](docs/flowchart_data_to_aug.svg).

---

## 1. Pemulihan Arsip Dataset & Pra-Pemangkasan

### 1.1 Latar Belakang Teknis
Dataset sumber *Baikal Rare Species* (Zenodo Record `20475463`; Samarin et al., 2026) memuat **`116.973` citra** (~41,55 GiB diekstrak across 12 arsip `pt_01.zip..pt_12.zip`), dengan `deer` mencakup **`85.528` citra (`73,12%`)** dan rata-rata `42,9` frame per burst.

Pada transfer awal ke Google Drive FUSE (`script/_download_gdrive/download_baikal_to_gdrive.ipynb`), arsip yang tersimpan utuh tercatat sebanyak **`23.986` citra** pada `available_images_in_tars.parquet`, sedangkan `deer.tar` mengalami pemotongan `[EOF]` pada `3.246` citra akibat ukuran arsip (>30 GiB) dan keterbatasan koneksi FUSE.

### 1.2 Mekanisme Pemulihan
Pemulihan dilakukan melalui `script/_download_gdrive/recover_missing_and_stage1.ipynb` dan dilanjutkan secara bertahap pada `script/stage1/stage1_megadetector.ipynb` (§7):

1. **Pemulihan `deer.tar` (`clean_truncated_deer_tar`):** menyalin `3.246` file utuh sebelum titik `[EOF]` ke `deer_part00.tar`, memperbarui `available_images_in_tars.parquet`, lalu menghapus arsip `deer.tar` yang korup.
2. **Seleksi Arsip via HTTP Range (`peek_zip_needed_count`):** membaca ~2,5 MB *Central Directory* pada akhir setiap `.zip` Zenodo (`pt_01..pt_12`) untuk menghitung `needed_hits`. Hanya arsip yang memuat file target (serta `pt_05.zip` berformat RAR5 bila masih terdapat sisa target) yang diunduh sementara ke disk lokal Colab, diekstrak khusus file target, lalu dihapus.
3. **Pemecahan Arsip (`MAX_TAR_BYTES = 3,5 GiB`):** citra hasil pemulihan dikemas ke `<class>_recovered_XX.tar` dengan batas maksimum `3,5 GiB` per file guna menjaga kestabilan transfer ke Google Drive FUSE.
4. **Indeks Lokasi Aktual:** pemetaan lokasi fisik citra merujuk sepenuhnya pada `available_images_in_tars.parquet` (`image_name`, `actual_tar`), menggantikan kolom `tar_file` statis pada `metadata.csv`.
5. **Stage 1 Bertahap (`stage1_megadetector.ipynb` §7):** inferensi `MDV6-yolov10-e` dijalankan khusus pada citra `0-det` yang belum tercatat, dengan *atomic parquet checkpoint* setiap `BATCH_SIZE = 500` citra ke `stage1_mdv6/stage1_hybrid_detections.parquet`.

### 1.3 Kebijakan Seleksi Populasi Aktif (`116.973 -> 40.778 -> 35.923`)
Fungsi `select_target_images()` menerapkan aturan deterministik berbasis kelas dan burst:

| Tahap | Perubahan | Sisa | Spesifikasi Aturan |
| --- | ---: | ---: | --- |
| **Dataset mentah (`dataset.json`)** | — | **`116.973`** | 8 kelas; `deer` `85.528` (`73,12%`), 5 kelas ekor total `5.907` (`5,05%`). |
| **1. Pemulihan selektif (`DEER_MAX_PER_BURST = 12`)** | `-76.195` | `40.778` | **7 kelas non-`deer` dipertahankan 100%.** Pada `deer`: seluruh `0-det` dan `3.246` file utuh awal dipertahankan, lalu setiap `burst_group_id` dilengkapi secara merata (`np.linspace` terhadap urutan `dataset.json`) hingga maks. `12` frame/burst (**100% seluruh `1.994` burst `deer` tetap terwakili**). Batas `12` menyediakan ~3x ruang seleksi kualitas di Stage 0 dan cadangan sekuens untuk `val`/`test`. |
| **2. Penghentian sisa `no_animals` `0-det`** | `-4.855` | **`35.923`** | Seluruh 7 kelas satwa selesai 100% di Stage 1. Pemrosesan MDV6 untuk sisa `4.855` `no_animals` `0-det` dihentikan karena keterbatasan kuota GPU; **`13.506` citra `no_animals` aktif (`73,6%`)** telah melewati Stage 1 secara seragam dan tetap menjadi kelas terbesar (`37,60%` dari populasi aktif `35.923` / `5.327` burst). *(Catatan: angka `34.440` pada log awal adalah sebelum 1.483 citra `no_animals` terakhir selesai di-checkpoint ke `stage1_hybrid_detections.parquet`.)* |

---

## 2. Rekonstruksi Pengelompokan (`burst_group_id` & `camera_cluster_id`)

Karena `dataset.json` hanya memuat 6 atribut (`image_name`, `class`, `width`, `height`, `xyxy`, `object_detection_confidence`) tanpa `camera_id` maupun `sequence_id`, struktur grup direkonstruksi dalam dua tingkat:

1. **`burst_group_id` (`script/_download_gdrive/download_baikal_to_gdrive.ipynb` §5 -> `metadata.csv`):**
   - Mengelompokkan frame berurutan sesuai indeks asli `dataset.json` ke grup `<class>_bXXXXX` apabila memiliki `class` identik, resolusi `width x height` identik, serta IoU kotak deteksi utama (`xyxy[0]`) berurutan `>= 0,50` (atau keduanya sama-sama `0-det`).
   - Menghasilkan `5.449` burst pada `116.973` citra (`5.327` burst pada populasi aktif `35.923`).
2. **`camera_cluster_id` (`src/stage0/cluster.py`):**
   - Untuk setiap `burst_group_id`, dipilih `1–3` frame representatif (`PER_GROUP = 3`), area bbox satwa hasil Stage 1 di-mask (`NaN`), dirata-ratakan menjadi citra latar belakang grayscale `32x32`, dikodekan menjadi 64-bit pHash (DCT), lalu dikelompokkan per resolusi menggunakan *hierarchical clustering* berbasis jarak Hamming dengan **`method = "complete"`** (mencegah *chaining* antar kamera malam IR yang sempat menggabungkan `98,6%` `wolf` dan `98,9%` `hare` saat memakai `"average"`). Label klaster dipropagasikan ke seluruh anggota `burst_group_id` terkait.

---

## 3. Protokol Split (`train / val / test`) & Pruning Khusus `train`

### 3.1 Pembagian Berbasis Grup (Target `75% / 10% / 15%`)
Pembagian dilakukan di tingkat grup utuh untuk mencegah *temporal leakage* dan *location leakage* (tidak ada pemecahan frame di dalam satu grup):

1. **`val` (target ~10% per kelas):** dipilih berdasarkan **`camera_cluster_id` utuh** (*location-disjoint* terhadap `train`, nol overlap kamera antara `train` dan `val`) dengan stratifikasi seluruh 8 kelas.
2. **`test` (target ~15% per kelas):** dipilih dari sisa `train` berdasarkan **`burst_group_id` utuh** (*group-stratified* per kelas, nol overlap burst antar split).
3. **`train` (target ~75% sebelum pruning):** seluruh `burst_group_id` tersisa.

Karena unit pemindahan adalah grup utuh berukuran heterogen, realisasi proporsi sebelum pruning berada pada kisaran `~72–75% train / ~10–12% val / ~15–16% test`.

### 3.2 Pemangkasan `train` Berbasis Adaptasi GDP-CT (Sha et al., 2026)
- **Evaluasi tanpa *undersampling*:** `val` dan `test` dipertahankan 100% (`keep = (split != "train") | prune_keep`).
- **Filter kualitas Stage 1 (`train`-only):** *crop* satwa hasil rescue `MDV6-yolov10-e` dengan confidence rendah (`class != "no_animals"`, `detector_source == "mdv6_yolov10_e"`, `0,15 <= max_animal_conf < 0,30`) diset `prune_keep = False` berdasarkan hasil audit visual yang menunjukkan tingginya *false positive* vegetasi/tepi pada rentang tersebut (`110` frame pada `train` final: `deer -49`, `hare -32`, `badger -13`, `wolf -11`, `boar -4`, `bear -1`). `no_animals` tetap dipertahankan di `>= 0,15` sebagai *hard negatives*.
- **Two-Stage Water-Filling (adaptasi GDP-CT — Sha, Tian, & Zhang, 2026):**
  - Menggunakan satu parameter pemangkasan `R_prune = 40%` (menghasilkan realisasi `train_kept = 15.933`, tepat di target `14.000–16.000` pada `docs/architecture_plan v2.md`).
  - **Tahap 1 — *Class-Level Quota* ($\tau_C$):** mencari batas $\tau_C$ sehingga $\sum_c \min(N_c, \tau_C) = N_{\text{target}}$. Seluruh kelas di bawah $\tau_C$ (`wolf`, `lynx`, `badger`, `hare`, `boar`) dipertahankan 100% (`drop_gdpct = 0`), sementara kelas mayoritas (`bear`, `deer`, `no_animals`) dipangkas seimbang pada batas $\tau_C = 3.875\text{–}3.876$.
  - **Tahap 2 — *Group-Level Quota* ($\tau_P^c$ per `burst_group_id`):** algoritma *water-filling* yang sama diterapkan pada distribusi ukuran burst di dalam kelas mayoritas. Burst berukuran kecil tetap utuh 100% dan pengurangan terkonsentrasi pada mega-burst, menghindari pemangkasan berlebih seperti yang terjadi pada *flat cap* `bear` (`5.052 -> 334`). Khusus **`no_animals`**, karena jumlah `Path_A` (*hard negatives*) di `train` melebihi plafon $\tau_C$ (`3.876`), kuota kelas dibagi **60% `Path_A` (*hard negatives*) / 40% `Path_B` (`0-det` *full-frame*)** (`NO_ANIMALS_PATH_A_SHARE = 0.60`), masing-masing di-*water-fill* per burst agar jalur `Path_B` tidak kosong (`0`) dan tetap seimbang terhadap `hare` `Path_B`.
  - **Tahap 3 — *Model-Free Instance Selection*:** menggantikan *Forgetting score* (yang memerlukan pelatihan pendahuluan) dengan `_spread_top(group, k)` pada `src/stage0/manifest.py`, yang membagi burst menjadi $k$ segmen urutan waktu (`seq_idx`) dan memilih frame dengan `max_animal_conf` tertinggi pada setiap segmen.

---

## 4. Hasil Final Distribusi Kelas & Proporsi Split (`stage0/manifest_splits.parquet`)

Realisasi final eksekusi Stage 0 (`seed = 42`, `PER_GROUP = 3`, `THRESHOLD = 0.10`, `LINKAGE_METHOD = "complete"`, `R_prune = 40%`, `NO_ANIMALS_PATH_A_SHARE = 0.60`), lulus `validate_manifest` dengan `0` *burst leakage* dan `0` overlap `camera_cluster_id` antara `train` dan `val`.

### 4.1 Distribusi Final Siap Latih & Evaluasi (`keep = True`, Total `25.191`)

Tabel utama jumlah citra yang benar-benar masuk ke preprocessing dan pemodelan Stage 2:

| Class | `train` (Final) | `val` (Utuh) | `test` (Utuh) | Total Dipakai (`keep=True`) |
| --- | ---: | ---: | ---: | ---: |
| `wolf` | 127 (0,80%) | 35 | 34 | 196 |
| `lynx` | 290 (1,82%) | 51 | 61 | 402 |
| `badger` | 616 (3,87%) | 88 | 160 | 864 |
| `hare` | 1.592 (9,99%) | 217 | 331 | 2.140 |
| `boar` | 1.682 (10,56%) | 226 | 337 | 2.245 |
| `bear` | 3.875 (24,32%) | 718 | 1.224 | 5.817 |
| `deer` | 3.875 (24,32%) | 984 | 1.400 | 6.259 |
| `no_animals` | 3.876 (24,33%) | 1.359 | 2.033 | 7.268 |
| **Total** | **15.933 (63,2%)** | **3.678 (14,6%)** | **5.580 (22,2%)** | **25.191 (100%)** |
| **Rasio max/min** | **30,5x** | 38,8x | 59,8x | — |

### 4.2 Tahap 1: Mentah → Populasi Aktif → Split Awal (`35.923` Citra)

Distribusi sebelum pemangkasan `train` (proporsi split awal `74,2% train / 10,2% val / 15,5% test`):

| Class | Mentah (`dataset.json`) | Populasi Aktif (Stage 1) | `train` Awal | `val` (Utuh) | `test` (Utuh) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `wolf` | 207 (0,18%) | 207 | 138 | 35 (16,9%) | 34 (16,4%) |
| `lynx` | 402 (0,34%) | 402 | 290 | 51 (12,7%) | 61 (15,2%) |
| `badger` | 877 (0,75%) | 877 | 629 | 88 (10,0%) | 160 (18,2%) |
| `hare` | 2.172 (1,86%) | 2.172 | 1.624 | 217 (10,0%) | 331 (15,2%) |
| `boar` | 2.249 (1,92%) | 2.249 | 1.686 | 226 (10,0%) | 337 (15,0%) |
| `bear` | 7.177 (6,14%) | 7.177 | 5.235 | 718 (10,0%) | 1.224 (17,1%) |
| `deer` | 85.528 (73,12%) | 9.333 | 6.949 | 984 (10,5%) | 1.400 (15,0%) |
| `no_animals` | 18.361 (15,70%) | 13.506 | 10.114 | 1.359 (10,1%) | 2.033 (15,1%) |
| **Total** | **116.973** | **35.923** | **26.665 (74,2%)** | **3.678 (10,2%)** | **5.580 (15,5%)** |
| **Rasio max/min** | **413,2x** | **65,2x** | 73,3x | 38,8x | 59,8x |

*(Selisih `116.973 → 35.923` berasal dari pre-pruning `deer` `-76.195` dan penghentian sisa `no_animals` `0-det` `-4.855`; seluruh 6 kelas satwa non-`deer` tetap 100% utuh.)*

### 4.3 Tahap 2: Audit Pemangkasan Khusus `train` (`26.665 → 15.933`)

Pemangkasan hanya berlaku pada `train` (`val` dan `test` tetap 100% utuh):

| Class | `train` Awal | Filter Rescue (`0,15–0,30`) | `train` Layak | Pruning GDP-CT (`R_prune=40%`) | `train` Final |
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

*(Seluruh 5 kelas ekor memiliki `0` pemotongan pada GDP-CT. Pada `no_animals`, `train` Final `3.876` dibagi `60% Path_A / 40% Path_B`, sehingga pangsa `train` turun dari `74,2%` menjadi `63,2%` dari total `25.191` citra aktif.)*

---

## 5. Implikasi Metodologis & Batasan Evaluasi

1. **Integritas kelas langka dan kejadian unik:** seluruh 6 kelas satwa non-`deer` dipertahankan 100% dari `dataset.json` pada populasi aktif, seluruh `1.994` burst `deer` tetap terwakili, dan 5 kelas ekor memiliki `drop_gdpct = 0` pada pruning GDP-CT. Lebih dari 99% frame yang dikeluarkan berasal dari redundansi burst pada `deer`, `no_animals`, dan `bear`.
2. **Penanganan *long-tail*:** pemangkasan terkelompok (*grouped data pruning*) mengikuti prinsip **GDP-CT** (Sha et al., 2026) dan **Cunha et al. (2023)** untuk menghindari kerusakan keragaman latar akibat *random undersampling* 1:1. Sisa ketimpangan `30,5x` pada `train` ditangani menggunakan *Logit Adjustment Cross-Entropy* (Menon et al., 2021) pada Stage 2.
3. **Konsistensi distribusi rute (`no_animals`):** seluruh `13.506` citra `no_animals` aktif telah melalui Stage 1 (`MDV6-yolov10-e`) secara seragam, sedangkan `4.855` citra yang dihentikan tidak dimasukkan ke Stage 0, sehingga distribusi rute `Path_A` / `Path_B` bebas dari *train-serve skew*. Di `train`, kuota `no_animals` (`3.876`) dibagi `60% Path_A / 40% Path_B` agar kedua rute terwakili kuat.
4. **Cakupan perbandingan terhadap PACTraD (`M0`):** karena pra-pemangkasan `deer` (`DEER_MAX_PER_BURST = 12`) dilakukan sebelum splitting, proporsi `deer` pada `val` dan `test` adalah `~26%` dibandingkan `73%` pada dataset penuh PACTraD. Oleh karena itu, perbandingan performa terhadap baseline difokuskan pada **Macro-F1**, **Balanced Accuracy**, dan **per-class Recall/F1** yang invarian terhadap proporsi frekuensi kelas, bukan *Accuracy* atau *Weighted-F1* mentah.

---

## 6. Referensi

- **Sha, L., Tian, Y., & Zhang, J. (2026).** *GDP-CT: Grouped data pruning for camera trap*. **Expert Systems with Applications**, 299, 130234. DOI: `10.1016/j.eswa.2025.130234` (Preprint: `10.2139/ssrn.5369101`).
- **Samarin, A., et al. (2026).** *PACTraD: Multi-Task Benchmark and Domain-Specific Attention Mechanism for Wildlife Classification, Detection, and Segmentation in Protected Area Camera Trap Data*. **Big Data and Cognitive Computing (MDPI)**, 10(11), 363. DOI: `10.3390/bdcc10110363`.
- **Cunha, F., dos Santos, E. M., & Colonna, J. G. (2023).** *Bag of Tricks for Long-Tail Visual Recognition of Animal Species in Camera-Trap Images*. **Ecological Informatics**, 76, 102060.
- **Menon, A. K., et al. (2021).** *Long-Tail Learning via Logit Adjustment*. **ICLR 2021**.
