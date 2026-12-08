# Dataset Curation, Recovery, & Split Specification

Dokumen ini mendokumentasikan spesifikasi teknis pemulihan arsip (*recovery*), pra-pemangkasan (*pre-pruning*), rekonstruksi pengelompokan, pembagian `train / val / test`, serta metodologi *data pruning* yang digunakan dalam proyek *Baikal Wildlife Recognition*.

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
   - Menghasilkan `5.449` burst pada `116.973` citra (`4.958` burst pada populasi aktif `34.440`).
2. **`camera_cluster_id` (`src/stage0/cluster.py`):**
   - Untuk setiap `burst_group_id`, dipilih `1–3` frame representatif, area bbox satwa hasil Stage 1 di-mask (`NaN`), dirata-ratakan menjadi citra latar belakang grayscale `32x32`, dikodekan menjadi 64-bit pHash (DCT), lalu dikelompokkan per resolusi menggunakan *hierarchical clustering* berbasis jarak Hamming. Label klaster dipropagasikan ke seluruh anggota `burst_group_id` terkait.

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
- **Filter kualitas Stage 1 (`train`-only):** *crop* satwa hasil rescue `MDV6-yolov10-e` dengan confidence rendah (`class != "no_animals"`, `detector_source == "mdv6_yolov10_e"`, `0,15 <= max_animal_conf < 0,30`) diset `prune_keep = False` berdasarkan hasil audit visual yang menunjukkan tingginya *false positive* vegetasi/tepi pada rentang tersebut (`~67` frame pada 5 kelas ekor).
- **Two-Stage Water-Filling (adaptasi GDP-CT — Sha, Tian, & Zhang, 2026):**
  - Menggunakan satu parameter pemangkasan `R_prune = 40%` (menghasilkan target `train ≈ 15.000–15.450`, konsisten dengan target `14.000–16.000` pada `docs/architecture_plan v2.md`).
  - **Tahap 1 — *Class-Level Quota* ($\tau_C$):** mencari batas $\tau_C$ sehingga $\sum_c \min(N_c, \tau_C) = N_{\text{target}}$. Seluruh kelas di bawah $\tau_C$ (`wolf`, `lynx`, `badger`, `hare`, `boar`) dipertahankan 100%, sementara kelas mayoritas (`bear`, `deer`, `no_animals`) dipangkas seimbang pada batas $\tau_C \approx 3.700$.
  - **Tahap 2 — *Group-Level Quota* ($\tau_P^c$ per `burst_group_id`):** algoritma *water-filling* yang sama diterapkan pada distribusi ukuran burst di dalam kelas mayoritas. Burst berukuran kecil tetap utuh 100% dan pengurangan terkonsentrasi pada mega-burst, menghindari pemangkasan berlebih seperti yang terjadi pada *flat cap* `bear` (`5.052 -> 334`). Khusus **`no_animals`**, karena jumlah `Path_A` (*hard negatives*) di `train` (`~4.044`) melebihi plafon $\tau_C$ (`~3.872`), kuota kelas dibagi **60% `Path_A` (`~2.323` *hard negatives*) / 40% `Path_B` (`~1.549` *empty full-frame* `0-det`)** (`NO_ANIMALS_PATH_A_SHARE = 0.60`), masing-masing di-*water-fill* per burst agar jalur `Path_B` tidak kosong (`0`) dan tetap seimbang terhadap `hare` `Path_B`.
  - **Tahap 3 — *Model-Free Instance Selection*:** menggantikan *Forgetting score* (yang memerlukan pelatihan pendahuluan) dengan `_spread_top(group, k)` pada `src/stage0/manifest.py`, yang membagi burst menjadi $k$ segmen urutan waktu (`seq_idx`) dan memilih frame dengan `max_animal_conf` tertinggi pada setiap segmen.

---

## 4. Rincian Distribusi Kelas & Proporsi Split

Proyeksi distribusi pada populasi aktif **`34.440` citra** dengan split grup `75% / 10% / 15%` dan pruning `train` GDP-CT `R_prune = 40%` ($\tau_C \approx 3.700$):

### 4.1 Distribusi per Kelas

| Class | Dataset Asli (`100%`) | Populasi Aktif (`100%`) | `val` (`~10%`, Utuh) | `test` (`~15%`, Utuh) | `train` Sebelum Prune (`~75%`) | `train` Sesudah Prune (`R_prune=40%`) | Total Dipakai (`keep=True`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wolf` | 207 (0,18%) | 207 (0,60%) | ~21 | ~31 | ~155 | ~144 (0,93%) | ~196 |
| `lynx` | 402 (0,34%) | 402 (1,17%) | ~40 | ~60 | ~302 | ~302 (1,95%) | ~402 |
| `badger` | 877 (0,75%) | 877 (2,55%) | ~88 | ~132 | ~657 | ~644 (4,17%) | ~864 |
| `hare` | 2.172 (1,86%) | 2.172 (6,31%) | ~217 | ~326 | ~1.629 | ~1.589 (10,28%) | ~2.132 |
| `boar` | 2.249 (1,92%) | 2.249 (6,53%) | ~225 | ~337 | ~1.687 | ~1.684 (10,89%) | ~2.246 |
| `bear` | 7.177 (6,14%) | 7.177 (20,84%) | ~718 | ~1.077 | ~5.382 | ~3.699 (23,93%) | ~5.494 |
| `deer` | 85.528 (73,12%) | 9.333 (27,10%) | ~933 | ~1.400 | ~7.000 | ~3.698 (23,92%) | ~6.031 |
| `no_animals` | 18.361 (15,70%) | 12.023 (34,91%) | ~1.202 | ~1.803 | ~9.018 | ~3.698 (23,92%) | ~6.703 |
| **Total** | **116.973** | **34.440** | **~3.444** | **~5.166** | **~25.830** | **~15.458** | **~24.068** |
| **Rasio max/min** | **413,2x** | **58,2x** | ~57x | ~58x | ~58,2x | **~25,7x** | — |

*(Selisih kecil pada `wolf` `-11`, `badger` `-13`, `hare` `-40`, dan `boar` `-3` di kolom `train` sesudah pruning berasal dari filter rescue MDV6 dengan `0,15 <= conf < 0,30`.)*

### 4.2 Proporsi Total Split

| Tahap | `train` | `val` | `test` | Total |
| --- | ---: | ---: | ---: | ---: |
| **Sebelum pruning (populasi aktif)** | ~75,0% (`~25.830`) | ~10,0% (`~3.444`) | ~15,0% (`~5.166`) | `34.440` |
| **Sesudah pruning (`keep = True`)** | ~64,2% (`~15.458`) | ~14,3% (`~3.444`) | ~21,5% (`~5.166`) | `~24.068` |

Penurunan pangsa relatif `train` dari `~75%` menjadi `~64%` merupakan konsekuensi langsung dari kebijakan pemangkasan khusus `train` sambil menjaga `val` dan `test` tetap utuh.

---

## 5. Implikasi Metodologis & Batasan Evaluasi

1. **Integritas kelas langka dan kejadian unik:** seluruh 6 kelas satwa non-`deer` dipertahankan 100% dari `dataset.json` pada populasi aktif, dan seluruh `1.994` burst `deer` tetap terwakili. Lebih dari 99% frame yang dikeluarkan berasal dari redundansi burst pada `deer`, `no_animals`, dan `bear`.
2. **Penanganan *long-tail*:** pemangkasan terkelompok (*grouped data pruning*) mengikuti prinsip **GDP-CT** (Sha et al., 2026) dan **Cunha et al. (2023)** untuk menghindari kerusakan keragaman latar akibat *random undersampling* 1:1. Sisa ketimpangan `~25,7x` pada `train` ditangani menggunakan *Logit Adjustment Cross-Entropy* (Menon et al., 2021) pada Stage 2.
3. **Konsistensi distribusi rute (`no_animals`):** seluruh `12.023` citra `no_animals` aktif telah melalui Stage 1 (`MDV6-yolov10-e`) secara seragam, sedangkan `6.338` citra yang dihentikan tidak dimasukkan ke Stage 0, sehingga distribusi rute `Path_A` / `Path_B` bebas dari *train-serve skew*.
4. **Cakupan perbandingan terhadap PACTraD (`M0`):** karena pra-pemangkasan `deer` (`DEER_MAX_PER_BURST = 12`) dilakukan sebelum splitting, proporsi `deer` pada `val` dan `test` adalah `~27%` dibandingkan `73%` pada dataset penuh PACTraD. Oleh karena itu, perbandingan performa terhadap baseline difokuskan pada **Macro-F1**, **Balanced Accuracy**, dan **per-class Recall/F1** yang invarian terhadap proporsi frekuensi kelas, bukan *Accuracy* atau *Weighted-F1* mentah.

---

## 6. Referensi

- **Sha, L., Tian, Y., & Zhang, J. (2026).** *GDP-CT: Grouped data pruning for camera trap*. **Expert Systems with Applications**, 299, 130234. DOI: `10.1016/j.eswa.2025.130234` (Preprint: `10.2139/ssrn.5369101`).
- **Samarin, A., et al. (2026).** *PACTraD: Multi-Task Benchmark and Domain-Specific Attention Mechanism for Wildlife Classification, Detection, and Segmentation in Protected Area Camera Trap Data*. **Big Data and Cognitive Computing (MDPI)**, 10(11), 363. DOI: `10.3390/bdcc10110363`.
- **Cunha, F., dos Santos, E. M., & Colonna, J. G. (2023).** *Bag of Tricks for Long-Tail Visual Recognition of Animal Species in Camera-Trap Images*. **Ecological Informatics**, 76, 102060.
- **Menon, A. K., et al. (2021).** *Long-Tail Learning via Logit Adjustment*. **ICLR 2021**.
