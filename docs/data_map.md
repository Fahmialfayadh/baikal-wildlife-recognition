# Peta Data Google Drive & Rantai Rujukan File

Dokumen ini merangkum seluruh file di **`BAIKAL_DATA_DIR`** (`/content/drive/MyDrive/Dataset_Datmin/baikal_rare_species`), status pemakaiannya saat ini, serta cara setiap baris data merujuk ke file `.jpg` di dalam arsip `.tar`.

---

## 1. Apa yang Dipakai Sekarang? (Ringkas per Tahap)

| Lokasi di `BAIKAL_DATA_DIR` | Isi / Format | Status Saat Ini | Dipakai Oleh |
| :--- | :--- | :--- | :--- |
| **`preprocessed/v1_006c212a/index.parquet`** | Tabel `25.191` baris (`shard`, `key`, `class_idx`, `split`, `route`, 12 fitur ROI, `config_hash`) | **Aktif (Utama)** | **Stage 2 (DL & XGBoost)**, **Stage 3**, QC |
| **`preprocessed/v1_006c212a/{train,val,test}/shard-*.tar`** | `13` file WebDataset `.tar` berisi `<key>.jpg` (`384×384` RGB, q92) + `<key>.json` | **Aktif (Utama)** | **Stage 2 (DL & frozen embed)** |
| `preprocessed/v1_006c212a/config_snapshot.yaml` & `failures.parquet` | Snapshot `configs/preprocess_v1.yaml` + log gagal (`0` failures) | **Aktif (Audit)** | Validasi & QC |
| `preprocessed/v1_006c212a/_parts/`, `_state/` | State resume (`done_shards.json`) & part parquet per shard | **Internal Resume** | `materialize.py` |
| `stage0/manifest_splits.parquet` | `35.923` baris aktif (`25.191` `keep=True`) hasil cluster, split, & pruning | **Selesai (Input Preprocess)** | Stage 0 audit (`verify_camera_clusters.ipynb`), Preprocess |
| `stage0/_bg_thumbs/*.npz` | Cache thumbnail `32×32` pHash per `.tar` | **Cache Stage 0** | `cluster.py` (resume) |
| `stage1_mdv6/stage1_hybrid_detections.parquet` | Hasil deteksi gabungan (`dataset.json` + `MDV6-yolov10-e`) | **Selesai (Input Stage 0)** | Stage 0, preview |
| `available_images_in_tars.parquet` | Peta `image_name → actual_tar` untuk arsip mentah | **Selesai (Input Stage 0)** | Stage 0, `verify_*` |
| `metadata.csv` | Ekstrak `dataset.json` berurutan sesuai indeks asli (`seq_idx`) | **Selesai (Input Stage 0)** | Stage 0 |
| `*.tar` (`<class>.tar`, `deer_part00.tar`, `*_recovered_*.tar`) | Arsip citra mentah resolusi asli dari Zenodo | **Arsip Mentah** | Stage 0 (`cluster.py`), Preprocess (`materialize.py`), audit visual |
| `stage2/<model_name>/` *(nanti)* | `best_model.pt`, `metrics.json`, `predictions_{val,test}.parquet` | **Target Output Stage 2** | **Stage 3 (Kalibrasi, Sugeno FIS, Seq Agg)** |

> **Inti untuk Stage 2 (Modeling):** cukup baca **`preprocessed/v1_006c212a/`** (`index.parquet` + `13` file `shard-*.tar`). Arsip mentah `*.tar`, `available_images_in_tars.parquet`, dan `stage1_hybrid_detections.parquet` **tidak perlu disentuh lagi** saat training.

---

## 2. Bagaimana Gambar Dirujuk ke File `.tar` yang Tepat?

Ada **2 rantai rujukan** (fase mentah → Stage 0/Preprocess, lalu fase siap latih → Stage 2):

### A. Fase Mentah → Stage 0 & Preprocessing (Resolusi Asli)
Karena proses recovery memecah sebagian arsip (mis. `deer_part00.tar`, `<class>_recovered_XX.tar`), lokasi fisik tiap gambar tidak bisa ditebak hanya dari nama kelasnya:

```text
metadata.csv                     ──▶ urutan asli baris dataset.json (seq_idx) + tar_member_path
available_images_in_tars.parquet ──▶ image_name ──▶ actual_tar (nama file .tar fisik di Drive)
stage1_hybrid_detections.parquet ──▶ bbox & confidence per image_name
        │
        ▼  join_inputs() [src/stage0/manifest/join.py]
stage0/manifest_splits.parquet
  ├── tar_file        : nama .tar fisik (mis. "deer_recovered_02.tar")
  └── tar_member_path : path di dalam .tar (mis. "deer/IMG_00123.jpg")
```

Saat `materialize.py` memproses baris `keep = True`, ia membuka `BAIKAL_DATA_DIR / tar_file` lalu mengekstrak member `tar_member_path`.

### B. Fase Siap Latih → Stage 2 (`preprocessed/v1_006c212a/`)
Setelah preprocessing selesai, seluruh `25.191` citra `384×384` dikemas ulang ke **13 shard WebDataset** supaya pembacaan di Colab/Drive cepat dan seragam:

```text
image_name ──▶ crc32(image_name) % n_shards ──▶ shard (mis. "train/shard-0000.tar")
                                             └──▶ key   (ID unik di dalam shard)
        │
        ▼  ditulis oleh ShardWriter [src/preprocess/shard_writer.py]
preprocessed/v1_006c212a/
  ├── index.parquet
  │     ├── shard : "train/shard-0000.tar"   (file .tar mana yang dibuka)
  │     └── key   : "<key>"                  (nama file di dalam .tar)
  └── train/shard-0000.tar
        ├── <key>.jpg   (citra 384×384 RGB JPEG q92)
        └── <key>.json  (metadata sidecar per sampel)
```

Jadi di **Stage 2 DataLoader**:
1. Baca `preprocessed/v1_006c212a/index.parquet`.
2. Dari setiap baris (`split == "train"` / `"val"` / `"test"`), kolom **`shard`** menunjuk langsung file `.tar` mana yang dibuka, dan kolom **`key`** menunjuk member **`<key>.jpg`** (dan **`<key>.json`**) di dalamnya.
