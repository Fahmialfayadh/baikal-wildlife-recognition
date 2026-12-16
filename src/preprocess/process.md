# Dokumentasi Preprocessing (`v1`)

**Definisi Preprocessing di modul ini:** seluruh transformasi yang mengubah **citra mentah + deteksi Stage 1** menjadi **citra siap latih/evaluasi (`384×384` RGB)** dan **fitur numerik kualitas ROI** untuk Stage 2 (DL & XGBoost) serta Stage 3.

![Alur Preprocessing & Fitur](../../docs/diagrams/flowchart_preprocessing.svg)

---

## 1. Inti Preprocessing (Transformasi Data)

Seluruh transformasi per citra dipanggil oleh **`src/preprocess/materialize.py` → `_transform()`** dengan parameter dari **`configs/preprocess_v1.yaml`**:

### 1.1 Standardisasi Format & Ruang Warna
- Citra mentah dari arsip di-decode dan dikonversi ke `RGB` (`src/preprocess/materialize.py` → `_decode_image()`).
- Setelah seluruh transformasi spasial selesai, citra akhir di-encode ke **JPEG quality 92** (`src/preprocess/materialize.py` → `_encode_image()`).

### 1.2 Routing Rute & Seleksi Box Dominan (`Path_A` vs `Path_B`)
- Mem-parse koordinat `animal_xyxy` dan skor `animal_confs`, serta menghitung `num_detections` yang valid dengan `conf >= 0.15` (`src/data/geometry.py` → `parse_boxes()`, `parse_confs()`).
- **`Path_A` (`route_tau_015 == "Path_A"` dan ada box valid):** memilih **1 kotak dominan** dengan nilai `area * confidence` tertinggi (`src/data/geometry.py` → `select_dominant_index()`). Nilai `det_conf_raw = det_conf_effective = confs[selected]`.
- **`Path_B` (`0-det` atau fallback jika tidak ada box valid di atas floor):** diproses tanpa crop bbox; `det_conf_raw = max_animal_conf`, sedangkan `det_conf_effective = 0.0`.

### 1.3 Transformasi Spasial / Geometri (`384×384`)
Dikerjakan di **`src/data/geometry.py`**:
- **`Path_A`:**
  1. Perluas bbox dengan margin **`+18%`** di keempat sisi dan *clamp* ke `[0, 1]` → `expand_box()`.
  2. Konversi ke piksel (minimal `1×1`) lalu crop ROI → `box_to_pixels()`, `crop_with_box()`.
  3. Resize ke **`384×384`** mode **`letterbox`** (`pad_value: 114`) untuk menjaga rasio aspek satwa → `resize_square()`.
- **`Path_B`:**
  1. Potong **`10%` bagian bawah frame** untuk membuang *banner* kamera & *timestamp* → `strip_bottom()`.
  2. Resize ke **`384×384`** mode **`letterbox`** (`pad_value: 114`) → `resize_square()`.

### 1.4 Ekstraksi Fitur Kualitas Citra & Geometri ROI
Dihitung dari **citra RGB asli sebelum re-encode JPEG** di **`src/data/features.py` → `compute_quality_features()`**:
- **Mode sensor & kecerahan:** `is_ir_grayscale` (`mean(|R-G| + |G-B| + |R-B|) / 3 < 5.0`) dan `mean_luminance` (rata-rata grayscale `0–255`).
- **Ketajaman & kontras terstandardisasi:** citra di-resize agar sisi pendeknya `256 px` (`src/data/geometry.py` → `feature_resize()`), lalu dihitung `laplacian_sharpness` (*Variance of Laplacian* → `_laplacian_variance()`) dan `local_contrast` (std grayscale pada area ROI/frame → `_region_contrast()`).
- **Geometri bbox:** `bbox_area_ratio`, `bbox_aspect_ratio`, `bbox_edge_margin` (`min(x0, y0, 1-x1, 1-y1)`), serta flag `feature_valid` (menjamin seluruh fitur numerik bebas `NaN`).

---

## 2. Pendukung Operasional (Bukan Transformasi Data)

Modul-modul berikut bukan bagian dari transformasi data, melainkan infrastruktur untuk menjalankan, memvalidasi, dan menyimpan hasil preprocessing secara aman di Colab/Google Drive:

- **Orkestrasi & Entrypoint:** `src/preprocess/materialize.py` (`run()`, `_process_rows()`, `_merge_parts()`), `script/preprocess/run_preprocess.ipynb` (notebook tim), `src/preprocess/cli.py` (`build_parser()`, `main()`).
- **Konfigurasi & Path:** `configs/preprocess_v1.yaml`, `src/common/config.py` (`load_config()`, `config_snapshot()`), `src/common/paths.py` (`resolve_paths()`).
- **Baca Arsip & Tulis Shard (Resumable):** `src/data/tar_io.py` (`for_each_member()` + fallback copy lokal bila Drive FUSE error), `src/preprocess/shard_writer.py` (`plan_shards()` berbasis `crc32`, `ShardWriter`, `ShardState`), `src/common/io.py` (`atomic_copy()`, `sha256_file()`).
- **Validasi Kontrak, QC, & Test:** `src/common/schema.py` (`validate_manifest()`, `validate_index()`), `src/preprocess/qc.py` (`run_qc()`, `plot_samples()`), dan `tests/test_*.py` (`pytest -v`).

---

## 3. Cara Menjalankan & Bentuk Output

```python
from src.preprocess.materialize import run
run(config_path="configs/preprocess_v1.yaml", resume=True)
```

Output tersimpan di `<BAIKAL_DATA_DIR>/preprocessed/v1_<config_hash>/`:
- `train/`, `val/`, `test/` — WebDataset `.tar` shards berisi pasangan `<key>.jpg` (`384×384` RGB) + `<key>.json`.
- `index.parquet` & `failures.parquet` — tabel fitur/metadata sampel sukses & catatan sampel gagal.
- `config_snapshot.yaml`, `_parts/`, `_state/done_shards.json` — snapshot konfigurasi & state *resume*.
