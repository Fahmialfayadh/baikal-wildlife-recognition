# Rencana Deployment Model Klasifikasi Satwa Liar Baikal Berbasis Streamlit

Dokumen ini merupakan rancangan menyeluruh (*blueprint*) untuk melakukan *deployment* pipeline **Baikal Wildlife Recognition (Stage 1 → Stage 2 → Stage 3)** ke dalam aplikasi web interaktif berbasis **Streamlit** dengan desain **minimalis monokrom (hitam–putih)** — mencakup **deployment lokal** maupun **deployment ke live server gratis** agar dapat diakses secara publik.

> **Cakupan Pipeline Deployment:** Menggunakan **Full Stage 2 + Stage 3 Pipeline (tanpa TSK Fuzzy)** sesuai arsitektur utama Data Mining, serta mendukung mode unggah **Single Photo** maupun **Multi-Photo (Burst)**.

---

## 1. Analisis Kebutuhan Deployment

### 1.1 Tujuan & Ruang Lingkup
Aplikasi web berfungsi sebagai antarmuka inferensi visual untuk mengklasifikasikan foto *camera trap* ke dalam **8 kelas tetap** (urut alfabetis sesuai `configs/preprocess_v1.yaml` dan `configs/stage2_v1.yaml`):
- `0: badger` · `1: bear` · `2: boar` · `3: deer` · `4: hare` · `5: lynx` · `6: no_animals` · `7: wolf`
- *Rare / Tail Species* yang menjadi fokus konservasi: `wolf`, `lynx`, `badger`, `hare`.

### 1.2 Kebutuhan Komputasi & Estimasi Resource (Lokal vs Cloud)
Pada mode *full pipeline* (3 model Stage 2 + Stage 3), aplikasi memuat:
1. **`M2a_ConvNeXtV2_Tiny`** (`convnextv2_tiny.fcmae_ft_in22k_in1k_384`, bobot `106.4 MB`)
2. **`M2b_DINOv2_Base`** (`vit_base_patch14_dinov2.lvd142m`, bobot `328.5 MB`)
3. **`M1_XGBoost`** (`xgb_model.json` `3.7 MB` + `visual_pca.pkl` `407.6 KB`, memakai *frozen embedding* dari `vit_base_patch14_dinov2.lvd142m` sehingga backbone DINOv2 cukup dimuat **atau** di-share secara efisien, plus 10 fitur tabular kualitas citra)
4. **Opsional Stage 1 Detector (`MDV6-yolov10-e`)** untuk deteksi *bounding box* otomatis (`Path_A` vs `Path_B`).

| Aspek | Estimasi di Laptop Lokal | Catatan Migrasi Cloud (Opsional Nanti) |
| :--- | :--- | :--- |
| **RAM** | ~2,5 – 3,5 GB saat semua model termuat | **Hugging Face Spaces (Free CPU: 16 GB RAM)** aman; **Streamlit Community Cloud (~1 GB RAM)** *tidak cukup* untuk memuat `DINOv2_Base` + `ConvNeXtV2_Tiny` sekaligus |
| **Disk (Artefak Model)** | ~440 MB (tanpa MegaDetector) / ~500–600 MB (dengan detektor) | Disimpan terpisah dari Git, diunduh dari Google Drive saat setup awal |
| **Waktu Inferensi (CPU)** | ~0,8 – 2,5 detik per foto (tergantung CPU); burst 5 foto ~4 – 10 detik | Dengan GPU CUDA lokal / T4: < 0,2 detik per foto |

> **Catatan efisiensi penting pada `M1_XGBoost`:** `M1_XGBoost` menggunakan *frozen visual embedding* dari backbone `vit_base_patch14_dinov2.lvd142m` (`378×378`) sebelum *fine-tuning* (`pretrained=True`, bukan bobot fine-tuned `M2b`). Karena itu, saat inferensi di memori perlu dibedakan:
> - `M2b_DINOv2_Base`: memuat bobot *fine-tuned* dari `M2b_DINOv2_Base/best_model.pt`.
> - `M1_XGBoost` feature extractor: memuat backbone *frozen pretrained* `vit_base_patch14_dinov2.lvd142m` (`num_classes=0`) → proyeksi `StandardScaler` + `PCA(128)` dari `visual_pca.pkl` → digabung 10 fitur tabular → `xgb_model.json`.

---

## 2. Tech Stack & Dependencies

### 2.1 Daftar Library & Versi yang Direkomendasikan
Seluruh paket dijalankan di dalam virtual environment lokal `baikal-wildlife-recognition/.venv` (Python `>=3.10`, saat ini teruji pada Python `3.13`):

| Kategori | Paket | Versi Target | Fungsi dalam Deployment |
| :--- | :--- | :--- | :--- |
| **Web Framework** | `streamlit` | `>=1.40` | Antarmuka web, `st.file_uploader`, `@st.cache_resource`, layout kolom & grafik |
| **Deep Learning** | `torch`, `torchvision` | `>=2.4` (CPU / CUDA) | Inferensi `M2a_ConvNeXtV2_Tiny`, `M2b_DINOv2_Base`, dan ekstraksi *frozen embedding* |
| **Model Zoo** | `timm` | `>=1.0.9` | Membangun arsitektur `convnextv2_tiny.fcmae_ft_in22k_in1k_384` dan `vit_base_patch14_dinov2.lvd142m` |
| **Tabular / ML** | `xgboost`, `scikit-learn` | `>=2.0`, `>=1.4` | Inferensi `M1_XGBoost` (`xgb_model.json`) dan transformasi `visual_pca.pkl` (`StandardScaler` + `PCA`) |
| **Data & Citra** | `numpy`, `pandas`, `Pillow`, `PyYAML` | Terbaru stabil | Operasi array, tabel probabilitas, pembacaan & transformasi geometri citra, baca `configs/*.yaml` |
| **Deteksi (Opsional Path_A)** | `sparrow-engine-gpu` / `ultralytics` | Sesuai runtime | Menjalankan `MDV6-yolov10-e` untuk deteksi hewan otomatis (`Path_A` crop vs `Path_B` full frame) |
| **Download Bobot Drive** | `gdown` (atau CLI `gdrive`) | `>=5.2` | Mengunduh `best_model.pt`, `xgb_model.json`, dan `visual_pca.pkl` dari Google Drive |

> **Referensi Dokumentasi:** Fitur resmi Streamlit terbaru (`st.cache_resource` untuk objek model ML agar tidak dimuat ulang di tiap interaksi, serta `st.file_uploader` yang menyimpan file sebagai `BytesIO` di RAM dan mendukung `accept_multiple_files=True`) dapat diverifikasi melalui dokumentasi resmi Streamlit atau menggunakan MCP/plugin **Context7** saat fase implementasi.

### 2.2 Konfigurasi Tema & Server Streamlit (`.streamlit/config.toml`)
Tema monokrom hitam–putih diatur langsung di level konfigurasi agar rapi tanpa CSS hack berlebihan:

```toml
[theme]
base = "light"
primaryColor = "#0A0A0A"
backgroundColor = "#FFFFFF"
secondaryBackgroundColor = "#F5F5F5"
textColor = "#0A0A0A"
font = "sans serif"

[server]
maxUploadSize = 50
headless = false

[browser]
gatherUsageStats = false
```

---

## 3. Struktur Proyek & Pengelolaan File Model dari Google Drive

### 3.1 Rancangan Struktur Folder Deployment
Integrasi ke dalam struktur repositori `baikal-wildlife-recognition/` yang sudah ada (memanfaatkan modul `src/data/` dan `src/stage3/` secara langsung tanpa duplikasi logika):

```text
baikal-wildlife-recognition/
├── .streamlit/
│   └── config.toml                 # Konfigurasi tema hitam-putih & maxUploadSize
├── app.py                          # Entrypoint utama aplikasi Streamlit
├── configs/
│   ├── preprocess_v1.yaml          # Konstanta geometri, letterbox (384, pad=114), & kelas
│   └── stage2_v1.yaml              # Nama backbone, img_size, dropout, & konfigurasi model
├── models/                         # (Di-gitignore!) Tempat menyimpan bobot model lokal
│   └── stage2_v1/
│       ├── M1_XGBoost/
│       │   ├── xgb_model.json      # 3.7 MB
│       │   └── visual_pca.pkl      # 407.6 KB
│       ├── M2a_ConvNeXtV2_Tiny/
│       │   └── best_model.pt       # 106.4 MB
│       └── M2b_DINOv2_Base/
│           └── best_model.pt       # 328.5 MB
├── scripts/
│   └── download_models.py          # Script CLI untuk mengunduh bobot dari Google Drive
├── src/
│   ├── data/
│   │   ├── geometry.py             # Dipakai ulang: crop_path_a, strip_bottom_path_b, letterbox
│   │   └── features.py             # Dipakai ulang: compute_quality_features (10 fitur tabular)
│   ├── stage2/
│   │   └── dl_model.py             # Dipakai ulang: UnifiedDualPathClassifier
│   ├── stage3/
│   │   └── aggregation.py          # Dipakai ulang: SimpleSequenceAggregator & Temperature Scaling
│   └── deploy/                     # Modul baru khusus inference & orchestrator Streamlit
│       ├── __init__.py
│       ├── model_loader.py         # Download check + pemuatan bobot (@st.cache_resource)
│       ├── preprocessing.py        # Deteksi opsional MDV6 + preprocessing Path_A/Path_B + tensor
│       └── inference.py            # Orkestrasi M1 + M2a + M2b + Stage 3 Aggregation
└── requirements-deploy.txt         # Dependensi khusus deployment lokal
```

> **Penting:** Tambahkan `models/` ke `.gitignore` agar file checkpoint `.pt` (~435 MB total) **tidak ikut ter-commit** ke GitHub.

### 3.2 Mekanisme Pemanggilan & Pengelolaan File Model dari Google Drive
File bobot di Google Drive (`baikal_rare_species/stage2_runs/v1/`) sudah teridentifikasi ID-nya:

| Artefak | Ukuran | Google Drive File ID | Tujuan Lokal (`models/stage2_v1/...`) |
| :--- | ---: | :--- | :--- |
| `M2a_ConvNeXtV2_Tiny/best_model.pt` | `106.4 MB` | `1ROuFTICPC-Cr6tfbjDMNNqAm1wChZpoL` | `M2a_ConvNeXtV2_Tiny/best_model.pt` |
| `M2b_DINOv2_Base/best_model.pt` | `328.5 MB` | `1yVufL3TN-oCTxolrHJPWiKR7HLD6hoRg` | `M2b_DINOv2_Base/best_model.pt` |
| `M1_XGBoost/xgb_model.json` | `3.7 MB` | `1JW6WtikUX0xsbpUGTMDDQopv72n3sQ4_` | `M1_XGBoost/xgb_model.json` |
| `M1_XGBoost/visual_pca.pkl` | `407.6 KB` | `15uAuTnQuLqvczSecW9vqmBBELfs1aSjt` | `M1_XGBoost/visual_pca.pkl` |

**Alur Pengelolaan Model (Download-Once + Memory Cache):**
1. **Unduh sekali ke disk lokal (bukan tiap kali web dibuka):**
   - Jalankan `python scripts/download_models.py` (atau otomatis dipanggil oleh `model_loader.py` **hanya jika file lokal belum ada**).
   - File `.pt` diunduh **satu kali** ke `models/stage2_v1/` dengan verifikasi ukuran file / atomicity (`.tmp` → rename) agar tidak ada file korup.
   - Jangan melakukan download dari Google Drive di setiap *session* atau *rerun* Streamlit karena mengunduh ~440 MB akan membuat web sangat lambat.
2. **Muat ke RAM sekali dengan `@st.cache_resource`:**
   - Pada `app.py`, fungsi `load_inference_bundle()` didekorasi `@st.cache_resource(show_spinner="Memuat model ke memori...")`.
   - Model dimuat dengan `torch.load(..., map_location=device, weights_only=False)` (lalu masuk mode `.eval()`), sehingga interaksi tombol/slider/unggah foto berikutnya berjalan instan tanpa reload model dari disk.
3. **Inspeksi Struktur Checkpoint Sebelum Implementasi:**
   - Pastikan membaca format dictionary di dalam `best_model.pt` (mis. key `"model_state_dict"` vs `"state_dict"` vs raw `state_dict`, serta `"norm_mean"`/`"norm_std"` atau membaca konfigurasi `timm.data.resolve_model_data_config`) dan isi `visual_pca.pkl` (`scaler` + `pca`) saat fase awal implementasi.

---

## 4. Rancangan UI & UX Web Streamlit (Minimalis Hitam–Putih)

### 4.1 Prinsip Desain Visual
- **Palet Warna Monokrom Ketat:**
  - Background utama: `#FFFFFF` (Putih bersih)
  - Background kartu / panel sekunder: `#F5F5F5` (Abu sangat muda)
  - Teks utama & aksen aktif: `#0A0A0A` (Hitam pekat)
  - Teks sekunder / keterangan: `#525252` (Abu gelap)
  - Garis batas (*border* tipis 1px): `#E5E5E5`
  - **Tanpa warna mencolok atau gradasi ramai.** Penekanan hanya memakai ketebalan font (*bold/semibold*), garis pemisah tegas, dan blok hitam-putih kontras tinggi (misal *badge* hasil prediksi berlatar `#0A0A0A` dengan teks `#FFFFFF`).
- **Tipografi & Ruang Kosong (*Whitespace*):** Maksimal 2 kolom utama (`[1, 1.35]` rasio lebar), margin lega, tanpa *sidebar* penuh widget yang tidak perlu.

### 4.2 Wireframe & Tata Letak Antarmuka

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│  BAIKAL WILDLIFE RECOGNITION                                                 │
│  Klasifikasi Spesies Camera Trap · Dual-Path Ensemble (ConvNeXtV2 + DINOv2 + XGB) │
├──────────────────────────────────────┬───────────────────────────────────────┤
│  PANEL KIRI: INPUT & PREPROCESSING   │  PANEL KANAN: HASIL PREDIKSI          │
│                                      │                                       │
│  Mode Unggah:                        │  ┌─────────────────────────────────┐  │
│  (•) Single Photo  ( ) Burst (Multi) │  │ [BADGE HITAM]  LYNX · 94.2%     │  │
│                                      │  │ Status: High Confidence / Rare  │  │
│  ┌────────────────────────────────┐  │  └─────────────────────────────────┘  │
│  │  Drag & Drop Foto (.jpg/.png)  │  │                                       │
│  │  [st.file_uploader]            │  │  Distribusi Probabilitas (Top Classes)│
│  └────────────────────────────────┘  │  lynx       ██████████████████ 94.2% │
│                                      │  badger     █                  3.1%  │
│  Opsi Preprocessing (Expander):      │  no_animals ▏                  1.4%  │
│  [x] Deteksi ROI otomatis (jika ada) │                                       │
│  [ ] Paksa Path_B (Full-Frame Cepat) │  Rincian Suara Model (Calibrated):    │
│                                      │  • ConvNeXtV2 (T=1.95) : lynx (95.1%) │
│  [ Tombol Hitam: Jalankan Prediksi ] │  • DINOv2     (T=2.08) : lynx (93.8%) │
│                                      │  • XGBoost    (Tab+PCA): lynx (93.7%) │
│  ──────────────────────────────────  │                                       │
│  Preview Input & Hasil Crop/Letterbox│  ───────────────────────────────────  │
│  [ Foto Asli ]   [ Input 384×384 ]   │  (Jika Mode Burst): Tabel Per-Frame   │
│  Rute: Path_A | IR: False | Blur: OK │  Frame 1..N + Rata-rata Burst Pooling │
└──────────────────────────────────────┴───────────────────────────────────────┘
```

### 4.3 Pengalaman Pengguna (UX Flow)
1. **Mode Single Photo vs Burst:**
   - Saat pengguna mengunggah **1 foto**, sistem otomatis menganggapnya burst berukuran 1 (`frame_count = 1`) dan langsung menampilkan prediksi foto tersebut.
   - Saat pengguna memilih mode **Burst** dan mengunggah **beberapa foto** dari kejadian kamera yang sama, seluruh foto diproses berurutan dengan `st.progress(...)`, lalu Stage 3 `SimpleSequenceAggregator` menggabungkannya menjadi **1 prediksi kejadian (Burst)** sekaligus menampilkan breakdown tiap frame di bawahnya.
2. **State Management:** Tidak langsung menjalankan inferensi berulang saat pengguna hanya membuka *expander* atau mengganti tab detail — gunakan tombol eksplisit **"Jalankan Prediksi"** (atau simpan hasil ke `st.session_state` berdasarkan hash file yang diunggah).

---

## 5. Alur Upload Gambar, Mekanisme Inference, & Rancangan Output Prediksi

### 5.1 Alur End-to-End (Upload → Preprocessing → Stage 2 → Stage 3 → Output)

```mermaid
flowchart TD
    A["1. Upload Foto (st.file_uploader)<br/>Single atau Multi-Photo Burst"] --> B["2. Decode RGB PIL & Deteksi Opsional<br/>(MDV6-yolov10-e atau Fallback Path_B)"]
    B -->|"Deteksi conf >= 0.15"| C1["Path_A: Crop BBox + Margin 18%<br/>Letterbox 384x384 (pad=114)"]
    B -->|"conf < 0.15 / Fallback"| C2["Path_B: Potong Strip Bawah 10%<br/>Letterbox 384x384 (pad=114)"]
    C1 --> D["3. Ekstrak 10 Fitur Kualitas & ROI<br/>(src/data/features.py)"]
    C2 --> D
    D --> E1["M2a ConvNeXtV2_Tiny<br/>Input 384x384 -> Logit_DL1"]
    D --> E2["M2b DINOv2_Base<br/>Input 378x378 -> Logit_DL2"]
    D --> E3["M1 XGBoost<br/>Frozen DINOv2 PCA(128) + 10 Tabular -> Prob_XGB"]
    E1 --> F["4. Stage 3 Kalibrasi & Frame Avg<br/>p_dl1 = softmax(Logit_DL1 / 1.9453)<br/>p_dl2 = softmax(Logit_DL2 / 2.0782)<br/>p_frame = (p_dl1 + p_dl2 + p_xgb) / 3"]
    E2 --> F
    E3 --> F
    F --> G["5. Stage 3 Burst Sequence Pooling<br/>p_burst = mean(p_frame untuk semua frame)"]
    G --> H["6. Output UI Minimalis<br/>Top-1 Spesies + Confidence + Alert +<br/>Distribusi Kelas + Per-Model Breakdown"]
```

### 5.2 Detail Implementasi Preprocessing (`src/deploy/preprocessing.py`)
Agar distribusi citra di web **konsisten 100% dengan data latih** (*no train-serve skew*), langkah preprocessing harus mengikuti `configs/preprocess_v1.yaml` dan `src/data/geometry.py`:
1. **Validasi & Konversi:** Baca `UploadedFile` (`BytesIO`) via `ImageOps.exif_transpose(Image.open(...)).convert("RGB")`.
2. **Routing Dual-Path:**
   - **Jalur Best Practice (jika MegaDetector `MDV6-yolov10-e` aktif):** jalankan detektor; jika ada deteksi hewan dengan `conf >= 0.15` → masuk **`Path_A`** (crop bbox dengan `path_a_margin = 0.18`), jika tidak → masuk **`Path_B`** (potong `path_b_bottom_strip = 0.10` agar *timestamp* kamera tidak mengganggu).
   - **Jalur Ringan CPU (Fallback jika MegaDetector dimatikan/tidak terpasang):** seluruh gambar masuk **`Path_B`** (potong strip bawah `10%`, `is_path_a = False`, fitur bbox = `0.0`).
3. **Letterbox & Normalisasi:**
   - *Letterbox* rasio aspek tetap ke `384×384` dengan `pad_value = 114` untuk **`M2a_ConvNeXtV2_Tiny`**, dan *resize* ke `378×378` untuk **`M2b_DINOv2_Base`** serta ekstraktor *frozen* **`M1_XGBoost`**.
   - Normalisasi channel memakai mean/std ImageNet `(0.485, 0.456, 0.406)` / `(0.229, 0.224, 0.225)` (atau `resolve_model_data_config` sesuai `dl_model.py`).
4. **Ekstraksi 10 Fitur Tabular (`compute_quality_features`):**
   - Menghitung `is_path_a`, `det_conf_raw`, `det_conf_effective`, `bbox_area_ratio`, `bbox_aspect_ratio`, `bbox_edge_margin`, `is_ir_grayscale`, `mean_luminance`, `laplacian_sharpness`, `local_contrast` sebelum kompresi ulang.

### 5.3 Mengapa Output Model Dirancang Seperti Ini? (Analisis Tugas & Cara Kerja Model)
Model mengerjakan **klasifikasi multi-kelas terkalibrasi pada citra *camera trap* (8 kelas, *long-tail*, dengan opsi sekuens *burst*)**. Karena itu, menampilkan sekadar nama label (`"deer"`) **tidak cukup** — baik secara teknis maupun untuk pengguna lapangan/ekologi. Output yang paling sesuai harus mencakup **5 lapisan informasi**:

1. **Prediksi Utama (Top-1 Species) + Probabilitas Terkalibrasi (`%`):**
   - Dihitung dari hasil **Stage 3 (`p_burst` / `p_frame`)** setelah *Temperature Scaling* ($T_a = 1.9453$, $T_b = 2.0782$).
   - **Mengapa penting:** tanpa *Temperature Scaling*, model DL sering mengeluarkan skor `99.99%` meski salah; setelah kalibrasi, persentase keyakinan mencerminkan peluang kebenaran nyata (`Log_Loss = 0.0866` pada `Test`).
2. **Indikator Status & Alert Konservasi (Sederhana, Tanpa Fuzzy):**
   - **Label Spesies Langka (`Rare Species`):** penanda khusus jika prediksi masuk `wolf`, `lynx`, `badger`, atau `hare` (karena prioritas konservasi).
   - **Indikator Keyakinan / Konflik Model:**
     - Jika `confidence >= 0.75` dan ketiga model sepakat → status **`Keyakinan Tinggi`**.
     - Jika `confidence < 0.75` atau `M1`, `M2a`, `M2b` memilih kelas berbeda → status **`Perlu Verifikasi Manual`** (karena prediksi meragukan / gambar gelap/terpotong).
   - **Penanganan Kelas `no_animals`:** Jika `no_animals` menang, tampilkan keterangan jelas *"Tidak Terdeteksi Satwa (Frame Kosong / Background)"* agar pengguna tidak bingung mengira itu spesies hewan.
3. **Distribusi Probabilitas Antar-Kelas (Bar Chart Monokrom):**
   - Menampilkan peluang seluruh 8 kelas (atau Top-4 teratas + lainnya) dengan bar hitam–abu horizontal agar pengguna melihat seberapa jauh margin juara 1 dibanding kandidat ke-2 (mis. `wolf` 52% vs `deer` 41% menunjukkan gambar ambigu).
4. **Transparansi Suara 3 Model (`M2a ConvNeXtV2`, `M2b DINOv2`, `M1 XGBoost`):**
   - Tabel ringkas menampilkan tebakan masing-masing model beserta probabilitasnya. Ini langsung memperlihatkan nilai tambah arsitektur Stage 2–3 proyekmu (misalnya saat `ConvNeXtV2` dan `DINOv2` ragu pada objek kecil di semak, `XGBoost` membantu lewat fitur deteksi & embedding).
5. **Visualisasi Preprocessing & Metadata Kualitas Citra (Plus Tabel Burst):**
   - Menampilkan foto asli berdampingan dengan citra hasil *crop/letterbox* yang benar-benar dilihat model, status rute (`Path_A` / `Path_B`), mode kamera (`IR Malam` vs `RGB Siang`), dan skor ketajaman (*Laplacian sharpness*).
   - Pada mode **Multi-Photo (Burst)**, ditambahkan tabel per-frame (prediksi tiap frame → hasil *Burst Simple Average*).

---

## 6. Penjelasan Mekanisme Pruning Data Training pada Stage 0

Data mentah *camera trap* memiliki **ketimpangan kelas ekstrem (*long-tail*)**: pada populasi aktif Stage 1 (`35.923` citra), rasio kelas terbanyak terhadap tersedikit mencapai `65,2x`, dan di `train` awal (`26.665` citra) mencapai **`73,3x`** (`no_animals = 10.114`, `deer = 6.949`, `bear = 5.235`, sedangkan `wolf = 138`, `lynx = 290`). Selain itu, banyak frame dalam satu *mega-burst* berulang secara identik (mis. satu beruang diam di depan kamera selama ratusan frame), serta keterbatasan waktu/kuota GPU Colab T4 yang ideal pada **`14.000–16.000` citra latih**.

Mekanisme *pruning* Stage 0 diimplementasikan di `src/stage0/manifest.py` (`prune_keep()`) dan terdokumentasi di `IMPORTANT.md` §2 dengan **2 tahap pemangkasan khusus `train` saja** (**`val` 3.678 citra dan `test` 5.580 citra TIDAK PERNAH di-prune** agar evaluasi tetap jujur dan realistis):

### 6.1 Tahap 1 Pruning: Filter Rescue Confidence Rendah (`-110` frame)
- **Aturan:** Membuang frame di `train` (selain `no_animals`) yang berasal dari detektor rescue `mdv6_yolov10_e` dengan kepercayaan rendah **`0.15 <= max_animal_conf < 0.30`**.
- **Alasan:** Audit visual membuktikan rentang ini didominasi *false positive* (ranting, batu, pantulan tepi IR malam) yang terlanjur masuk jalur *crop* `Path_A`. Jika dibiarkan, model akan belajar mengasosiasikan tekstur latar kosong dengan label spesies satwa.
- **Pengecualian:** `no_animals` dengan `conf >= 0.15` **tetap dipertahankan** karena justru menjadi *hard negatives* berharga untuk melatih model membedakan latar belakang yang mirip hewan.
- **Hasil:** `26.665` `train` awal → `-110` frame → **`26.555` `train` layak (`eligible`)**.

### 6.2 Tahap 2 Pruning: GDP-CT Two-Stage Water-Filling (`R_prune = 40%`, `-10.622` frame)
Mengadaptasi metode **GDP-CT** (*Grouped Data Pruning for Camera Trap*, Sha et al., 2026) dengan rasio pangkas `DEFAULT_PRUNE_RATIO = 0.40`:
1. **Target total:** mempertahankan `60% × 26.555 = 15.933` citra di `train`.
2. **Alokasi kuota per kelas (Stage 1 Water-Filling):**
   - Menjaga kelas langka (`wolf 127`, `lynx 290`, `badger 616`, `hare 1.592`, `boar 1.682`) **100% utuh (`drop_gdpct = 0`)** karena semuanya berada di bawah batas air $\tau_C = 3.875$.
   - Memangkas hanya 3 kelas mayoritas agar seimbang di batas **`~3.875`**: `bear` (`5.234 → 3.875`), `deer` (`6.900 → 3.875`), dan `no_animals` (`10.114 → 3.876`).
3. **Pembagian rute khusus `no_animals` (`60% Path_A / 40% Path_B`):**
   - Karena stok `Path_A` (*hard negatives*) pada `no_animals` melebihi kuota kelasnya, kuota `3.876` dibagi paksa **`60% Path_A` (~2.326)** dan **`40% Path_B` (~1.550)** via `_allocate_no_animals_routes()`. Ini mencegah *empty full-frame* (`Path_B`) hilang total dari data latih.
4. **Alokasi kuota per burst & pemilihan frame (`_spread_top`):**
   - Kuota kelas dibagi ke tiap `burst_group_id` lewat Stage 2 Water-Filling (`_keep_by_burst_quota`).
   - Burst kecil tetap utuh 100%; mega-burst yang melebihi kuota dipangkas oleh `_spread_top(group, k)`: frame diurutkan menurut urutan waktu/baris asli (`seq_idx`), dibagi menjadi $k$ potongan waktu sama panjang, lalu diambil **1 frame dengan `max_animal_conf` tertinggi** dari tiap potongan.

### 6.3 Pengaruh Pruning terhadap Proses Training Model
| Dampak | Penjelasan |
| :--- | :--- |
| **Menekan dominasi kelas mayoritas** | Rasio ketimpangan `max/min` di `train` turun drastis dari **`73,3x` → `30,5x`**, sehingga gradien tidak didominasi oleh foto berulang `deer` dan `no_animals` (sisa ketimpangan `30,5x` ditangani lagi di Stage 2 lewat *Logit Adjustment Loss*). |
| **Menjaga 100% data kelas langka** | Seluruh **5 kelas ekor** tidak kehilangan satu pun sampel dari GDP-CT (`drop_gdpct = 0`). |
| **Mengurangi redundansi mega-burst tanpa merusak variasi** | `_spread_top` mengambil perwakilan merata sepanjang durasi *burst* (bukan cuma 1 titik waktu) dengan deteksi paling jelas. |
| **Efisiensi waktu & biaya GPU** | Dataset latih menyusut `40%` (`26.665 → 15.933` citra) sehingga training `ConvNeXtV2` & `DINOv2` muat dan cepat di Colab T4 tanpa mengorbankan *Macro-F1* atau *Rare-Class Recall*. |

---

## 7. Penjelasan Mekanisme *Water-Filling* (`water_fill_keep`)

### 7.1 Di Mana *Water-Filling* Diterapkan?
Diimplementasikan secara eksak pada fungsi `water_fill_keep(counts, target_keep)` di `src/stage0/manifest.py` (baris 56–82) dan diterapkan pada **dua tingkatan berturut-turut** saat *pruning* `train`:
1. **Tingkat 1 — Alokasi Kuota Antar-Kelas ($\tau_C$):** Memastikan total seluruh kelas tepat `15.933` citra dengan membatasi kelas mayoritas tanpa menyentuh kelas kecil/langka.
2. **Tingkat 2 — Alokasi Kuota Antar-Burst dalam Satu Kelas ($\tau_P^c$):** Untuk setiap kelas mayoritas yang harus dipangkas (dan per rute `Path_A`/`Path_B` pada `no_animals`), kuota kelas tersebut dibagi lagi ke tiap `burst_group_id` sehingga **burst pendek tetap utuh 100%** dan hanya **mega-burst** yang dipangkas.

### 7.2 Analogi & Cara Kerja Algoritma (`Exact Integer Water-Filling`)
Bayangkan setiap kelompok (kelas atau burst) adalah **sebuah gelas/bejana dengan ketinggian maksimum = jumlah datanya ($n_g$)**. Kita punya air sebanyak `target_keep` untuk dituangkan secara **merata ke semua gelas**:
1. Urutkan seluruh kelompok dari jumlah data **terkecil ke terbesar** ($n_{(1)} \le n_{(2)} \le \dots \le n_{(G)}$).
2. Jika seluruh gelas digabung kapasitasnya masih $\le$ `target_keep`, semua data disimpan 100%.
3. Iterasi dari kelompok terkecil ke terbesar:
   - Misal tersisa `left` kelompok dan sisa kuota `remaining`.
   - **Cek apakah kelompok saat ini muat penuh di bawah tinggi rata-rata:** jika `count * left <= remaining`, kelompok tersebut **diambil 100% utuh** (`kept[key] = count`), lalu `remaining -= count`.
   - **Begitu bertemu kelompok yang melebihi batas rata-rata (`count * left > remaining`):** sisa kuota `remaining` dibagi rata ke semua `left` kelompok yang tersisa (`base, extra = divmod(remaining, left)`). Sebanyak `extra` kelompok terakhir mendapat `base + 1`, sisanya mendapat `base` (sehingga jumlah totalnya **persis sama dengan `target_keep`**, tanpa galat pembulatan!).

### 7.3 Contoh Numerik Nyata pada Dataset Baikal (Tingkat Kelas)
Dengan total `26.555` citra `train` layak dan target `15.933` (`60%`):
1. Urutan terkecil: `wolf (127)`, `lynx (290)`, `badger (616)`, `hare (1.592)`, `boar (1.682)`.
   - Saat cek `wolf`: $127 \times 8 = 1.016 \le 15.933$ → **`wolf` ambil penuh `127`**, sisa `15.806`.
   - Begitu seterusnya hingga `boar`: seluruh **5 kelas ekor** lolos syarat sehingga **100% utuh**!
2. Sisa kuota setelah 5 kelas ekor: $15.933 - (127+290+616+1.592+1.682) = \mathbf{11.626}$ untuk **`left = 3`** kelas mayoritas (`bear 5.234`, `deer 6.900`, `no_animals 10.114`).
3. Saat cek `bear`: $5.234 \times 3 = 15.702 > 11.626$ (melampaui tinggi air!).
4. Algoritma membagi rata $11.626 \div 3 = \mathbf{3.875}$ sisa **`1`**:
   - `bear` = **`3.875`**, `deer` = **`3.875`**, `no_animals` = **`3.876`** ($\tau_C = 3.875$). Total persis **`15.933`**.

### 7.4 Peran *Water-Filling* dalam Keseluruhan Pipeline
*Water-filling* menjadi kunci keadilan distribusi data sebelum training Stage 2 dimulai:
- **Anti-Starvation di Level Kelas:** Kelas minoritas (`wolf`, `lynx`, `badger`, `hare`, `boar`) otomatis terlindungi tanpa perlu mengatur *hard-coded threshold* manual satu per satu.
- **Anti-Starvation di Level Burst:** Kejadian kamera singkat (mis. 2–5 frame) tidak terpotong habis, sementara *mega-burst* berdurasi ratusan frame dipangkas proporsional — menjaga keberagaman lokasi, pencahayaan, dan individu satwa pada model Stage 2 (`ConvNeXtV2`, `DINOv2`, `XGBoost`) yang kini akan di-deploy ke Streamlit.

---

## 8. Tahapan Implementasi (Roadmap)

### Fase 1: Persiapan Environment & Pengelolaan Bobot Model
1. Buat `requirements-deploy.txt` berisi dependensi deployment lokal (`streamlit>=1.40`, `torch`, `torchvision`, `timm>=1.0`, `xgboost>=2.0`, `scikit-learn>=1.4`, `numpy`, `pandas`, `Pillow`, `PyYAML`, `gdown>=5.2`).
2. Tambahkan `models/` ke `.gitignore`.
3. Instal paket ke `.venv` lokal (`baikal-wildlife-recognition\.venv\Scripts\python.exe -m pip install -r requirements-deploy.txt`).
4. Buat `scripts/download_models.py` untuk mengunduh ke-4 artefak Stage 2 dari Google Drive (`best_model.pt` M2a, `best_model.pt` M2b, `xgb_model.json`, `visual_pca.pkl`) ke `models/stage2_v1/` dan verifikasi ukuran/integritasnya.
5. Inspeksi struktur kunci `best_model.pt` dan `visual_pca.pkl` secara langsung agar kode loader 100% cocok dengan format hasil training Colab.

### Fase 2: Pembangunan Modul Backend Deployment (`src/deploy/`)
1. **`src/deploy/model_loader.py`:** Muat `configs/preprocess_v1.yaml` dan `configs/stage2_v1.yaml`, bangun `UnifiedDualPathClassifier` untuk `M2a` & `M2b`, muat backbone frozen `DINOv2` + `visual_pca.pkl` + `xgb_model.json` untuk `M1`, serta set nilai kalibrasi `T_a = 1.9453` dan `T_b = 2.0782` (bisa dibaca dari file config/json).
2. **`src/deploy/preprocessing.py`:** Bungkus fungsi `src/data/geometry.py` dan `src/data/features.py` untuk menerima `PIL.Image` dari `st.file_uploader`, menjalankan deteksi opsional (atau fallback `Path_B`), membuat gambar preview ROI/letterbox, dan menghasilkan tensor PyTorch + vektor 10 fitur tabular.
3. **`src/deploy/inference.py`:** Jalankan forward pass `M2a`, `M2b`, `M1` untuk setiap foto, teruskan `logits_dl1`, `logits_dl2`, dan `probs_xgb` ke `SimpleSequenceAggregator` (`src/stage3/aggregation.py`) untuk mendapatkan skor frame & hasil *Burst Pooling*.

### Fase 3: Pembuatan Antarmuka Web Streamlit Minimalis
1. Buat `.streamlit/config.toml` dengan tema hitam–putih bersih (`#FFFFFF`, `#0A0A0A`, `#F5F5F5`).
2. Buat `app.py` dengan `@st.cache_resource` untuk resource model, mode unggah **Single Photo** & **Burst (Multi-Photo)**, tombol aksi prediksi, badge hasil kontras tinggi, chart distribusi probabilitas 8 kelas, tabel breakdown 3 model, serta perbandingan preview foto asli vs citra hasil preprocessing.

### Fase 4: Pengujian & Validasi Konsistensi
1. Uji *sanity check* keselarasan inference pipeline terhadap beberapa sampel nyata dari dataset (`val`/`test`) untuk memastikan logits/probabilitas yang dihasilkan oleh `src/deploy/` identik dengan output di `data/stage2_runs/v1/`.
2. Uji antarmuka web pada berbagai skenario foto sebelum dinyatakan siap pakai.

---

## 9. Cara Menjalankan, Pengujian, & Checklist Verifikasi Deployment

### 9.1 Perintah Menjalankan di Lokal
```powershell
# 1. Masuk ke root proyek
cd "c:\Users\LAPTOPKU\KULIAH\KULIAH SMT 3\fp-datmin\baikal-wildlife-recognition"

# 2. Unduh bobot model dari Google Drive (cukup 1 kali)
.\.venv\Scripts\python.exe scripts\download_models.py

# 3. Jalankan aplikasi web Streamlit
.\.venv\Scripts\streamlit.exe run app.py
```
Aplikasi akan terbuka di browser pada `http://localhost:8501`.

### 9.2 Skenario Pengujian Fungsional & Teknis
1. **Test Reproduktif (Sanity Check Angka):** Jalankan script uji pada 3–5 gambar uji dengan rute yang sama (`Path_B` / `Path_A`), lalu bandingkan hasil `logit_0..7` dan `prob_0..7` terhadap file Parquet Stage 2 untuk memastikan tidak ada perbedaan normalisasi channel (`RGB` vs `BGR`), urutan kelas (`0..7`), atau resolusi (`384` vs `378`).
2. **Test Single Photo:** Unggah 1 foto satwa siang (`RGB`) → pastikan tampil gambar input + gambar hasil letterbox, Top-1 spesies, bar probabilitas 8 kelas, dan tabel suara `M2a`, `M2b`, `M1`.
3. **Test Foto Malam (IR Grayscale):** Unggah foto *camera trap* hitam-putih malam → pastikan metadata menampilkan `is_ir_grayscale = True` dan tidak error saat di-konversi ke 3-channel tensor.
4. **Test Foto Kosong (`no_animals`):** Unggah foto latar hutan kosong → pastikan sistem menampilkan status tidak terdeteksi satwa secara rapi.
5. **Test Multi-Photo / Burst:** Unggah 3–5 foto beruntun → pastikan *progress bar* berjalan, hasil gabungan `Burst Simple Average` tampil di atas, dan tabel detail per-frame muncul di bawah.
6. **Test Cache & Stabilitas Memori:** Klik tombol / ubah tab tampilan setelah prediksi → pastikan model **tidak di-load ulang** (waktu respons < 0,2 detik) dan pemakaian RAM tetap stabil.

### 9.3 Checklist Verifikasi Sebelum Selesai
- [ ] Seluruh 4 file bobot model Stage 2 berhasil diunduh ke `models/stage2_v1/` dan folder `models/` masuk `.gitignore`.
- [ ] Tema Streamlit tampil bersih hitam–putih sesuai `.streamlit/config.toml`.
- [ ] `SimpleSequenceAggregator` dari `src/stage3/aggregation.py` dipakai langsung dengan suhu kalibrasi teruji (`T_a = 1.9453`, `T_b = 2.0782`).
- [ ] Seluruh fitur `Single Photo`, `Multi-Photo (Burst)`, serta 5 kasus uji di bagian 9.2 berjalan tanpa *error* atau *memory leak*.

---

## 10. Rencana Deployment ke Live Server Gratis (Akses Publik)

Bagian ini membahas pemilihan platform *hosting* gratis yang aman untuk model *deep learning* PyTorch (~2,5–3,5 GB RAM), strategi penyimpanan bobot model di server, konfigurasi *container*, serta langkah *deploy* sampai aplikasi bisa diakses lewat URL publik.

### 10.1 Perbandingan Platform Hosting Gratis

Mengacu pada dokumentasi resmi Streamlit (`/streamlit/docs`) dan spesifikasi *free tier* Hugging Face Spaces:

| Platform | Spesifikasi Free Tier | Kecocokan untuk Full Pipeline (~2,5–3,5 GB RAM) | Catatan Teknis & Batasan |
| :--- | :--- | :--- | :--- |
| **Hugging Face Spaces (`CPU Basic`, Docker SDK)** — **Rekomendasi Utama** | **2 vCPU**, **16 GB RAM**, **50 GB disk sementara**, `$0/jam` | **Sangat Cocok** — kapasitas 16 GB RAM jauh di atas kebutuhan memori 3 model | Akun HF harus terverifikasi email; Space gratis otomatis *sleep* setelah ~48 jam tidak diakses dan bangun otomatis saat URL dibuka kembali |
| **Streamlit Community Cloud** (`share.streamlit.io`) | **0,078–2 vCPU**, **690 MB min – 2,7 GB maks RAM**, **50 GB storage** | **Berisiko OOM** (*"gone over its resource limits"*) jika memuat `M2a` + `M2b` + `M1` sekaligus | Sangat cocok jika aplikasi menyediakan **Lite Mode** (hanya memuat 1 model terbaik `M2a_ConvNeXtV2_Tiny` `106,4 MB`) |
| **Cloudflare Quick Tunnel** *(Opsional untuk Demo)* | Berjalan di laptop lokal, diekspos ke HTTPS publik sementara | **Cocok untuk Demo Singkat** | Tidak butuh server cloud; URL aktif selama terminal laptop & `cloudflared` menyala (`cloudflared tunnel --url http://localhost:8501`) |

> **Kesimpulan Pilihan:** Untuk menjalankan **Full Pipeline** secara **gratis dan 24/7 publik**, gunakan **Hugging Face Spaces (`CPU Basic`, Docker SDK)**. Jika suatu saat ingin meminimalkan setup container dan cukup memakai 1 model (`M2a_ConvNeXtV2_Tiny`), **Streamlit Community Cloud** bisa dipakai sebagai alternatif.

### 10.2 Strategi Penyimpanan & Unduh Bobot Model di Live Server

1. **Jangan unduh langsung dari Google Drive di IP server cloud:**
   - File besar seperti `M2b_DINOv2_Base/best_model.pt` (`328,5 MB`) sering terkena *rate limit* IP bersama atau halaman konfirmasi *virus scan* Google Drive saat diunduh otomatis dari container server.
2. **Best Practice Gratis — Hugging Face Model Repository:**
   - Buat 1 **Model Repo** gratis di Hugging Face (mis. `<username>/baikal-wildlife-models`, bisa *Public* atau *Private*) dan unggah keempat file bobot (`M2a_ConvNeXtV2_Tiny/best_model.pt`, `M2b_DINOv2_Base/best_model.pt`, `M1_XGBoost/xgb_model.json`, `M1_XGBoost/visual_pca.pkl`) ke sana.
   - Pada `src/deploy/model_loader.py`, gunakan `huggingface_hub.hf_hub_download()` sebagai sumber utama di server (cepat, *unlimited bandwidth*, otomatis ter-cache di container), dan pertahankan `gdown` (Google Drive) sebagai *fallback* lokal.
   - Jika Model Repo dibuat *Private*, simpan **`HF_TOKEN`** (token read-only) di **Space Settings → Variables and secrets** (jangan pernah menuliskan token di kode atau Git).

### 10.3 Konfigurasi File untuk Hugging Face Spaces (Docker SDK)

Di Hugging Face Spaces, **Docker SDK** memakai port standar **`7860`** dan berjalan sebagai user non-root (`uid=1000`). Struktur konfigurasi mengikuti panduan resmi Streamlit Docker (`/streamlit/docs/content/deploy/tutorials/docker.md`):

#### A. Header YAML pada `README.md` (Khusus Root Repo HF Space)
```yaml
---
title: Baikal Wildlife Recognition
emoji: 🐾
colorFrom: gray
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---
```

#### B. `Dockerfile` (Optimized CPU Build)
Memakai wheel **PyTorch CPU** (`--index-url https://download.pytorch.org/whl/cpu`) agar ukuran *image* container ramping (~800 MB, bukan >3 GB versi CUDA) sehingga build di server gratis jauh lebih cepat:

```dockerfile
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/home/user/.cache/huggingface \
    TORCH_HOME=/home/user/.cache/torch \
    MPLCONFIGDIR=/home/user/.cache/matplotlib

WORKDIR /app

# Dependensi sistem minimal untuk healthcheck & paket Python
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# User non-root standar Hugging Face Spaces (uid 1000)
RUN useradd -m -u 1000 user && mkdir -p /app /home/user/.cache && chown -R user:user /app /home/user

# Instal PyTorch CPU dulu agar layer ter-cache, lalu dependensi deploy lainnya
COPY requirements-deploy.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements-deploy.txt

COPY --chown=user:user . .

USER user

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD curl --fail http://localhost:7860/_stcore/health || exit 1

ENTRYPOINT ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true"]
```

> **Catatan `requirements-deploy.txt` untuk server:** saat *build* Docker di atas, pisahkan `torch` & `torchvision` dari `requirements-deploy.txt` (atau buat `requirements-space.txt` tanpa `torch`/`torchvision`) supaya `pip` tidak mengunduh ulang wheel CUDA raksasa setelah PyTorch CPU terpasang. Tambahkan juga `huggingface_hub>=0.25` untuk mengunduh bobot dari HF Model Repo.

#### C. Konfigurasi `.streamlit/config.toml` untuk Live Server
Tambahkan pengaturan server produksi di bawah bagian `[theme]` yang sudah ada pada §2.2:

```toml
[server]
maxUploadSize = 50
headless = true
enableCORS = false
enableXsrfProtection = false

[browser]
gatherUsageStats = false
```
*(Opsi `enableCORS = false` dan `enableXsrfProtection = false` mencegah kendala upload file saat aplikasi dirender di dalam `iframe` Hugging Face Spaces).*

### 10.4 Tahapan Deployment Step-by-Step hingga Publik

1. **Siapkan Akun & Model Repo di Hugging Face:**
   - Daftar/login ke `huggingface.co` dan pastikan email sudah terverifikasi.
   - Buat **New Model** (mis. `<username>/baikal-wildlife-models`) → unggah 4 file bobot (`M2a_ConvNeXtV2_Tiny/best_model.pt`, `M2b_DINOv2_Base/best_model.pt`, `M1_XGBoost/xgb_model.json`, `M1_XGBoost/visual_pca.pkl`).
2. **Buat Space Baru:**
   - Buka **New Space** → isi nama Space (mis. `baikal-wildlife-recognition`), pilih **SDK: Docker** (template *Blank*), dan pilih hardware **CPU basic · 2 vCPU · 16 GB RAM · Free**.
3. **Siapkan File Deployment di Branch/Repo Space:**
   - Pastikan file berikut ada: `app.py`, `src/`, `configs/`, `.streamlit/config.toml`, `Dockerfile`, `requirements-space.txt`, dan `README.md` (dengan header YAML HF Space).
   - Pastikan `models/`, `data/`, `.venv/`, dan `outputs/` tidak ikut ter-push ke repo Space (atur di `.gitignore`).
4. **Atur Environment Variables / Secrets (di Settings Space):**
   - Tambahkan variabel `HF_MODEL_REPO=<username>/baikal-wildlife-models` (dan `HF_TOKEN` sebagai *Secret* hanya jika Model Repo diset *Private*).
5. **Push & Pantau Build Container:**
   - `git push` ke remote Space (atau hubungkan GitHub Actions sync dari repo GitHub ke HF Space).
   - Buka tab **Logs** di halaman Space dan pantau proses build Docker hingga status berubah menjadi **`Running`** dan endpoint `/_stcore/health` merespons `ok`.
6. **Verifikasi Live Server:**
   - Akses URL publik Space (`https://<username>-<space-name>.hf.space`).
   - Cek *cold start* pertama kali (unduh ~440 MB bobot dari HF Model Repo ke `/home/user/.cache/huggingface` + muat ke RAM via `@st.cache_resource` — hanya terjadi saat container baru menyala).
   - Uji unggah 1 foto siang, 1 foto IR malam, 1 foto kosong, dan 1 set *Multi-Photo (Burst)* langsung dari browser HP/laptop lain.

### 10.5 Alternatif: Deployment ke Streamlit Community Cloud (Khusus Lite Mode)

Jika nanti memilih jalur tanpa Docker di **`share.streamlit.io`** (gratis langsung dari repo GitHub):
1. Sediakan flag konfigurasi `DEPLOY_MODE=lite` (env var / `st.secrets["DEPLOY_MODE"]`) agar aplikasi hanya memuat **`M2a_ConvNeXtV2_Tiny` (`106,4 MB`)** + kalibrasi suhu $T_a = 1,9453$, supaya penggunaan RAM tetap aman di bawah batas atas `2,7 GB`.
2. Siapkan di root repo:
   - `requirements.txt` (pakai `--extra-index-url https://download.pytorch.org/whl/cpu` agar tidak mengunduh PyTorch CUDA).
   - `.streamlit/config.toml` (dengan `maxUploadSize = 50`).
   - `packages.txt` (hanya jika ada library sistem Linux Debian tambahan seperti `libgomp1`).
3. Login ke `share.streamlit.io` dengan GitHub → **Create app** → pilih repository, branch, dan *Main file path* `app.py` → masukkan `HF_MODEL_REPO` / `HF_TOKEN` di **Advanced settings → Secrets** → **Deploy**.
