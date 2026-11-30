Arsitektur pemodelan final menggunakan desain **Dual-Path Two-Stage Recognition Pipeline** dengan ruang keluaran seragam 8 kelas ($\mathbb{R}^8$) yang ditutup oleh lapisan **Sequence Aggregation** — dengan **Fuzzy Reliability Engine sebagai variabel eksperimen (tanpa vs pakai Fuzzy)** terhadap agregasi *baseline*. Seluruh cabang mempertahankan dimensi *logit* yang identik agar frame yang terdeteksi maupun yang lolos deteksi di dalam satu *burst* (`burst_group_id`) dapat digabungkan langsung pada tahap inferensi.

![Flowchart Arsitektur Dual-Path](./flowchart_arsitektur.svg)

## 1. Spesifikasi Komponen Arsitektur

| Stage | Modul | Arsitektur / Mekanisme | Input | Output |
| --- | --- | --- | --- | --- |
| **Stage 0** | **Group & Location Reconstruction** | Rekonstruksi `burst_group_id` (IoU $\ge 0{,}50$ & resolusi sama) + `camera_cluster_id` (visual *background clustering*) | `dataset.json` mentah (6 kolom) | *Group-stratified* & *location-disjoint split* |
| **Stage 1** | **Localization & Router** | MegaDetector V6 (`PytorchWildlife`, uji $\tau_{\text{det}} \in \{0{,}10, 0{,}15, 0{,}20\}$) | Citra mentah $I \in \mathbb{R}^{H \times W \times 3}$ | Rute **Path A** (`>=1-det`: ROI + `det_conf`) atau **Path B** (`0-det`) |
| **Augmentasi (Train)** | **BA-Copy-Paste + Sensor Aug** | *Crop-level* harmonisasi latar (*Donor Bank* + *Background Bank*) & `Albumentations` | *Crop* (Path A) / *Full-Frame* (Path B) | Tensor latih teraugmentasi selaras domain RGB/IR |
| **Stage 2A** | **Crop Species Classifier** | Backbone **DINOv3** (atau ConvNeXt V2 / BioCLIP 2) + Linear/MLP Head | *Crop* ROI (+15–20% margin) di-*resize* $384 \times 384$ | *Logit* 8 kelas $z_A \in \mathbb{R}^8$ |
| **Stage 2B** | **0-det Rescue Classifier** | Backbone **DINOv3** (atau ConvNeXt V2) + Linear/MLP Head | *Full-Frame* (strip bawah 10% dipotong) $512 \times 512$ | *Logit* 8 kelas $z_B \in \mathbb{R}^8$ |
| **Stage 3** | **Calibration + Seq-Agg (Ablasi Fuzzy)** | *Temperature Scaling* ($T_A, T_B$) $\rightarrow$ **Baseline Pooling** vs **Sugeno FIS** | $\{z_t, \text{det\_conf}_t, \text{ROI\_qual}_t, r_{\hat{y}}\}_{t \in S}$ | Prediksi final $\hat{y}_{\text{seq}}$ & skor *triage* $s_t$ |

---

## 2. Rincian Desain Pemodelan per Stage

### Stage 0: Rekonstruksi Grup *Burst* & Klaster Lokasi (Pra-Split)

Karena `dataset.json` hanya menyediakan 6 kolom (`image_name`, `object_detection_confidence`, `class`, `height`, `width`, `xyxy`) tanpa `camera_id` maupun `sequence_id`, dua identitas berikut direkonstruksi terlebih dahulu sebelum *splitting*:

* **Rekonstruksi `burst_group_id`:** Mengelompokkan frame berurutan dengan kelas identik, resolusi identik, dan IoU `xyxy[0]` $\ge 0{,}50$ (menghasilkan ~5.449 grup *burst* dari 116.973 citra). Seluruh frame dalam satu `burst_group_id` **wajib** berada pada *split* yang sama untuk mencegah *data leakage* (mean IoU berurutan tercatat `0,9363`).
* **Rekonstruksi `camera_cluster_id`:** Karena resolusi yang sama (mis. `1280x720`) mencakup banyak kamera berbeda, dilakukan *embedding clustering* latar belakang (menggunakan fitur DINO/pHash pada area non-bbox) per resolusi untuk mendekati identitas lokasi kamera. Klaster ini dipakai untuk *10% location-disjoint validation* dan pencocokan latar lintas lokasi pada *BA-Copy-Paste*.

---

### Stage 1: Lokalisasi & *Dual-Path Routing*

* **Model Deteksi (Beku) & Kalibrasi Ambang $\tau_{\text{det}}$:** Karena `min_conf` bawaan pada `dataset.json` tepat berada di `0,2000` (dengan tingkat *miss* `hare` 92,7% dan `badger` 49,7%), MegaDetector V6 (`MDV6-apa-rtdetr-e` atau `yolov10`) diuji terlebih dahulu pada sampel untuk membandingkan $\tau_{\text{det}} \in \{0{,}10, 0{,}15, 0{,}20\}$. Tujuannya melihat apakah ambang lebih rendah dapat menarik lebih banyak `hare`/`badger`/`wolf` ke Path A tanpa membanjiri *false positive*.
* **Aturan Percabangan:**
  * **Path A (`>=1-det`):** Ambil *bounding box* dari detektor, tambahkan margin konteks 15–20% di keempat sisi, lalu lakukan *crop*. Jika terdapat lebih dari satu deteksi dalam satu frame, ambil kotak dengan skor `area * det_conf` terbesar (aturan spesies dominan) atau rata-ratakan *logit* dari *top-3* kotak berbobot luas area.
  * **Path B (`0-det`):** Alihkan gambar tanpa deteksi ke cabang penyelamat (bukan langsung divonis `no_animals`) agar `hare`, `badger`, dan `wolf` yang lolos detektor tetap diklasifikasikan. Potong 10% tepi bawah frame untuk menghilangkan *banner* kamera dan *timestamp* sebelum masuk ke *backbone*.

---

### Augmentasi di dalam *Training Loop* (Khusus *Train Split*)

* **Path A — *Background-Aware Copy-Paste* (Level *Crop*):**
  * **Donor Bank:** Diekstrak khusus dari 75% *training split* menggunakan *box-prompted* SAM/SAM 2 pada kelas *tail* dengan tingkat deteksi tinggi (`lynx` 98,8% dan `wolf` 92,3%), serta sampel kecil dari kelas mayoritas (10–15% porsi sintesis) agar artefak *blending* tidak berkorelasi eksklusif dengan label kelas langka. Tidak diterapkan pada `hare` karena mayoritas `hare` masuk ke Path B (`0-det`). Proporsi sintesis dibatasi (maksimal rasio 1:1–2:1 terhadap data asli) untuk mencegah *overfitting* pada artefak komposisi.
  * **Background Bank:** Diambil eksklusif dari sampel `no_animals` berstatus `0-det` di *training split*.
  * **Pencocokan Domain:** Pasangkan donor ke *patch* latar dari `camera_cluster_id` lain yang berstatus RGB/IR identik dan jarak luminansi terdekat. Lakukan *Gaussian blur* dan *noise matching* mengikuti *Variance of Laplacian* latar target, harmonisasi kanal LAB terkendali, dan *alpha feathering* tepi (lebih halus di 10% bawah *mask* sebagai kontak tanah).
* **Path A & Path B — Augmentasi Fisika Sensor:** Terapkan `ToGray(p=0.25)` (jembatan domain RGB–IR), `MotionBlur` / `Defocus` ringan, `ISONoise`, `RandomHorizontalFlip(p=0.5)`, serta `CoarseDropout` (simulasi oklusi vegetasi).

---

### Stage 2: *Dual-Path Species Classifiers* & Fungsi Objektif

Dua *classifier* dipisah bobotnya (bukan *shared backbone*) karena distribusi visual dan skala fiturnya bertolak belakang: **Stage 2A** melihat hewan beresolusi tinggi yang memenuhi *frame* ($384 \times 384$), sedangkan **Stage 2B** mencari objek kecil berukuran 50–80 piksel di tengah lanskap hutan ($512 \times 512$).

* **Ruang Kelas Seragam (8 Kelas):**
  * **Stage 2A (Crop Classifier):** Dilatih pada seluruh *crop* `>=1-det` dari 7 spesies **ditambah** 2.887 *crop false positive* (`no_animals` dengan `>=1-det`) yang masuk ke indeks kelas `no_animals`. Model secara eksplisit belajar memisahkan ranting/batu berukuran ~75 px dari `hare` dan `badger`.
  * **Stage 2B (Rescue Classifier):** Dilatih pada seluruh citra berstatus `0-det` (`no_animals` 15.474, `hare` 2.013, `deer` 462, `badger` 436, `boar` 41, `bear` 21, `wolf` 16, `lynx` 5) dengan ukuran *input* minimal $512 \times 512$ agar objek kecil tidak hancur oleh *downsampling* resolusi.
  * **Penanganan *Ultra-Rare* pada Stage 2B:** Karena `lynx` (5), `wolf` (16), `bear` (21), dan `boar` (41) sangat sedikit di subset `0-det`, digunakan *floor* pada probabilitas *prior* $\pi_c$ (atau *smoothed prior* $\pi_c^{\text{smooth}}$) serta *label smoothing* agar *Logit Adjustment* tidak menyebabkan *over-prediction* ekstrem pada kelas tersebut.
* **Fungsi *Loss* (*Logit Adjustment*):** Untuk mengatasi distribusi *long-tailed* secara matematis tanpa merusak kualitas fitur *backbone*, terapkan *Logit Adjustment Cross-Entropy* pada kedua cabang:

$$\mathcal{L}_{\text{LA}}(y, z) = -\log \frac{\exp(z_y + \tau \log \pi_y)}{\sum_{c=1}^{8} \exp(z_c + \tau \log \pi_c)}$$

di mana $\pi_c$ adalah frekuensi aktual (atau *smoothed prior* pada Stage 2B) kelas $c$ pada *training set* masing-masing cabang dan $\tau \in [0{,}5, 1{,}0]$ dioptimasi pada *location-disjoint validation set*.
* **Pelatihan Terpisah (*Decoupled cRT* — Opsional Tahap 2):** Jika *recall* `wolf`, `lynx`, atau `badger` masih tertinggal setelah konvergensi dengan AdamW + *cosine schedule*, bekukan *backbone* dan lakukan *fine-tuning* khusus pada *linear head* selama 5–10 *epoch* menggunakan *class-balanced sampling*.

---

### Stage 3: Kalibrasi, Eksperimen *Fuzzy Logic*, & *Sequence Aggregation*

1. **Kalibrasi Independen (*Temperature Scaling*):** Optimasi dua skalar suhu terpisah $T_A$ dan $T_B$ di atas *validation set* untuk menghilangkan *overconfidence* masing-masing cabang:

$$\tilde{z}_t = \frac{z_t}{T_{\text{path}}}, \quad p_t = \text{softmax}(\tilde{z}_t)$$

2. **Variabel Eksperimen Stage 3 (Tanpa Fuzzy vs Pakai Fuzzy):**  
   Tahap agregasi *burst* (`burst_group_id`, $t \in S$) dirancang sebagai **eksperimen ablasi langsung** untuk menguji apakah *Fuzzy Inference System* benar-benar mengungguli agregasi standar:
   * **Mode Baseline (Tanpa Fuzzy):**
     * *Simple Average Logit Pooling:* $w_t = 1$ untuk semua frame dalam *burst*, atau
     * *Confidence-Weighted Pooling:* $w_t = \max(p_t)$ (hanya mengandalkan probabilitas maksimum model tanpa metrik kualitas ROI).
   * **Mode Eksperimen (Pakai Sugeno FIS Orde-Nol):**  
     Untuk setiap frame $t$, hitung tiga sinyal kontinu objektif:
     * **Keyakinan Model ($u_1$):** Margin probabilitas terkalibrasi $p_{t,(1)} - p_{t,(2)}$ (atau $p_{t,(1)}$).
     * **Reliabilitas Visual ROI ($u_2$):** Skor gabungan dari `det_conf` (bernilai $0$ jika berasal dari Path B), rasio luas *bbox* relatif, status mode warna (RGB vs. IR), serta ketajaman (*Variance of Laplacian*) dan kontras lokal di dalam ROI.
     * **Bobot Kelangkaan ($u_3$):** Invers frekuensi kelas prediksi $\hat{y}_t$ (tertinggi untuk `wolf` dan `lynx`).

   **Pemisahan Peran Output Fuzzy (Mencegah *False Positive* pada Kelas Langka):**
   * **Bobot agregasi frame $w_t \in [0{,}05, 1{,}0]$** hanya dihitung dari **$u_1$ dan $u_2$** (sehingga 1 frame buram yang salah menebak `wolf` tidak mendominasi *burst* `deer`).
   * **Skor prioritas *triage* $s_t \in [0, 100]$** dihitung dari **$u_1$, $u_2$, dan $u_3$** untuk mengurutkan antrean verifikasi ekolog/manusia.

3. **Persamaan *Sequence Aggregation*:**

$$Z_{\text{seq}} = \frac{\sum_{t \in S} w_t \cdot \tilde{z}_t}{\sum_{t \in S} w_t}, \quad \hat{y}_{\text{seq}} = \arg\max_{c \in \{1,\dots,8\}} Z_{\text{seq}, c}$$

---

## 3. Kontrak Alur Inferensi (Kerangka PyTorch)

```python
class DualPathWildlifePipeline(nn.Module):
    def __init__(self, detector, crop_clf, rescue_clf, fuzzy_engine=None, temp_a=1.0, temp_b=1.0):
        super().__init__()
        self.detector = detector          # MegaDetector V6 (frozen)
        self.crop_clf = crop_clf          # DINOv3 / ConvNeXt V2 (8 classes, 384x384)
        self.rescue_clf = rescue_clf      # DINOv3 / ConvNeXt V2 (8 classes, 512x512)
        self.fuzzy_engine = fuzzy_engine  # None (tanpa fuzzy) atau Zero-Order Sugeno FIS
        self.temp_a = temp_a
        self.temp_b = temp_b

    @torch.no_grad()
    def infer_frame(self, raw_img, det_thresh=0.15):
        dets = self.detector.predict(raw_img, conf_thresh=det_thresh)

        if len(dets) > 0:
            # Path A: Crop dengan margin 15-20% pada deteksi dominan
            box, det_conf = select_dominant_box(dets)
            roi_img = crop_with_margin(raw_img, box, margin=0.18)
            logits = self.crop_clf(preprocess_crop(roi_img)) / self.temp_a
            rel_area = compute_rel_area(box, raw_img.shape)
            roi_quality = compute_roi_quality(roi_img, det_conf, rel_area)
        else:
            # Path B: Rescue full-frame tanpa strip overlay bawah
            clean_img = strip_bottom_overlay(raw_img, ratio=0.10)
            logits = self.rescue_clf(preprocess_full(clean_img)) / self.temp_b
            roi_quality = compute_roi_quality(clean_img, det_conf=0.0, rel_area=0.0)

        probs = F.softmax(logits, dim=-1)
        pred_cls, margin = get_top_and_margin(probs)
        rarity = SPECIES_RARITY_MAP[pred_cls]

        if self.fuzzy_engine is not None:
            # w_t dari (margin, roi_quality); triage_score dari (margin, roi_quality, rarity)
            weight, triage_score = self.fuzzy_engine.evaluate(
                margin=margin, quality=roi_quality, rarity=rarity
            )
        else:
            # Baseline tanpa fuzzy: bobot seragam (atau probs.max())
            weight, triage_score = 1.0, rarity * (1.0 - margin) * 100.0

        return logits, weight, triage_score

    def infer_sequence(self, burst_frames, det_thresh=0.15):
        logits_list, weights, triages = zip(*(self.infer_frame(f, det_thresh) for f in burst_frames))
        w = torch.tensor(weights).unsqueeze(-1)
        z_seq = (torch.stack(logits_list) * w).sum(dim=0) / w.sum()
        pred_seq = z_seq.argmax(dim=-1).item()
        return pred_seq, z_seq, max(triages)
```

---

## 4. Matriks Evaluasi & Ablasi Model

Pengujian dilakukan pada dua *split* bebas *leakage* (**10% *location-disjoint validation*** berbasis `camera_cluster_id` untuk ketahanan OOD, dan **15% *group-stratified test*** berbasis `burst_group_id`) dengan metrik utama **Macro-F1** serta *per-class Recall/F1* pada `wolf`, `lynx`, `badger`, dan `hare`:

| Eksperimen | Konfigurasi Model | Tujuan Pembuktian |
| --- | --- | --- |
| **M0 (Ref. Paper)** | DINOv3 *Full-Frame* + 11 *Attention Priors* | Tolok ukur resmi (Weighted F1 0,964; Macro F1 0,829) |
| **M1 (Single-Path)** | MegaDetector (`0-det` = `no_animals`) + Stage 2A | Baseline 2-tahap standar untuk melihat dampak *missed detection* |
| **M2 (Dual-Path + LA)** | Stage 1 + Stage 2A + Stage 2B + **Logit Adjustment** | Mengukur kenaikan *recall* `hare`/`badger` dan dampak 2.887 *hard negatives* |
| **M3 (+ BA-CopyPaste)** | M2 + **Background-Aware Copy-Paste** (Path A) | Mengukur perbaikan OOD *Macro-F1* pada `lynx` dan `wolf` di lokasi tak dikenal |
| **M4a (Seq-Agg Tanpa Fuzzy)** | M3 + *Temperature Scaling* + **Simple / Conf-Weighted Pooling** | Baseline agregasi *burst* tanpa Fuzzy Logic |
| **M4b (Seq-Agg Pakai Fuzzy)** | M3 + *Temperature Scaling* + **Fuzzy-Weighted Pooling (Sugeno)** | Menguji secara objektif apakah Fuzzy Engine mengungguli M4a dan *single-frame* |
