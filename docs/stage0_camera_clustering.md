# Stage 0: Rekonstruksi Klaster Lokasi Kamera (`camera_cluster_id`)

Dokumentasi metode estimasi identitas proksi lokasi kamera (`camera_cluster_id`) tanpa label `camera_id` maupun `sequence_id` pada dataset asli. Klaster lokasi yang dihasilkan menjadi dasar pembentukan *10% location-disjoint validation split* agar tidak ada satu pun klaster lokasi yang muncul bersamaan di `train` dan `val`.

![Detail Mekanisme Camera Clustering Stage 0](diagrams/flowchart_clustering.svg)

---

## 1. Spesifikasi Parameter Final

| Parameter | Nilai | Peran dalam Metode |
| :--- | :--- | :--- |
| Frame perwakilan per *burst* | `3` | Mengambil frame awal, tengah, dan akhir berdasarkan urutan `seq_idx` |
| Resolusi kanvas latar | `32 × 32` | Thumbnail *grayscale* sebelum transformasi frekuensi |
| Margin *masking* satwa | `+10%` | Perluasan *bounding box* Stage 1 di keempat sisi agar objek satwa tidak ikut di-hash |
| Blok frekuensi 2D DCT | `8 × 8` (`64` bit) | Komponen frekuensi spasial rendah yang dibinerisasi menjadi *perceptual hash* (pHash) |
| Metode *linkage* | `"complete"` | Membatasi jarak maksimum antar pasangan dalam satu klaster (anti-*chaining* IR malam) |
| Ambang jarak Hamming | `0,10` | Maksimal `6` bit berbeda dari `64` bit ($\lfloor 0{,}10 \times 64 \rfloor = 6$) |

---

## 2. Rincian Tahapan Metode

### 2.1 Isolasi Latar Belakang per *Burst*

Pengelompokan lokasi bekerja di level **`burst_group_id`** karena seluruh frame dalam satu *burst* berasal dari satu kejadian di kamera yang sama. Untuk memperoleh citra latar belakang murni tanpa terganggu posisi satwa:

1. **Seleksi 3 Frame Perwakilan:** Dari setiap `burst_group_id`, diambil frame awal, tengah, dan akhir. Saat satwa bergerak melintasi frame, piksel latar yang tertutup tubuh satwa di satu frame akan terbuka di frame lainnya.
2. **Penyamaran (*Masking*) Objek Satwa:** Setiap frame dikonversi ke *grayscale* dan diperkecil ke ukuran `32 × 32`. Seluruh *bounding box* deteksi Stage 1 (`animal_xyxy`) diperluas `10%` di keempat sisinya, lalu piksel di dalam kotak tersebut ditandai sebagai `NaN` (kosong).
3. **Rekonstruksi Latar:** Ketiga kanvas `32 × 32` digabungkan dengan rata-rata yang mengabaikan `NaN` (*NaN-aware mean*). Piksel yang tertutup satwa pada satu frame otomatis terisi oleh latar dari frame lain, menghasilkan **satu matriks latar `32 × 32`** untuk setiap *burst*.

---

### 2.2 Representasi Biner dengan *Perceptual Hash* (2D DCT 64-bit)

Perbandingan langsung antar piksel sangat rentan terhadap perubahan pencahayaan (pagi vs sore) dan goyang dedaunan, sedangkan *cryptographic hash* (MD5/SHA) berubah total bila satu piksel saja bergeser. Oleh karena itu digunakan **2D DCT *Perceptual Hash* (pHash)** (Zauner, 2010; Krawetz, 2011):

![Basis Fungsi 2D DCT 8x8](https://upload.wikimedia.org/wikipedia/commons/2/24/DCT-8x8.png)
*Basis 2D DCT `8 × 8` (Wikimedia Commons): pojok kiri-atas merepresentasikan frekuensi spasial rendah (struktur global), sedangkan kanan-bawah merepresentasikan frekuensi tinggi (detail halus dan noise).*

1. **Transformasi ke Domain Frekuensi:** Matriks latar `32 × 32` dipetakan menggunakan **2D Discrete Cosine Transform (DCT)** ortonormal. Hanya blok **`8 × 8` kiri-atas** (`64` koefisien frekuensi rendah) yang diambil, sementara frekuensi tinggi (noise sensor IR, ranting kecil, artefak JPEG) dibuang.
2. **Binerisasi Berbasis Median:** Ke-64 koefisien frekuensi rendah $c_0, \dots, c_{63}$ diubah menjadi vektor biner $h \in \{0, 1\}^{64}$:
   $$h_i = \mathbb{I}\!\left[c_i > \text{median}(c)\right], \qquad i \in \{0, \dots, 63\}$$

**Apa yang diwakili oleh 64 bit biner tersebut?**  
Bit `0` dan `1` **bukan** mewakili piksel hitam atau putih. Setiap bit ke-$i$ mewakili **tanda relatif dari komponen frekuensi spasial rendah ke-$i$** — apakah pola kontras makro tertentu (misalnya kemiringan lereng, posisi batang pohon besar, garis tanah/cakrawala) lebih dominan daripada nilai median seluruh komponen frekuensi rendah pada latar tersebut (`1`) atau tidak (`0`).  
- Karena hanya menyimpan tanda relatif terhadap median, pergeseran kecerahan atau kontras global pada kamera yang sama (siang cerah vs mendung) tidak mengubah mayoritas bitnya.
- Sebaliknya, pada kamera di lokasi lain, susunan batang pohon dan kontur makronya berbeda sehingga banyak bit berbalik (`0 ↔ 1`).

---

### 2.3 Klasterisasi Hierarkis Berbasis Jarak Hamming (`complete` vs `average` Linkage)

Pada tahap ini, **objek yang dibandingkan adalah vektor biner pHash 64-bit hasil Bagian 2.2** — bukan piksel citra dan bukan koefisien frekuensi DCT mentahnya. Sebelum diklasterkan, seluruh *burst* dipisah terlebih dahulu berdasarkan **resolusi gambar (`width × height`)** agar kamera dengan spesifikasi resolusi berbeda tidak pernah tergabung.

1. **Matriks Jarak (*Normalized Hamming Distance*):** Kemiripan antara dua *burst* $A$ dan $B$ diukur dari proporsi bit yang berbeda pada pHash 64-bit keduanya:
   $$d_H(h_A, h_B) = \frac{1}{64} \sum_{i=0}^{63} \mathbb{I}\!\left[h_{A,i} \neq h_{B,i}\right] \in [0, 1]$$
2. **Penggabungan dengan *Complete Linkage*:** Klaster dibentuk secara aglomeratif menggunakan **`method="complete"`** dengan batas potong **`threshold = 0,10`**:
   $$D(C_1, C_2) = \max_{x \in C_1,\, y \in C_2} d_H(x, y) \le 0{,}10$$
   Dua kelompok *burst* hanya boleh menyatu ke dalam satu `camera_cluster_id` jika **pasangan terjauhnya** pun paling banyak berbeda **`6` bit dari `64` bit**.

**Mengapa `complete` linkage wajib menggantikan `average` linkage?**  
Pada citra kamera trap malam hari (*infrared*), dua lokasi kamera yang sebenarnya berbeda sama-sama memiliki latar gelap berkontras rendah. Pada metode jarak rata-rata (`average` linkage), beberapa *burst* IR gelap bertindak sebagai jembatan penghubung (*chaining effect*) yang menarik ratusan *burst* dari kamera lain ke satu klaster raksasa:
- Dengan `method="average"` dan `threshold = 0,25`: **`98,6%` sampel `wolf` (`204/207`)** dan **`98,9%` sampel `hare` (`2.148/2.172`)** menyatu ke 1 klaster tunggal, sehingga pembentukan `val` yang *location-disjoint* gagal.
- Dengan **`method="complete"` dan `threshold = 0,10`**: `wolf` terpisah ke `3` klaster (`126 / 46 / 35` frame) dan `hare` ke `11` klaster, memungkinkan seluruh 8 kelas terwakili di `val` dengan `0` overlap lokasi terhadap `train`.

---

## 3. Penanganan Kasus Batas & Ketertelusuran

- **Propagasi ke Level Frame:** Label `camera_cluster_id` berformat `<W>x<H>_cNNNN` ditetapkan pada level `burst_group_id`, lalu disebarkan ke seluruh frame di dalam *burst* yang sama sehingga satu kejadian tidak pernah terpecah lintas lokasi.
- **Isolasi Sampel Tanpa Frame Terbaca:** Jika seluruh frame perwakilan pada suatu *burst* gagal dibaca dari arsip, *burst* tersebut tidak pernah digabung ke klaster mana pun dan diberi identitas unik `<W>x<H>_unk_<burst_group_id>`.
- **Implementasi & Verifikasi:** Diimplementasikan pada [src/stage0/cluster/](../src/stage0/cluster/), diuji pada [tests/test_stage0.py](../tests/test_stage0.py), dan dapat diaudit secara visual melalui [script/stage0/verify_camera_clusters.ipynb](../script/stage0/verify_camera_clusters.ipynb).

---

## 4. Referensi

1. **Zauner, C. (2010).** *Implementation and Benchmarking of Perceptual Image Hash Functions*. Master's Thesis, Upper Austria University of Applied Sciences.
2. **Krawetz, N. (2011).** *Looks Like It*. Hacker Factor Blog (metode DCT pHash `32×32 → 8×8 → 64-bit`).
3. **Samarin, A., et al. (2026).** *PACTraD: Multi-Task Benchmark and Domain-Specific Attention Mechanism for Wildlife Classification, Detection, and Segmentation in Protected Area Camera Trap Data*. *Big Data and Cognitive Computing*, 10(11), 363. *(Protokol location-disjoint validation).*
4. **Pedregosa, F., et al. (2011).** *Scikit-Learn: Machine Learning in Python* — *Comparing Different Hierarchical Linkage Methods on Toy Datasets*.
