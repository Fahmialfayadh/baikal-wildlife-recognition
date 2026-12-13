#import "../template.typ": t3, stage, arrow, tbd

#heading(numbering: none)[3 Metode]

#heading(numbering: none)[3.1 Gambaran Umum]

Gambar 1 merangkum alur dari kurasi data hingga rancangan agregasi prediksi.
P1 menentukan input visual yang tersedia. P2 membentuk split dan mengurangi
redundansi data train. P3 memetakan citra ke skor delapan kelas. P4 dirancang
untuk menggabungkan skor dalam satu burst. Kurasi dan routing sudah dijalankan.
Stage 2 sedang dikerjakan dan hasilnya belum tersedia untuk dilaporkan.
Kalibrasi serta agregasi Stage 3 belum dimulai. @tab:mapping merangkum
keputusan desain beserta status hasilnya.

#figure(
  block(width: 100%)[
    #align(center)[
      #block(width: 88%, inset: (x: 4pt, y: 3pt), radius: 1.5pt, stroke: 0.4pt + luma(120))[
        #text(size: 7.4pt)[Arsip: 116,973 citra beranotasi, delapan kelas]
      ]
    ]
    #arrow
    #stage("P1 · Deteksi dan routing")[
      Box anotasi dipertahankan. Citra tanpa box diproses oleh MDV6 pada
      ambang 0.15, lalu masuk ke Path A (crop) atau Path B
      (citra utuh).
    ]
    #arrow
    #stage("P2 · Kurasi, split, dan pruning")[
      Burst dan klaster proksi lokasi direkonstruksi dari konten citra.
      Grup utuh dibagi dengan rasio 75/10/15, lalu hanya data train
      yang dikurangi menggunakan water filling berbasis kuota kelas.
    ]
    #arrow
    #stage("P3 · Klasifikasi dua jalur")[
      Satu backbone dan satu head delapan kelas memproses crop Path A
      serta citra Path B. Logit adjustment menangani ketimpangan kelas
      yang masih tersisa.
    ]
    #arrow
    #stage("P4 · Kalibrasi dan agregasi burst")[
      Rancangan mengalibrasi logit per jalur, lalu menggabungkannya
      dengan bobot keandalan dan menghasilkan skor triage.
    ]
  ],
  caption: [
    Alur empat tahap. Keputusan di tahap awal membatasi informasi yang tersedia
    bagi tahap berikutnya.
  ],
  supplement: [Gambar],
) <fig:pipeline>

#figure(
  t3(
    ([], [Respons desain], [Bukti terukur]),
    (
      ([P-i], [*metadata*: burst, proksi lokasi], [0 kebocoran burst, 0 overlap train/val]),
      ([P-ii], [*deteksi*: dua jalur, ambang 0.15], [`wolf` 93.2→99.0%, `badger` 59.6→63.5%]),
      ([P-iii], [*redundansi*: water filling, train], [26,665→15,933, rasio 79.6→30.5]),
      ([P-iv], [*keandalan*: Sugeno, triage], [rancangan ablasi (§4.3.4)]),
    ),
    align: (left, left, left),
    size: 6.9pt,
    inset-y: 1.4pt,
    widths: (0.85cm, 1.35fr, 1.15fr),
  ),
  caption: [
    Dari karakteristik data ke respons desain. Cakupan routing berasal dari
    snapshot hybrid Stage 1 sebelum pemulihan lanjutan (110,305 citra). Rasio train membandingkan populasi setelah filter
    rescue dengan hasil pruning. P4 masih berupa rancangan.
  ],
  supplement: [Tabel],
) <tab:mapping>

#heading(numbering: none)[3.2 P1: Deteksi dan routing]

Pada eksperimen subset Baikal, bounding box yang sudah ada pada anotasi
dipertahankan. MegaDetector V6 (`MDV6-yolov10-e`) hanya dijalankan pada citra
tanpa box, dengan ambang 0.15. Untuk inferensi pada citra baru yang tidak
memiliki box anotasi, detektor perlu dijalankan pada semua citra dengan ambang
0.15. Keputusan
untuk mempertahankan box yang tersedia mengikuti uji awal terhadap 467 citra
berstrata. Saat
detektor dijalankan ulang pada semua citra dengan ambang 0.20, cakupan deteksi
`hare` turun dari 24.7% menjadi 12.4%. Pada subset tanpa box, detektor
menemukan tiga dari empat citra `wolf` pada ambang 0.20 dan sebelas dari 75
citra `badger` pada ambang 0.15. Karena itu, box anotasi dipertahankan dan
satu ambang bersama, 0.15, digunakan untuk routing citra tanpa box.

Setiap citra kemudian masuk ke salah satu dari dua jalur. Pada *Path A*, dipilih
bounding box dengan hasil kali luas dan confidence deteksi tertinggi. Box diperlebar
18% dari lebar dan tinggi box pada tiap sisi, lalu crop diubah ke $384 times
384$ dengan letterbox agar rasio aspek tetap terjaga. Pada *Path B*, 10% bagian
bawah citra dipotong untuk membuang banner dan timestamp kamera jebak. Sisa
citra juga diubah ke ukuran $384 times 384$ dengan letterbox. Citra Path B
tetap diklasifikasikan karena tidak adanya box belum membuktikan bahwa satwa
tidak ada.

Sebelum pruning, crop satwa hasil rescue dengan confidence $0.15 <= "conf" <
0.30$ dikeluarkan dari data train. Batas ini ditetapkan setelah audit visual
`wolf` inframerah: deteksi satwa yang benar memiliki confidence
0.41–0.44, sedangkan beberapa false positive vegetasi berada pada 0.19–0.21.
Aturan ini hanya berlaku untuk deteksi rescue pada data train, bukan untuk box
anotasi atau citra validation dan test. Deteksi pada kelas `no_animals` mulai
dari 0.15 tetap dipertahankan sebagai hard negative. Hasil routing per kelas
dilaporkan pada Bagian 4.3.2.

#heading(numbering: none)[3.3 P2: Kurasi, split, dan pruning]

*Rekonstruksi burst.* Urutan citra mengikuti `seq_idx`, yaitu indeks baris
`dataset.json`, bukan timestamp atau ID sekuens kamera. Citra bersebelahan
dikelompokkan ke dalam satu burst jika kelas anotasi dan resolusinya sama serta
intersection-over-union (IoU) bounding box pertama setidaknya 0.50. Citra tanpa
box yang berurutan juga dikelompokkan jika kelas anotasi dan resolusinya sama.
Aturan ini membentuk 5,327 burst pada populasi manifest Stage 0. Burst tersebut
digunakan untuk split dan pruning pada dataset berlabel. Karena kelas anotasi
menjadi syarat pengelompokan, homogenitas kelas pada burst merupakan konsekuensi
aturan ini. Prosedur pengelompokan untuk citra baru tanpa label anotasi belum
dirumuskan.

*Klaster proksi lokasi.* Metadata tidak memuat ID kamera. Karena itu, latar
belakang citra digunakan untuk mengelompokkan burst yang diperkirakan berasal
di lokasi serupa. Dari tiap burst diambil hingga tiga citra
representatif: posisi awal, tengah, dan akhir setelah diurutkan menurut
`seq_idx`.
Citra diubah ke grayscale dan diperkecil menjadi $32 times 32$. Setiap area
bounding box satwa diperlebar 10% lalu ditutupi (masking). Tiga citra hasilnya
digabung dengan menghitung rata-rata sambil mengabaikan nilai NaN. Dengan
demikian, latar dari citra lain dapat mengisi area yang tertutup satwa pada
satu citra. Kanvas gabungan lalu diubah dengan DCT 2D ortonormal. Blok
frekuensi rendah $8 times 8$ dipertahankan. Ke-64 koefisiennya dibinarisasi
terhadap nilai median untuk menghasilkan perceptual hash 64-bit.

Hash dikelompokkan per resolusi menggunakan agglomerative clustering dengan
complete linkage dan ambang Hamming ternormalisasi 0.10 (maksimal enam bit
berbeda dari 64 bit). Complete linkage dipilih setelah average linkage
menghubungkan burst inframerah berkontras rendah dan menyatukan 98.6% citra
`wolf` serta 98.9% citra `hare` ke dalam satu klaster pada ambang 0.25.
Akibatnya, validation yang memisahkan lokasi tidak dapat dibentuk. Dengan
complete linkage, kedua kelas tersebut masing-masing terbagi menjadi tiga dan
sebelas klaster.

Perceptual hash dipilih karena prosesnya deterministik, tidak memerlukan GPU,
dan merangkum pola umum latar. Pengelompokan dibatasi pada burst dengan
resolusi yang sama. Karena kemiripan latar tidak memastikan identitas kamera,
hasilnya diperlakukan sebagai proksi lokasi, bukan ID kamera terverifikasi.
Keterbatasan ini dibahas pada Bagian 4.5.

*Split.* Klaster proksi lokasi utuh dialokasikan ke validation, lalu burst utuh
dari sisa data dialokasikan ke test. Target proporsinya 75/10/15. Karena grup
tidak dipecah, proporsi aktual sedikit berbeda. Klaster validation dipilih
secara greedy dengan memprioritaskan kelas yang datanya paling sedikit dan
memilih tambahan yang paling mendekatkan jumlah per kelas ke target 10%.
Jumlah validation per kelas dibatasi hingga 35% dari populasinya. Jika kelas
belum mencapai minimum yang lebih besar antara dua citra dan 5% populasinya,
batas dapat dilonggarkan hingga 50%. Pemilihan tetap menyisakan grup untuk
training dan test. Test dibentuk per kelas dari burst yang tersisa, dengan
memilih burst yang mendekatkan jumlahnya ke target 15%. Dengan demikian,
validation menguji generalisasi ke klaster proksi lokasi yang tidak ada di
training, sedangkan test menguji burst baru
yang dapat berasal dari klaster proksi lokasi yang sama. Validation dan test
tidak dipangkas.

*Pruning.* Pruning hanya diterapkan pada data train. Filter rescue lebih dulu
mengeluarkan citra satwa dengan $0.15 <= "conf" < 0.30$. Jumlah citra train yang
tersisa setelah filter disebut $N_"eligible"$. Dengan rasio pengurangan $R = 0.40$,
jumlah target yang dipertahankan adalah
$N_"keep" = round((1-R) times N_"eligible")$. Pada manifest ini, 26,555 citra
lolos filter dan targetnya 15,933. Kuota tersebut dibagi ke kelas dengan
water filling bilangan bulat. Kelas di bawah kuota dipertahankan seluruhnya.
Kuota kelas lalu dibagi ke burst dengan cara yang sama. Untuk `no_animals`,
kuota dibagi 60/40 antara Path A (hard negative) dan Path B (tanpa deteksi).
Pemilihan citra dalam tiap burst memakai `spread_top`: urutan dibagi menjadi
blok yang sama banyaknya, lalu dipilih satu citra dengan confidence tertinggi
dari tiap blok.

#figure(
  block(
    width: 100%,
    inset: (x: 6pt, y: 5pt),
    radius: 2pt,
    stroke: 0.5pt + luma(90),
  )[
    #set text(size: 7.2pt)
    #grid(
      columns: (1.9em, 1fr),
      column-gutter: 0.5em,
      align: (right, left),
      row-gutter: 1.2pt,
      [1], [*prosedur* Kurasi(citra $F$, rasio pengurangan $R = 0.40$)],
      [2], [*untuk* setiap citra $f in F$ *lakukan*],
      [3], [#h(1em) *jika* $f$ memiliki box anotasi, tetapkan Path A],
      [4], [#h(1em) *jika tidak*, jalankan MDV6 pada ambang 0.15. Tetapkan Path A jika ada deteksi, selain itu Path B],
      [5], [kelompokkan citra berurutan menjadi burst berdasarkan kelas anotasi, resolusi, dan IoU box pertama $>= 0.50$],
      [6], [*untuk* setiap burst, bentuk hash latar dari tiga citra representatif yang telah di-mask],
      [7], [kelompokkan hash per resolusi dengan complete linkage dan jarak Hamming $<= 0.10$],
      [8], [alokasikan klaster proksi lokasi utuh ke validation. Alokasikan burst utuh dari sisa data ke test],
      [9], [tetapkan sisa grup sebagai train. Pertahankan validation dan test tanpa pruning],
      [10], [buang dari train citra satwa rescue dengan $0.15 <= "conf" < 0.30$. Hitung $N_"eligible"$ dari citra yang tersisa],
      [11], [$N_"keep" := round((1 - R) times N_"eligible")$],
      [12], [alokasikan $N_"keep"$ citra ke kelas dengan metode water filling],
      [13], [*untuk* setiap kelas $c$ *lakukan*],
      [14], [#h(1em) khusus no_animals, pecah kuota kelas 60/40 antara Path A dan Path B. Kelas lain tidak dibagi menurut jalur],
      [15], [#h(1em) bagi kuota tiap kelas (dan tiap jalur no_animals) ke burst dengan water_fill(jumlah per burst, kuota)],
      [16], [#h(1em) pilih $q_p$ citra per burst dengan spread_top($p$)],
      [17], [gabungkan citra train terpilih dengan validation/test utuh. Pastikan leakage burst $= 0$ dan overlap proksi lokasi train/val $= 0$],
    )
  ],
  caption: [
    Urutan kurasi dan pruning. Langkah 2–4 menetapkan jalur P1. Langkah 5–9
    membentuk grup dan split. Langkah 10–16 menyaring dan memangkas train setelah
    split, lalu langkah 17 menggabungkan kembali split dan memeriksa kebocoran.
  ],
  kind: "algorithm",
  supplement: [Algoritma],
) <alg:curation>

Prosedur ini menghasilkan 25,191 citra yang dipertahankan: 15,933 untuk
training, 3,678 untuk validation, dan 5,580 untuk test. Tidak ada burst yang
bocor antar-split maupun klaster proksi lokasi yang tumpang tindih antara
training dan validation. Auditnya dilaporkan pada Bagian 4.3.1.

#heading(numbering: none)[3.4 P3: Klasifikasi dua jalur]

Rancangan P3 menggunakan satu model klasifikasi untuk Path A dan Path B. Model
terpisah per jalur tidak direncanakan karena subset tanpa box hanya memuat lima
citra `lynx` dan 16 citra `wolf`. Jumlah itu terlalu sedikit untuk melatih
model jalur rescue secara terpisah. Dengan satu head, kedua jalur memprediksi
delapan kelas yang sama. Dua backbone yang direncanakan untuk dibandingkan
adalah ConvNeXt V2-Tiny @convnextv2 dan DINOv2-Base @dinov2, masing-masing
dengan head linear dan input $384 times 384$.

Setelah pruning, rasio kelas terbesar terhadap terkecil pada train adalah
30.5:1. Rancangan training menggunakan cross-entropy dengan logit adjustment
@menon:

$ cal(L)_"LA"(y, z) = -log frac(exp(z_y + tau log pi_y), sum_(c=1)^8 exp(z_c + tau log pi_c)) $

dengan $pi_c$ sebagai frekuensi kelas $c$ pada data training setelah pruning.
Nilai $tau in [0.5, 1.0]$ akan dipilih menggunakan validation. Augmentasi
dijalankan hanya pada train. Konfigurasi yang direncanakan dirangkum pada
@tab:augmentation.

#figure(
  t3(
    ([Transformasi], [Peluang], [RGB (siang)], [IR (malam)]),
    (
      ([Flip horizontal], [0.50], [aktif], [aktif]),
      ([Kecerahan / kontras], [0.40], ([$plus.minus 0.15$]), ([$-0.05$ hingga $0.15$])),
      ([Motion blur], [0.20/0.10], ([kernel 3]), ([radius 2–3])),
      ([Noise sensor], [0.15], ([ISO 0.005–0.02]), ([$sigma$ 0.04–0.07])),
      ([Grayscale], [0.25], ([3-channel]), [tanpa perubahan]),
      ([Coarse dropout], [0.20/0.10], ([1–2 lubang]), [sama]),
    ),
    align: (left, center, center, center),
    size: 7.5pt,
    widths: (1.45fr, 0.62fr, 0.87fr, 0.87fr),
  ),
  caption: [
    Augmentasi saat training. Jika terdapat dua nilai peluang, nilai pertama
    berlaku untuk Path A dan nilai kedua untuk Path B. Citra validation dan test
    hanya melalui normalisasi dan konversi tensor.
  ],
  supplement: [Tabel],
) <tab:augmentation>

Pembanding non-deep yang direncanakan menggunakan embedding 768 dimensi dari
backbone beku, digabung dengan sembilan fitur tabular hasil P1 dan preprocessing:
indikator jalur, confidence deteksi maksimum, jumlah deteksi, rasio luas box,
rasio aspek box, jarak box dari tepi citra, indikator inframerah, luminance
rata-rata, dan ketajaman Laplacian. XGBoost @xgboost akan dilatih pada gabungan
fitur tersebut dengan bobot kelas invers akar kuadrat. Backbone untuk embedding
M1 belum ditetapkan. Karena itu, M1 hanya akan diperlakukan sebagai baseline
non-deep. Perbandingan M1 dengan M2 tidak akan ditafsirkan sebagai ukuran efek
fine-tuning sebelum backbone pembentuk embedding ditentukan.

#heading(numbering: none)[3.5 P4: Kalibrasi dan Agregasi Burst]

Dalam rancangan P4, keluaran tiap jalur akan dikalibrasi secara terpisah dengan
skalar suhu yang di-fit pada validation @guo:

$ tilde(z)_t = frac(z_t, T_"path"), quad p_t = "softmax"(tilde(z)_t) $

Sebagai pembanding, dua metode pooling akan digunakan. Uniform pooling
merata-ratakan logit dalam satu burst, sedangkan confidence-weighted pooling
menggunakan $w_t = max_c p_(t,c)$. Keduanya hanya mengandalkan confidence
model dan tidak memasukkan mutu visual citra.

Sugeno orde-nol @takagi akan diuji sebagai metode agregasi berbobot.
Rancangannya memiliki tiga input dan tiga tingkat linguistik, sehingga
menghasilkan 27 aturan. Dua input bersifat kontinu: keyakinan model $u_1$ (margin
probabilitas terkalibrasi $p_((1)) - p_((2))$) dan mutu visual $u_2$ pada skala
$0$–$100$. Skor $u_2$ direncanakan memakai confidence deteksi, rasio luas
bounding box, mode warna, ketajaman lokal, dan kontras. Untuk Path B, confidence
deteksi bernilai 0. Input ketiga, $u_3$, adalah kategori kelangkaan kelas yang
diprediksi pada citra tersebut, berdasarkan distribusi anotasi awal: umum
(`deer`, `no_animals`), menengah (`bear`, `boar`, `hare`), atau langka
(`badger`, `lynx`, `wolf`). Kategori $u_3$ ditetapkan secara tegas. Sebaliknya,
$u_1$ dan $u_2$ memiliki fungsi keanggotaan yang bertumpang tindih, sehingga
satu citra dapat memiliki derajat keanggotaan pada beberapa tingkat sekaligus.

#block(breakable: false)[
  Untuk $u_1$, keanggotaan rendah penuh hingga 0.40 dan nol pada 0.65. Tingkat
  sedang membentang dari 0.45 hingga 0.85 dengan puncak pada 0.65. Tingkat
  tinggi naik dari 0.70 hingga penuh pada 0.90. Untuk $u_2$, keanggotaan buruk
  penuh hingga 30 dan nol pada 55. Tingkat cukup membentang dari 35 hingga 75
  dengan puncak pada 55. Tingkat baik naik dari 60 hingga penuh pada 85.
  Himpunan sedang pada $u_1$ dan cukup pada $u_2$ berbentuk segitiga. Himpunan
  rendah dan tinggi pada $u_1$, serta buruk dan baik pada $u_2$, menggunakan
  fungsi bahu di batas skala.
]

$ mu_"trap"(x, a, b, c, d) = max(min(frac(x-a, b-a), 1, frac(d-x, d-c)), 0) $

Fungsi tersebut digunakan pada bagian transisi linear. Shoulder diperpanjang
hingga batas skala masing-masing input.

Tumpang tindih ini penting karena keandalan visual merupakan skor heuristik.
Jika digunakan ambang keras, perubahan kecil pada ketajaman dapat
memindahkan citra ke aturan lain dan mengubah bobotnya secara tiba-tiba. Aturan
$r$ dengan himpunan anteseden $A_i, B_j, C_k$ aktif dengan kekuatan

$ alpha_r = min(mu_(A_i)(u_1), mu_(B_j)(u_2), mu_(C_k)(u_3)) $

Kekuatan tiap aturan dihitung dengan operator minimum. Skor triage dan bobot
citra lalu dihitung sebagai rata-rata berbobot dari konsekuen aturan. Nilai
awal konsekuen diturunkan dari dua fungsi monoton berikut:

$ c_(i j k) = "clip"(15 + 32(2-i) + 12(2-j) + 14k, 10, 95) $

$ omega_(i j) = 0.04 + 0.30 i + 0.18 j $

Koefisien tersebut merupakan parameter rancangan awal. Optimasi pada validation
belum dilakukan. Rumus untuk menggabungkan fitur menjadi skor mutu visual $u_2$
juga belum ditetapkan, sehingga P4 belum dapat direproduksi atau dijalankan.

Tiga aturan memperlihatkan pembagian peran tersebut. R25 (confidence tinggi,
kualitas baik, spesies umum) menghasilkan skor triage terendah, yaitu 15, dan
bobot citra penuh. Pada R27, bobot tetap 1.00, tetapi skornya naik menjadi 43
karena spesiesnya langka. R19 memberi skor sedang, 39, pada spesies umum,
namun bobot citra turun menjadi 0.64 karena kualitasnya rendah.
Kelangkaan tidak memengaruhi bobot citra. Kualitas visual memengaruhi bobot
sekaligus skor triage.

Daftar lengkap 27 aturan terdapat pada Lampiran A.

Bobot citra dan skor triage memiliki fungsi berbeda. Bobot $w_t$ hanya
bergantung pada $u_1$ dan $u_2$, sedangkan skor triage
$s_t = sum_r alpha_r c_r slash sum_r alpha_r$ menggunakan ketiga input.
Bobot agregasi dihitung sebagai $w_t = sum_r alpha_r omega_r slash sum_r alpha_r$.
Pemisahan ini mencegah satu citra buram yang salah diprediksi sebagai `wolf`
mendominasi seluruh burst `deer` hanya karena spesies tersebut langka.
Kelangkaan menaikkan prioritas pemeriksaan manusia melalui skor triage, bukan
bobot agregasi. Zona operasional ditetapkan sebagai $s_t <= 35$ (terima
otomatis), $35 < s_t <= 70$ (perlu pemeriksaan), dan $s_t > 70$ (perlu
pemeriksaan prioritas tinggi).

Skor triage memberi prioritas pemeriksaan untuk tiap citra. Prediksi burst
dihitung sebagai rata-rata berbobot dari logit terkalibrasi:

$ Z_"seq" = frac(sum_(t in S) w_t tilde(z)_t, sum_(t in S) w_t), quad hat(y)_"seq" = arg max_c Z_("seq",c) $

Kedua jalur menghasilkan logit untuk delapan kelas yang sama. Karena itu,
burst yang berisi citra Path A dan Path B dapat diagregasi tanpa langkah
penyelarasan tambahan.
