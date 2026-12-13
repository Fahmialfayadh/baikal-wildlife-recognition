#import "../template.typ": t3, stage, arrow, tbd

#heading(numbering: none)[3 Metode]

#heading(numbering: none)[3.1 Gambaran Umum]

Gambar 1 merangkum alur dari kurasi data hingga agregasi prediksi. P1
menentukan input visual yang tersedia. P2 membentuk split dan mengurangi
redundansi data train. P3 memetakan citra ke skor delapan kelas melalui tiga
model. Pada P4, Stage 3 merata-ratakan probabilitas terkalibrasi ketiga model
dalam satu burst, sedangkan pipeline reliabilitas fuzzy menambahkan fusi gamma berbasis
margin dan bobot reliabilitas fuzzy untuk penggabungan serta skor triage.
@tab:mapping merangkum keputusan desain beserta bukti terukurnya.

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
      Tiga model dilatih pada manifest yang sama: XGBoost atas embedding
      beku, ConvNeXt V2-Tiny, dan DINOv2-Base. Setiap model deep learning
      memakai satu head delapan kelas untuk crop Path A dan citra Path B.
      Logit adjustment menangani ketimpangan kelas yang masih tersisa.
    ]
    #arrow
    #stage("P4 · Kalibrasi dan agregasi burst")[
      Probabilitas deep learning dikalibrasi per backbone. Stage 3
      merata-ratakan probabilitas ketiga model. Pipeline reliabilitas fuzzy menggabungkan
      fusi gamma berbasis margin dengan bobot reliabilitas fuzzy, lalu
      menghasilkan skor triage per burst.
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
      ([P-iv], [*keandalan*: TSK, triage], [dekomposisi gamma/fuzzy dan kualitas flag (§4.3.5–4.3.6)]),
    ),
    align: (left, left, left),
    size: 6.9pt,
    inset-y: 1.4pt,
    widths: (0.85cm, 1.35fr, 1.15fr),
  ),
  caption: [
    Dari karakteristik data ke respons desain. Cakupan routing berasal dari
    snapshot hybrid Stage 1 sebelum pemulihan lanjutan (110,305 citra). Rasio train membandingkan populasi setelah filter
    rescue dengan hasil pruning.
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
water filling bilangan bulat, dengan sisa kuota setelah pembagian rata
dialokasikan satu per satu kepada kelas berukuran terbesar menurut urutan
ukuran dan nama kelompok. Kelas di bawah kuota dipertahankan seluruhnya,
sehingga lima kelas dengan citra tersedikit (`wolf`, `lynx`, `badger`, `hare`,
dan `boar`) tetap utuh. Kuota kelas lalu dibagi ke burst dengan cara yang
sama. Untuk `no_animals`, kuota dibagi 60/40 antara Path A (hard negative) dan
Path B (tanpa deteksi), dibatasi jumlah citra tersedia pada tiap jalur dengan
sisa kuota dialihkan ke jalur yang masih memiliki citra. Pemilihan citra
dalam tiap burst memakai `spread_top`: urutan dibagi menjadi blok yang sama
banyaknya, lalu dipilih satu citra dengan `max_animal_conf` tertinggi dari
tiap blok.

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

P3 melatih tiga model pada manifest yang sama. Setiap model deep learning
menggunakan satu head delapan kelas untuk Path A dan Path B. Subset tanpa box
hanya memuat lima citra `lynx` dan 16 citra `wolf`, jumlah yang terlalu sedikit
untuk melatih model jalur rescue secara terpisah. Kedua backbone yang
dilatih adalah ConvNeXt V2-Tiny @convnextv2 dengan input $384 times 384$ dan
DINOv2-Base @dinov2 dengan input $378 times 378$, masing-masing memakai head
linear delapan kelas.

Setelah pruning, rasio kelas terbesar terhadap terkecil pada train adalah
30.5:1. Training model deep learning menggunakan cross-entropy dengan logit
adjustment @menon:

$ cal(L)_"LA"(y, z) = -log frac(exp(z_y + tau log pi_y), sum_(c=1)^8 exp(z_c + tau log pi_c)) $

dengan $pi_c$ sebagai frekuensi kelas $c$ pada data training setelah pruning.
Nilai yang dipakai adalah $tau = 0.75$ untuk kedua backbone. Augmentasi
dijalankan hanya pada train. Konfigurasinya dirangkum pada
@tab:augmentation.

#figure(
  t3(
    ([Transformasi], [Peluang], [RGB (siang)], [IR (malam)]),
    (
      ([Flip horizontal], [0.50], [aktif], [aktif]),
      ([Kecerahan / kontras], [0.40], ([$plus.minus 0.15$]), ([$-0.05$ hingga $0.15$])),
      ([Blur bergantian], [0.20/0.10], ([motion, kernel 3]), ([defocus, radius 2–3])),
      ([Noise sensor], [0.15], ([ISO 0.005–0.02]), ([$sigma$ 0.04–0.07])),
      ([Grayscale], [0.25], ([3-channel]), ([0,25; nyaris tanpa perubahan visual])),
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

Pembanding non-deep M1 menggunakan embedding 768 dimensi dari DINOv2-Base
beku, direduksi dengan PCA menjadi 128 komponen yang difit hanya pada data
train, lalu digabung dengan sepuluh fitur tabular hasil P1 dan preprocessing:
indikator jalur, confidence deteksi mentah dan efektif, rasio luas box, rasio
aspek box, jarak box dari tepi citra, indikator inframerah, luminance rata-rata,
ketajaman Laplacian, dan kontras lokal. XGBoost @xgboost dilatih pada gabungan
fitur tersebut dengan bobot kelas invers akar kuadrat dan early stopping pada
log-loss validation. M1 berfungsi sebagai baseline non-deep; perbandingan M1
dengan model deep learning membaca gabungan efek fine-tuning, augmentasi, dan
logit adjustment secara bersamaan.

#heading(numbering: none)[3.5 P4: Kalibrasi dan Agregasi Burst]

*Kalibrasi probabilitas (Stage 3).* Keluaran kedua backbone deep learning
dikalibrasi dengan temperature scaling @guo, dengan skalar suhu terpisah per
backbone yang difit pada validation level frame melalui minimisasi
negative log-likelihood:

$ p_t = "softmax"(z_t / T_"backbone") $

Nilai terfit adalah $T = 1{,}9453$ untuk ConvNeXt V2-Tiny (M2a) dan
$T = 2{,}0782$ untuk DINOv2-Base (M2b). Probabilitas XGBoost dinormalisasi
ulang agar berjumlah satu. Stage 3 merata-ratakan ketiga probabilitas pada
level frame, $p_"frame" = (p_"DL1" + p_"DL2" + p_"XGB") / 3$, lalu
merata-ratakannya pada level burst. Prediksi burst adalah argmax dari
rata-rata tersebut.

*Skor reliabilitas TSK.* Sistem reliabilitas fuzzy menerima probabilitas hasil
handoff Stage 3, dengan $p_"DL" = (p_"DL1" + p_"DL2") / 2$ sebagai keluarga
model deep learning dan $p_"XGB"$ sebagai keluarga kedua. Setiap frame
diringkas oleh tiga fitur: margin DL $x_1 = p_"DL"^((1)) - p_"DL"^((2))$,
margin XGBoost $x_2$, dan similaritas kosinus $x_3$ antara kedua distribusi
probabilitas. Ketiga fitur diskalakan min–maks dengan parameter yang difit
hanya pada validation. Target pembelajaran pada validation adalah
reliabilitas kontinu

$ Y_i = frac(1, 2) ( bb(1)[hat(y)_"DL" = y_i] p_"DL"(y_i) + bb(1)[hat(y)_"XGB" = y_i] p_"XGB"(y_i) ) $

sehingga frame yang terprediksi benar dengan probabilitas kelas benar tinggi
memperoleh target mendekati satu. Model TSK orde pertama @takagi memakai
fungsi keanggotaan Gaussian dengan pusat 0,15/0,50/0,85 dan simpangan baku
0,20 pada setiap fitur, membentuk $3^3 = 27$ aturan dengan konsekuen linear
yang diestimasi melalui ridge regression ($lambda = 10^(-2)$) pada validation.
Tiga varian agregasi aturan diuji mengikuti @wang2025: penjumlahan standar
atas 27 aturan, bagging dengan 25 estimator, dan agregasi aturan
AdaBoost.R2 yang memilih 18 dari 27 aturan dengan voting strength
$alpha_r = ln(1 / beta_r)$. Keluaran model untuk setiap frame adalah bobot
reliabilitas $w_t in [0, 1]$. Daftar aturan terpilih terdapat pada
Lampiran A.

*Fusi frame, pooling burst, dan triage.* Baseline reliabilitas menggabungkan kedua
keluarga model dengan bobot seimbang pada setiap frame dan merata-ratakan
frame dalam burst secara uniform. Varian fuzzy menggabungkan probabilitas
dengan fusi gamma berbasis margin,

$ gamma_t = frac(x_(t,1), x_(t,1) + x_(t,2)), quad p_"fused,t" = gamma_t p_"DL,t" + (1 - gamma_t) p_"XGB,t" $

lalu merata-ratakan frame dengan bobot reliabilitas (lantai 0,05):

$ p_"seq" = frac(sum_t w_t p_"fused,t", sum_t w_t) $

Skor triage burst adalah $s_B = 100 (1 - overline(w)_B)$, dengan
$overline(w)_B$ rata-rata bobot reliabilitas frame dalam burst; pada
baseline, peran $overline(w)_B$ dimainkan rata-rata probabilitas maksimum
frame. Ambang 30 dan 65
memetakan skor menjadi tiga status: diterima otomatis (*AUTO_ACCEPT*),
peninjauan standar (*STANDARD_REVIEW*), dan peninjauan kritis
(*CRITICAL_REVIEW*).

Prediksi burst adalah argmax dari $p_"seq"$. Konfigurasi lengkap aturan,
fungsi keanggotaan, dan parameter regularisasi mengikuti spesifikasi teknis
pipeline reliabilitas fuzzy pada Lampiran A.
