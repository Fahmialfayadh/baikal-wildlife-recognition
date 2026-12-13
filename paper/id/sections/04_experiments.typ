#import "../template.typ": t3, tbd

#heading(numbering: none)[4 Eksperimen]

#heading(numbering: none)[4.1 Dataset]

Penelitian ini menggunakan subset Baikal dari PACTraD @pactrad, yang dirilis
di Zenodo (record 20475463) dalam 12 arsip. Anotasi dataset mencakup 116,973
citra. Setiap baris anotasi
memuat enam kolom, tanpa ID kamera atau sekuens. Ketiadaan metadata inilah
yang mendasari rekonstruksi pada Bagian 3.3. Kelas latar belakang juga
mencakup lebih dari citra kosong:
`no_animals` berisi citra tanpa satwa dan hard negative, yaitu deteksi yang
ternyata bukan satwa.

Populasi yang masuk ke manifest bukan seluruh 116,973 anotasi. Saat pemulihan,
jumlah citra `deer` dibatasi hingga 12 per burst. Citra dipilih merata sepanjang
burst, sehingga seluruh 1,994 burst tetap terwakili oleh 9,333 citra. Enam kelas
satwa lain dipertahankan tanpa batas per burst. Untuk `no_animals`, 13,506 dari
18,361 anotasi masuk ke manifest.
Sebanyak 4,855 citra tanpa deteksi tidak diproses karena batas komputasi Stage 1.
Karena itu, jumlah `no_animals` pada manifest tidak mewakili seluruh kelas
tersebut.

#figure(
  t3(
    ([Tahap], [Citra]),
    (
      ([Anotasi mentah], [116,973]),
      ([Populasi input manifest Stage 0], [35,923]),
      ([Train sebelum pruning], [26,665]),
      ([Filter rescue ($0.15 <= "conf" < 0.30$)], ([$-110$])),
      ([Pruning berbasis grup ($R = 0.40$)], ([$-10,622$])),
      ([Train akhir], [*15,933*]),
      ([Validation utuh], [3,678]),
      ([Test utuh], [5,580]),
      ([Total dipertahankan], [*25,191*]),
    ),
    align: (left, right),
  ),
  caption: [
    Jumlah citra hingga manifest akhir. Populasi input Stage 0 sudah mencakup
    pemulihan arsip, batas 12 citra `deer` per burst, dan pemrosesan `no_animals`
    yang belum lengkap. Rincian pemilihannya dijelaskan pada Bagian 4.1. Setelah
    split, filter rescue dan pruning hanya diterapkan pada data train.
  ],
  supplement: [Tabel],
) <tab:waterfall>

@tab:distribution merangkum distribusi akhir. Jumlah data pada tiga kelas
mayoritas dibatasi, sedangkan data lima kelas minoritas dipertahankan seluruhnya.
Validation dan test tidak di-prune setelah split. Rasio jumlah data kelas terbesar
terhadap kelas terkecil pada data training turun dari 79.6:1 setelah filter
rescue menjadi 30.5:1 setelah pruning. Rasio 413.2:1 pada anotasi mentah
menggambarkan ketimpangan sebelum pembatasan populasi dan tidak dapat dibaca
sebagai dampak pruning saja.

#figure(
  t3(
    ([Kelas], [Train], [Val], [Test], [Proporsi]),
    (
      ([`wolf`], [127], [35], [34], [0.80%]),
      ([`lynx`], [290], [51], [61], [1.82%]),
      ([`badger`], [616], [88], [160], [3.87%]),
      ([`hare`], [1,592], [217], [331], [9.99%]),
      ([`boar`], [1,682], [226], [337], [10.56%]),
      ([`bear`], [3,875], [718], [1,224], [24.32%]),
      ([`deer`], [3,875], [984], [1,400], [24.32%]),
      ([`no_animals`], [3,876], [1,359], [2,033], [24.33%]),
      ([*Total*], [*15,933*], [*3,678*], [*5,580*], []),
    ),
    align: (left, right, right, right, right),
    widths: (2.0fr, 1fr, 0.95fr, 0.95fr, 0.95fr),
    size: 7.7pt,
  ),
  caption: [
    Distribusi kelas akhir. `Proporsi` menunjukkan bagian kelas dari seluruh
    data train. Baris terakhir memuat jumlah untuk tiap split.
  ],
  supplement: [Tabel],
) <tab:distribution>

#heading(numbering: none)[4.1.1 Karakteristik Dataset]

Sebelum pemodelan, arsip ini sudah menunjukkan pola yang memengaruhi desain
alur data. Ketersediaan bounding box berbeda tajam antar kelas: box hanya
tersedia pada 7.3% citra `hare` dan 50.3% citra `badger`, sementara lebih dari
98% citra `deer`, `boar`, dan `bear` sudah memiliki box. Citra berulang juga
terkonsentrasi pada kelas mayoritas. Rata-rata satu burst memuat 42.9 citra
`deer` dan 93.2 citra `bear`, dibandingkan kurang dari sepuluh citra pada
kelas yang jarang. Karena itu, cakupan per kelas diperiksa saat memilih
ambang. Uji pada Bagian 3.2 menetapkan satu nilai bersama, yaitu 0.15. Selain
itu, dalam urutan baris `dataset.json`, 99.87% pasangan citra yang bersebelahan
memiliki resolusi sama. Pada pasangan yang sama-sama memiliki bounding box,
rata-rata IoU-nya 0.9363. Pola ini menjadi salah satu petunjuk untuk
menggunakan burst hasil rekonstruksi sebagai unit split dan pruning.

Resolusi dan mode warna juga beragam. Hash latar dikelompokkan menurut
resolusi asal sebelum citra diubah ke $384 times 384$. Citra siang berupa RGB,
sedangkan citra inframerah menyerupai grayscale dan memiliki pola noise
berbeda. Augmentasi yang direncanakan menyesuaikan transformasi warna dengan
mode citra. Path B memuat citra yang tetap tidak memiliki deteksi, sehingga
komposisi kelasnya mengikuti pola ketersediaan bounding box dan tidak merata
di seluruh arsip.

#heading(numbering: none)[4.2 Protokol Eksperimen]

*Split.* Validation memisahkan klaster proksi lokasi hasil rekonstruksi dari
training. Ini menguji generalisasi ke klaster latar yang tidak muncul saat
training, bukan secara langsung ke lokasi kamera yang telah diverifikasi.
Test memisahkan burst, tetapi tidak mengharuskan klaster proksi lokasinya
terpisah dari training. Karena itu, test mengukur kinerja pada kejadian baru
dan dapat mencakup lokasi yang sama maupun berbeda. Kedua split memberi
informasi berbeda. Test tidak dapat ditafsirkan sebagai evaluasi khusus untuk
lokasi yang sudah dikenal.

*Metrik.* Citra `deer` dibatasi per burst saat pemulihan arsip, sebelum split.
Pruning berbasis kuota setelah split tetap hanya diterapkan pada training.
Akibatnya, proporsi kelas pada set evaluasi berbeda dari benchmark asli.
Accuracy dan weighted F1 dapat
didominasi kelas mayoritas. Karena itu, metrik utama adalah macro F1 untuk
delapan kelas, disertai balanced accuracy dan recall tiap kelas. Hasil untuk
`wolf`, `lynx`, `badger`, dan `hare` diperhatikan secara khusus karena
keputusan desain dalam penelitian ini terutama ditujukan pada kelas-kelas
tersebut.

Evaluasi dilakukan pada dua tingkat. Metrik citra-level dihitung dari prediksi
tiap citra yang dipertahankan dan menggambarkan kinerja model klasifikasi.
Metrik burst-level menggabungkan prediksi dalam satu burst sesuai Bagian 3.5
dan menggambarkan kinerja keputusan per kejadian. Karena unit evaluasinya
berbeda, skor kedua tingkat tidak dibandingkan sebagai perubahan langsung.
Perbandingan pengaruh aturan agregasi dilakukan berpasangan pada burst yang
sama, seperti dijelaskan pada Bagian 4.3.4.

*Model.* @tab:matrix merangkum konfigurasi yang direncanakan. M1 menjadi
pembanding non-deep. M2a dan M2b membandingkan dua backbone yang di-fine-tune.
Perbandingan ini menilai pilihan model, bukan mengisolasi dampak fine-tuning.
Backbone untuk embedding beku M1 belum ditentukan (Bagian 3.4). M3a dan M3b
dirancang memakai model klasifikasi yang sama dan hanya berbeda pada aturan
agregasi, agar perbandingan pada Bagian 4.3.4 bersifat berpasangan.

#figure(
  t3(
    ([ID], [Konfigurasi], [Tujuan]),
    (
      ([M1], [embedding beku, XGBoost], [baseline non-deep]),
      ([M2a], [ConvNeXt V2-Tiny, dua jalur], [fine-tuning]),
      ([M2b], [DINOv2-Base, dua jalur], [backbone self-supervised]),
      ([M3a], [M2 + kalibrasi + pooling], [baseline agregasi]),
      ([M3b], [M2 + kalibrasi + Sugeno], [bobot berbasis keandalan]),
    ),
    align: (left, left, left),
    size: 7.4pt,
    widths: (0.7cm, 1.3fr, 1fr),
  ),
  caption: [
    Rancangan eksperimen. Semua konfigurasi M2 menggunakan logit adjustment.
M3a dan M3b memakai bobot model yang sama. Keduanya hanya berbeda pada aturan
agregasi.
  ],
  supplement: [Tabel],
) <tab:matrix>

Rencana eksperimen menetapkan seed 42, konfigurasi augmentasi yang sama
(@tab:augmentation), dan satu manifest split untuk semua model. Skalar suhu
serta eksponen logit adjustment akan dipilih pada validation. Test baru
digunakan setelah keputusan model dan parameter ditetapkan.

*Preprocessing.* Kode preprocessing dirancang menghasilkan citra RGB
$384 times 384$ dalam 13 shard WebDataset, sidecar JSON, dan `index.parquet`
berisi shard, key, split, rute, serta fitur ROI. Sembilan fitur tabular akan
digabungkan dengan embedding untuk M1. M1 dan model deep learning direncanakan
menerima citra yang sama, tetapi perbandingan ini tidak mengisolasi satu faktor:
M1 memakai XGBoost, sedangkan M2 memakai head neural. Kode materialisasi sudah
tersedia. Manifest final telah diperiksa: semua kelas tersedia pada validation,
tidak ada burst yang melintasi split, dan tidak ada overlap klaster proksi
lokasi antara training dan validation.

#heading(numbering: none)[4.3 Hasil dan Status Eksperimen]

Hasil yang dapat dilaporkan saat ini berasal dari audit routing dan manifest.
Stage 2 masih dikerjakan dan hasil model belum tersedia di naskah ini. Kalibrasi
serta agregasi burst pada Stage 3 belum dimulai. Tabel eksperimen yang belum
memiliki hasil tetap memuat tanda em dash.

#heading(numbering: none)[4.3.1 Audit Kurasi]

Manifest memenuhi dua pemeriksaan pemisahan: satu burst tidak menyumbang citra
ke lebih dari satu split, dan klaster proksi lokasi tidak muncul sekaligus pada
training dan validation. Semua kelas terwakili pada tiap split. Validation
mencakup 10.0% populasi kelas `badger`, `hare`, `boar`, dan `bear`, hingga
16.9% untuk `wolf`. Test mencakup 15.0% untuk `boar` dan `deer`, hingga 18.2%
untuk `badger`. Setelah filter rescue, pruning berbasis grup tidak mengurangi
lima kelas minoritas. Pengurangan 10,622 citra hanya berasal dari `bear`,
`deer`, dan `no_animals`, yang masing-masing disisakan 3,875–3,876 citra.
Training berakhir dengan 15,933 citra dari 26,665 citra awal, sesuai anggaran
komputasi 14,000–16,000.

Water filling membagi anggaran berdasarkan kuota kelas, lalu kuota burst.
Pilihan ini mempertimbangkan ukuran burst yang sangat bervariasi: beberapa
burst `bear` berisi lebih dari seribu citra, sementara banyak burst lain jauh
lebih pendek. Batas yang sama untuk setiap burst tidak memperhitungkan
perbedaan ukuran tersebut. Average linkage pada pengelompokan proksi lokasi
juga digantikan dengan complete linkage. Pada konfigurasi diagnostik average
linkage 0.25, burst inframerah berkontras rendah tergabung dan 98.6% citra
`wolf` serta 98.9% citra `hare` masuk ke satu klaster. Karena konfigurasi
complete memakai ambang 0.10, perbandingan ini mendukung pilihan konfigurasi
akhir, tetapi tidak mengisolasi dampak linkage dari dampak ambang.

#heading(numbering: none)[4.3.2 Audit Routing]

Angka cakupan berikut berasal dari snapshot hybrid Stage 1 sebelum pemulihan
lanjutan, yang mencakup 110,305 citra. Denominator ini berbeda dari
populasi 35,923 citra yang masuk ke manifest akhir. Pada snapshot tersebut,
routing hybrid menaikkan cakupan Path A `wolf` dari 93.2% menjadi 99.0%,
`badger` dari 59.6% menjadi 63.5%, `hare` dari 10.9% menjadi 13.8%, dan
`no_animals` dari 22.2% menjadi 38.2%. Cakupan `deer`, `boar`, dan `bear`
berada di atas 99.8% setelah routing. Setelah split, filter train mengeluarkan
110 crop satwa hasil rescue pada rentang confidence $0.15 <= "conf" < 0.30$,
setara 0.4% dari data train sebelum pruning. Rentang ini mencakup false positive
vegetasi pada audit visual citra inframerah `wolf`. Hasil tersebut tidak berarti
semua 110 crop yang dikeluarkan merupakan false positive.

#heading(numbering: none)[4.3.3 Klasifikasi]

Hasil M1–M2 belum tersedia untuk dilaporkan. @tab:classification disiapkan untuk
melaporkan macro F1 dan balanced accuracy pada validation, serta recall untuk
empat kelas ekor yang disorot.
M2a dan M2b membandingkan backbone ConvNeXt V2-Tiny dan DINOv2-Base dengan
kurasi yang sama. M1 menjadi baseline non-deep, tetapi backbone embeddingnya
belum ditentukan. Karena itu, perbandingan M1 dengan M2 tidak mengisolasi
dampak fine-tuning. Recall `wolf`, `lynx`, `badger`, dan `hare` akan
menunjukkan kinerja kelas yang jarang. Saat hasil lengkap tersedia, recall
untuk delapan kelas tetap perlu dilaporkan.

#figure(
  t3(
    ([Model], [Macro F1], [Balanced accuracy], [`wolf`], [`lynx`], [`badger`], [`hare`]),
    (
      ([M1], [#tbd], [#tbd], [#tbd], [#tbd], [#tbd], [#tbd]),
      ([M2a], [#tbd], [#tbd], [#tbd], [#tbd], [#tbd], [#tbd]),
      ([M2b], [#tbd], [#tbd], [#tbd], [#tbd], [#tbd], [#tbd]),
    ),
    size: 7.6pt,
    align: (left, center, center, center, center, center, center),
    widths: (1.15cm, 0.8fr, 0.75fr, 0.8fr, 0.8fr, 0.95fr, 0.8fr),
  ),
  caption: [
    Macro F1, balanced accuracy, dan recall empat kelas ekor pada validation
    yang memisahkan klaster proksi lokasi.
  ],
  supplement: [Tabel],
) <tab:classification>

#heading(numbering: none)[4.3.4 Agregasi Burst]

@tab:aggregation disiapkan untuk membandingkan uniform pooling,
confidence-weighted pooling, dan rule base Sugeno dengan model serta logit
terkalibrasi yang sama. Perbandingan ini akan menguji apakah sinyal mutu visual
menambah manfaat di luar confidence model. Metrik citra-level dilaporkan
terpisah, sebab unitnya berbeda dari metrik burst-level.

Ketiga metode memakai model, logit, dan skalar suhu yang sama. Setiap burst
pada test diproses dengan ketiga aturan agregasi, sehingga perbandingan
antaraturan berpasangan pada kumpulan kejadian dan panjang burst yang sama.
Hasil prediksi citra tunggal dicantumkan sebagai konteks, bukan sebagai
pembanding langsung terhadap skor burst-level.

#figure(
  t3(
    ([Metode], [Macro F1], [Balanced accuracy], [Unit]),
    (
      ([Citra tunggal], [#tbd], [#tbd], [Citra]),
      ([Uniform pooling], [#tbd], [#tbd], [Burst]),
      ([Confidence-weighted], [#tbd], [#tbd], [Burst]),
      ([Sugeno, 27 aturan], [#tbd], [#tbd], [Burst]),
    ),
    size: 7.6pt,
    align: (left, center, center, center),
    widths: (1.5fr, 0.8fr, 0.8fr, 0.9fr),
  ),
  caption: [
    Hasil pada test untuk model klasifikasi terpilih. Baris citra tunggal
    melaporkan metrik citra-level, sedangkan tiga baris lainnya melaporkan metrik
    burst-level. Perbandingan langsung hanya dilakukan di antara metode
    agregasi, dengan model dan skalar suhu yang sama.
  ],
  supplement: [Tabel],
) <tab:aggregation>

#heading(numbering: none)[4.3.5 Ablasi]

@tab:ablation merangkum dua ablasi model yang direncanakan: pruning dan logit
adjustment. Ablasi pruning akan menyamakan jumlah citra train dan kuota tiap
kelas agar yang dibandingkan adalah cara memilih citra dalam burst. Kedua
ablasi memakai backbone, seed, dan split yang sama. Dampaknya dinilai dengan
macro F1 validation. Perbandingan linkage dibahas
sebagai diagnostik pengelompokan, bukan ablasi model. Uji average linkage pada
0.25 dan complete linkage pada 0.10 mengubah metode sekaligus ambang, sehingga
tidak mengisolasi pengaruh linkage. Jika pengaruh linkage hendak diukur,
ambangnya perlu disamakan dan hasilnya dilaporkan sebagai jumlah klaster,
cakupan kelas pada validation, serta kelayakan split. Hasil ablasi model belum
tersedia.

#figure(
  t3(
    ([Ablasi], [Perbandingan], [Ukuran]),
    (
      ([Pruning train], [acak per kelas vs water filling per burst (kuota sama)], [Macro F1 validation]),
      ([Logit adjustment], [tanpa vs dengan], [Macro F1 validation]),
    ),
    align: (left, left, left),
    size: 7.6pt,
    widths: (1.3fr, 1.5fr, 0.8fr),
  ),
  caption: [
    Ukuran evaluasi untuk ablasi model yang direncanakan. Hasil belum tersedia.
  ],
  supplement: [Tabel],
) <tab:ablation>

#heading(numbering: none)[4.4 Pembahasan]

Temuan yang sudah diperoleh berkaitan dengan kurasi dan routing. Filter rescue
membuang 110 crop satwa dengan confidence deteksi rendah. Pruning mengurangi
10,622 citra training dari kelas `bear`, `deer`, dan `no_animals`. Routing
menentukan apakah model menerima crop atau citra utuh. Dalam burst panjang,
pemilihan menyebar ke beberapa rentang urutan, tetapi audit ini belum mengukur
berapa banyak redundansi yang benar-benar dihilangkan. Hanya lima citra `lynx`
dan 16 citra `wolf` yang tidak memiliki box. Jumlah itu menjadi alasan untuk
memakai satu head bagi kedua jalur, tetapi manfaat rancangan tersebut belum
diketahui. Hasil ablasi model pada Bagian 4.3.5 juga belum tersedia.

#heading(numbering: none)[4.5 Ancaman terhadap Validitas]

*Proporsi kelas.* Saat pemulihan, jumlah citra `deer` dibatasi hingga 12 per
burst sebelum split. Langkah ini berbeda dari pruning berbasis kuota,
yang hanya diterapkan pada training. Akibatnya, kelas ini mencakup sekitar
seperempat data validation dan test, bukan tiga perempat
seperti pada benchmark lengkap. Karena itu, angka PACTraD yang telah
dipublikasikan hanya dapat dibandingkan pada tingkat protokol, bukan secara
numerik. Macro F1 digunakan sebagai metrik utama. Pembatasan ini
mengurangi jumlah citra `deer` yang perlu dipulihkan dari 85,528 menjadi
9,333. Setelah pruning, 3,875 citra `deer` tersisa pada data training.

*Cakupan `no_animals`.* Dari 18,361 anotasi awal, hanya 13,506 citra yang
masuk ke manifest. Sebanyak 4,855 citra tanpa deteksi tidak diproses pada Stage 1
karena keterbatasan komputasi. Karena itu, kelas `no_animals` pada manifest
tidak mewakili seluruh komposisi kelas tersebut. Keterbatasan ini perlu
dipertimbangkan saat menafsirkan metrik kelas latar dan saat menerapkan model
pada arsip lain.

*Routing pada citra baru.* Eksperimen mempertahankan box dari anotasi PACTraD
dan menjalankan MDV6 hanya pada citra yang belum memiliki box. Pada citra baru
tanpa anotasi box, MDV6 harus dijalankan pada semua citra. Cakupan routing yang
dilaporkan di sini tidak mengukur skenario inferensi penuh tersebut.

*Proksi lokasi.* Tidak tersedia ID kamera, sehingga lokasi hanya didekati
dari hash latar belakang. Dua kamera berbeda dengan latar hampir sama pada
resolusi yang sama dapat tergabung dalam satu klaster. Sebaliknya, satu kamera
yang citranya memiliki resolusi berbeda dikelompokkan secara terpisah dan dapat muncul pada
split berbeda. Kedua jenis kesalahan mengubah derajat pemisahan lokasi.
Arah dampaknya bergantung pada alokasi klaster.

*Satu seed.* Rencana eksperimen menggunakan satu seed. Jika eksperimen
dijalankan, variasi hasil antar-seed tidak dapat diukur dan selisih kecil pada
fine-tuning perlu ditafsirkan dengan hati-hati. Perbandingan agregasi dirancang
berpasangan dengan bobot model yang sama.

*Model pembanding beku.* Backbone untuk embedding M1 belum dipilih. Pilihan
tersebut perlu ditetapkan sebelum hasil dibandingkan dengan M2. Tanpa backbone
yang sama, perbandingan tidak mengisolasi dampak fine-tuning.

*Skor mutu visual.* P4 belum memiliki rumus untuk menggabungkan confidence
deteksi, ukuran box, mode warna, ketajaman, dan kontras menjadi skor $u_2$.
Sebelum rumus tersebut ditetapkan, agregasi Sugeno dan skor triage belum dapat
direproduksi.

*Batas burst.* Dataset tidak menyediakan timestamp atau ID sekuens kamera.
`seq_idx` hanya menunjukkan urutan baris `dataset.json`, bukan urutan waktu
yang terverifikasi. Rekonstruksi juga memakai kelas anotasi, resolusi, dan
ambang IoU tetap 0.50 pada box pertama. Satwa yang bergerak cukup jauh di antara
dua citra berurutan dapat terbagi menjadi dua burst; sebaliknya, dua satwa yang
menempati area serupa dapat tergabung. Karena label kelas dipakai untuk
membentuk grup, burst hasil rekonstruksi homogen menurut label secara
definisi. Grup ini mendukung split dan pruning offline, tetapi tidak dapat
langsung digunakan untuk mengelompokkan citra baru saat inferensi. Skor
agregasi pada test juga hanya berlaku untuk grup yang dibentuk dari anotasi,
bukan untuk kejadian nyata yang mungkin memuat beberapa spesies. Pengelompokan
tanpa label dan validasi pada sekuens kamera yang terverifikasi masih diperlukan.
Kesalahan rekonstruksi tetap dapat memengaruhi split dan mungkin lebih terasa
pada kelas langka yang memiliki lebih sedikit citra.

*Noise anotasi.* Label diberikan pada citra, bukan pada kejadian. Kelas
`no_animals` juga mencampur citra yang benar-benar kosong dengan citra berisi
satwa yang tidak teranotasi. Jika citra berisi `hare` diberi label latar
belakang, kesalahan tersebut menjadi false negative yang tidak dapat diperbaiki
oleh loss. Mempertahankan deteksi keliru ber-box sebagai hard negative membantu
mengurangi ambiguitas ini, tetapi tidak menghilangkannya.
