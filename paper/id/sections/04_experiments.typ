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

Pada level burst, test memuat 794 burst dengan 5.580 frame. Median jumlah
frame per burst adalah 1: sebanyak 434 burst (54,7%) berisi satu frame,
sedangkan burst terbesar berisi 522 frame (`no_animals_b02324`).
Konsekuensinya, agregasi per burst terutama bekerja pada 360 burst
multi-frame, dan kelas `hare` serta `wolf` masing-masing hanya memiliki
4 burst uji.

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
berbeda. Augmentasi menyesuaikan transformasi warna dengan mode citra. Path B memuat citra yang tetap tidak memiliki deteksi, sehingga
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
berbeda, skor kedua tingkat dilaporkan sebagai ukuran terpisah. Perbandingan
pengaruh aturan agregasi dilakukan berpasangan pada burst yang sama, seperti
dijelaskan pada Bagian 4.3.4.

Metrik probabilitas memakai expected calibration error (ECE) dengan 10 bin
lebar sama atas confidence burst dan Brier score multiclass. Recall kelas
langka adalah rata-rata recall empat kelas (`wolf`, `lynx`, `badger`, `hare`).
Kualitas flag triage diukur dengan proporsi error tertangkap pada ambang
operasi, presisi antrean (proporsi burst ter-flag yang memang salah), beban
peninjauan (proporsi burst yang ditinjau), dan luas di bawah kurva
receiver operating characteristic untuk deteksi error. Varian terpilih pada
pipeline reliabilitas dipilih dengan Macro-F1 tertinggi dan ECE terendah sebagai
tie-breaker; pemilihan ini bersifat post-hoc pada test dan dicatat pada
Bagian 4.5.

*Model.* @tab:matrix merangkum konfigurasi yang dijalankan. M1 menjadi
pembanding non-deep. M2a dan M2b adalah dua backbone deep learning yang
dilatih pada manifest yang sama dan dipakai bersama pada Stage 3. Pipeline
Pipeline reliabilitas membandingkan empat pendamping hilir pada probabilitas yang sama:
baseline uniform, dekomposisi fusi gamma tanpa bobot fuzzy, dan tiga varian
pembobotan TSK.

#figure(
  t3(
    ([ID], [Konfigurasi], [Tujuan]),
    (
      ([M1], [embedding DINOv2 beku + PCA, XGBoost], [baseline non-deep]),
      ([M2a], [ConvNeXt V2-Tiny, dua jalur], [model deep learning 1]),
      ([M2b], [DINOv2-Base, dua jalur], [model deep learning 2]),
      ([Stage 3], [kalibrasi per backbone + perataan tiga model], [agregasi burst sederhana]),
      ([Reliabilitas], [fusi gamma + bobot reliabilitas TSK + triage], [skor reliabilitas dan flag]),
    ),
    align: (left, left, left),
    size: 7.4pt,
    widths: (0.7cm, 1.3fr, 1fr),
  ),
  caption: [
    Konfigurasi yang dijalankan. Semua konfigurasi M2 menggunakan logit
    adjustment. Stage 3 dan pipeline reliabilitas memakai probabilitas model yang sama; keduanya
    berbeda pada cara probabilitas digabungkan dalam satu burst.
  ],
  supplement: [Tabel],
) <tab:matrix>

Eksperimen Stage 2 memakai seed 42 dan konfigurasi pada
`configs/stage2_v1.yaml`; tahap agregasi memakai seed 5054251004. Augmentasi
(@tab:augmentation) dan satu manifest split berlaku sama untuk semua model.
Skalar suhu difit pada validation; eksponen logit adjustment ditetapkan pada
0,75. Pemilihan varian reliabilitas dan analisis sensitivitas ambang dilaporkan sebagai
analisis post-hoc pada test (Bagian 4.5).

*Preprocessing.* Kode preprocessing dirancang menghasilkan citra RGB
$384 times 384$ dalam 13 shard WebDataset, sidecar JSON, dan `index.parquet`
berisi shard, key, split, rute, serta fitur ROI. Sepuluh fitur tabular
digabungkan dengan embedding untuk M1. M1 dan model deep learning menerima
citra yang sama, dengan perbandingan yang membaca efek fine-tuning,
augmentasi, dan logit adjustment secara bersamaan: M1 memakai XGBoost,
sedangkan M2 memakai head neural. Kode materialisasi sudah tersedia. Manifest final telah diperiksa: semua kelas tersedia pada validation,
tidak ada burst yang melintasi split, dan tidak ada overlap klaster proksi
lokasi antara training dan validation.

#heading(numbering: none)[4.3 Hasil dan Status Eksperimen]

Bagian ini melaporkan audit data, kinerja klasifikasi ketiga model,
agregasi burst Stage 3, dan hasil skor reliabilitas fuzzy. Angka Stage 2
merujuk pada artefak metrik per model; angka agregasi merujuk pada hasil
evaluasi Stage 3 dan pipeline reliabilitas pada split test yang sama (794 burst, 5.580 frame).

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

@tab:classification melaporkan kinerja frame-level pada validation, yaitu
split yang memisahkan klaster proksi lokasi dari training. M2b mencapai
Macro-F1 tertinggi pada validation (0,9494), diikuti M2a (0,8804) dan M1
(0,8133). Recall kelas langka terendah pada validation terjadi pada `wolf`
untuk M1 (0,7143); ketiga model memiliki recall `lynx` yang sama (0,9216).
Kesenjangan terbesar pada validation terjadi pada `bear`: recallnya 0,3726
pada M1, 0,5000 pada M2a, dan 0,7163 pada M2b. Pola ini menunjukkan
kesulitan generalisasi ke klaster proksi lokasi baru terutama pada `bear`.

#figure(
  t3(
    ([Model], [Macro F1], [Balanced accuracy], [`wolf`], [`lynx`], [`badger`], [`hare`]),
    (
      ([M1], [0,8133], [0,8638], [0,7143], [0,9216], [0,9318], [0,9770]),
      ([M2a], [0,8804], [0,9025], [0,9143], [0,9216], [0,9545], [0,9539]),
      ([M2b], [0,9494], [0,9401], [0,9429], [0,9216], [0,9886], [0,9631]),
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

Pada test, Macro-F1 frame-level adalah 0,8596 untuk M1, 0,8751 untuk M2a, dan
0,8540 untuk M2b, dengan balanced accuracy berturut-turut 0,9078, 0,9351, dan
0,9136. Recall `bear` pada test naik menjadi 0,9363 (M1), 0,9346 (M2a), dan
0,7827 (M2b). Perbedaan peringkat antar-split pada `bear` memperlihatkan
peran pemisahan klaster proksi lokasi pada validation: validation mengukur
generalisasi ke latar baru, sedangkan test mengukur kinerja pada burst baru
yang dapat berasal dari klaster proksi lokasi yang sama dengan training.

#heading(numbering: none)[4.3.4 Agregasi Burst]

@tab:aggregation melaporkan agregasi Stage 3 pada test. Perataan probabilitas
tiga model pada level frame menghasilkan Macro-F1 0,8845. Perataan yang sama
pada level burst menghasilkan Macro-F1 0,9544, recall kelas langka 0,9907,
dan Brier 0,0361. Setiap model tunggal pada level burst berada pada kisaran
Macro-F1 0,9378–0,9432, sehingga penggabungan ketiga model pada level burst
memberikan Macro-F1 tertinggi di antara konfigurasi Stage 3. Baris frame
pada tabel melaporkan unit citra sebagai konteks level unit.

#figure(
  t3(
    ([Metode], [Macro F1], [Rare recall], [Brier], [Unit]),
    (
      ([M2a (DL1) saja, terkalibrasi], [0,9378], [0,9722], [0,0581], [Burst]),
      ([M2b (DL2) saja, terkalibrasi], [0,9420], [0,9815], [0,0516], [Burst]),
      ([XGBoost saja], [0,9432], [0,9514], [0,0373], [Burst]),
      ([DL1 + DL2], [0,9494], [0,9815], [0,0456], [Burst]),
      ([Frame pooled, tiga model], [0,8845], [0,9850], [0,2256], [Frame]),
      ([*Stage 3 final, burst pooled*], [*0,9544*], [*0,9907*], [*0,0361*], [Burst]),
    ),
    size: 7.6pt,
    align: (left, center, center, center, center),
    widths: (1.5fr, 0.8fr, 0.8fr, 0.7fr, 0.7fr),
  ),
  caption: [
    Ablasi agregasi Stage 3 pada test. Semua baris burst memakai skalar suhu
    yang sama. Perbandingan dampak agregasi dibaca pada baris frame pooled
    terhadap baris final dengan unit yang berbeda dinyatakan secara eksplisit.
  ],
  supplement: [Tabel],
) <tab:aggregation>

@fig:perclass menunjukkan F1 per kelas untuk Stage 3 final dan pipeline reliabilitas.
Selisih per kelas berukuran kecil dan tersebar pada kedua arah. Kelas `hare`
dan `wolf` memperoleh F1 0,8889 pada kedua pipeline dengan dukungan
masing-masing 4 burst uji, sehingga satu burst setara 25 poin recall pada
kelas tersebut. Perbandingan langsung antara kedua pipeline memberikan
5 burst dengan prediksi berbeda (3 burst benar pada pipeline reliabilitas
melawan 2 burst sebaliknya), dengan $Delta "Macro-F1" = +0{,}0048$ dan
interval bootstrap 95% $[-0{,}0013, +0{,}0135]$ yang mencakup nol.

#figure(
  image("../figures/fig3_per_class_f1.png", width: 100%),
  caption: [
    F1 per kelas pada test: Stage 3 final dibandingkan pipeline reliabilitas varian
    terpilih. Dukungan per kelas dilaporkan pada Bagian 4.1.
  ],
  supplement: [Gambar],
) <fig:perclass>

#heading(numbering: none)[4.3.5 Kalibrasi dan Skor Reliabilitas Fuzzy]

@tab:kkcal membandingkan pipeline hilir reliabilitas pada probabilitas dan burst yang
sama. Baseline reliabilitas mencapai Macro-F1 0,9591 dibandingkan 0,9544 pada
Stage 3 final (@tab:aggregation) karena perataan diformulasikan per keluarga
model ($0{,}5 p_"DL" + 0{,}5 p_"XGB"$, setara bobot efektif $0{,}25$ M2a,
$0{,}25$ M2b, dan $0{,}50$ M1), bukan bobot merata per model tunggal. Keempat
varian reliabilitas menghasilkan prediksi kelas yang identik pada test,
dengan nol perbedaan prediksi antarvarian; perbedaan antarvarian terlihat
pada kualitas probabilitas burst. Baris gamma uniform memisahkan peran
fusi gamma dari peran bobot reliabilitas: penurunan ECE terbesar dari
baseline terjadi pada langkah fusi gamma (0,0183 menjadi 0,0093), sedangkan
bobot fuzzy mencapai Brier terendah (0,0308) dengan ECE 0,0122. Kesamaan label
prediksi di antara varian TSK menunjukkan bahwa arah klasifikasi telah
didominasi oleh fusi $gamma_t$, sementara keunggulan `TSK + AdaBoost.R2`
terletak pada pengurangan kompleksitas basis aturan dari 27 menjadi 18 aturan
aktif (reduksi 33,3%) dengan RMSE/MAE target terbaik pada seleksi varian.

Analisis basis aturan terpilih pada Lampiran A memperjelas pola pembobotan
reliabilitas tiap frame. Aturan dengan voting strength tertinggi adalah `R24`
(tinggi/tinggi/rendah, $alpha = 2{,}9824$) dan `R26` (tinggi/tinggi/tinggi,
$alpha = 2{,}0180$), menandakan reliabilitas tinggi ketika kedua keluarga model
memiliki margin keputusan yang tegas. Aturan `R8` (rendah/tinggi/tinggi,
$alpha = 1{,}1785$) memperoleh koefisien konsekuen besar pada margin XGBoost
($+2{,}8296 x_2$), sehingga frame dengan margin visual DL rendah tetap dapat
dipertahankan apabila sinyal metadata dan embedding beku dari XGBoost kuat.
Sebaliknya, sembilan aturan yang tereliminasi oleh AdaBoost.R2, seperti `R0`
(rendah/rendah/rendah) dan `R18`–`R20` (margin DL tinggi namun margin
XGBoost rendah), merepresentasikan kondisi ambiguitas maupun konflik antarmodel
yang ditekan bobotnya saat agregasi burst.

Bootstrap berpasangan pada level burst (1.000x resample, seed 0) untuk
pipeline lengkap AdaBoost.R2 terhadap baseline reliabilitas memberikan
$Delta "ECE" = -0{,}0061$ dengan interval 95% $[-0{,}0119, -0{,}0003]$ dan
$Delta "Brier" = -0{,}0031$ dengan interval 95% $[-0{,}0055, -0{,}0006]$.
Selisih bobot fuzzy terhadap fusi gamma uniform memberikan
$Delta "ECE" = +0{,}0008$ dengan interval 95% $[-0{,}0030, +0{,}0049]$ dan
$Delta "Brier" = -0{,}0003$ dengan interval 95% $[-0{,}0011, +0{,}0007]$;
kedua interval mencakup nol, sehingga pengaruh tambahan bobot fuzzy pada
kedua metrik ini berada dalam rentang ketidakpastian resample pada test ini.
Kualitas skor reliabilitas terhadap target pada test adalah RMSE/MAE
0,3154/0,1097 untuk TSK standar, 0,3154/0,1096 untuk bagging, dan
0,3003/0,1606 untuk AdaBoost.R2.

#figure(
  t3(
    ([Metode], [Macro F1], [Rare recall], [ECE], [Brier]),
    (
      ([Baseline reliabilitas (0,5, uniform)], [0,9591], [1,0000], [0,0183], [0,0338]),
      ([Fusi gamma, bobot uniform], [0,9591], [1,0000], [0,0093], [0,0311]),
      ([TSK standar], [0,9591], [1,0000], [0,0128], [0,0315]),
      ([TSK + bagging], [0,9591], [1,0000], [0,0128], [0,0315]),
      ([*TSK + AdaBoost.R2*], [*0,9591*], [*1,0000*], [*0,0122*], [*0,0308*]),
    ),
    size: 7.6pt,
    align: (left, center, center, center, center),
    widths: (1.6fr, 0.8fr, 0.9fr, 0.7fr, 0.7fr),
  ),
  caption: [
    Kalibrasi pipeline reliabilitas pada test (794 burst). Baris fusi gamma tanpa bobot
    fuzzy berfungsi sebagai dekomposisi atribusi penurunan ECE. Varian
    terpilih menyediakan skor reliabilitas untuk flag pada Bagian 4.3.6.
  ],
  supplement: [Tabel],
) <tab:kkcal>

#figure(
  image("../figures/fig1_kk_calibration.png", width: 100%),
  caption: [
    ECE dan Brier keempat titik banding reliabilitas; nilai lebih rendah lebih baik.
  ],
  supplement: [Gambar],
) <fig:kkcalibration>

#heading(numbering: none)[4.3.6 Flag Triage]

@tab:triage memuat status varian terpilih beserta error aktualnya. Flag pada
ambang 30/65 menempatkan 38 burst (4,8%) ke antrean peninjauan dan menangkap
9 dari 15 error (60%). Presisi antrean gabungan adalah 23,7%, sekitar
12,5 kali base rate error 1,9%. Bucket *CRITICAL_REVIEW* saja menangkap
4 dari 15 error dengan 10 peninjauan. Keempat varian reliabilitas menangkap jumlah
error yang sama pada ambang yang sama, dengan beban peninjauan 3,5–5,7%
bergantung varian; pada anggaran peninjauan tetap 25%, proporsi error
tertangkap mencapai 0,8667 untuk semua varian.

#figure(
  t3(
    ([Status], [Burst], [Error], [Error rate]),
    (
      ([*AUTO_ACCEPT*], [756], [6], [0,8%]),
      ([*STANDARD_REVIEW*], [28], [5], [17,9%]),
      ([*CRITICAL_REVIEW*], [10], [4], [40,0%]),
    ),
    size: 7.6pt,
    align: (left, right, right, right),
    widths: (1.5fr, 0.8fr, 0.8fr, 0.9fr),
  ),
  caption: [
    Status triage varian terpilih pada ambang 30/65 dan error aktual pada test.
  ],
  supplement: [Tabel],
) <tab:triage>

Ambang confidence sederhana ($"conf" <= 0{,}8$) menangkap 9 error yang sama
dengan 24 burst ditinjau dan presisi 0,375 pada test ini. Area di bawah kurva
ranking $1 - "confidence"$ varian terpilih adalah 0,9111, dibandingkan 0,8778
untuk skor triage fuzzy. Interval bootstrap 95% untuk selisih AUC tersebut
adalah $[-0{,}0698, -0{,}0033]$, sepenuhnya di bawah nol. Perbedaan ini terjadi
karena $1 - "confidence"$ mengukur ketidakyakinan langsung pada distribusi
akhir gabungan, sedangkan skor triage fuzzy $s_B = 100(1 - overline(w)_B)$
menangkap ketidaksepakatan struktural antara keluarga visual DL dan tabular
XGBoost. Pemilihan sinyal untuk antrean kurator dengan demikian
memperhitungkan keterbacaan aturan reliabilitas di samping angka penangkapan
error. Sementara itu, enam error yang tetap lolos pada status *AUTO_ACCEPT*
berasal dari kasus di mana kedua keluarga model sama-sama memberi confidence
tinggi pada kelas yang keliru akibat kemiripan latar atau tekstur, sehingga
margin $x_1, x_2$ dan keselarasan kosinus $x_3$ bernilai tinggi secara bersamaan.

#figure(
  image("../figures/fig4_triage_risk_coverage.png", width: 100%),
  caption: [
    Error tertangkap terhadap jumlah burst ditinjau untuk keempat varian reliabilitas.
    Titik pada kurva varian terpilih menandai ambang operasi 30/65.
  ],
  supplement: [Gambar],
) <fig:triagecurve>

Sensitivitas ambang bawah pada skor varian terpilih menunjukkan tradeoff
beban dan penangkapan: ambang 26 menangkap 10 dari 15 error dengan 41 burst
ditinjau, ambang 40 menangkap 9 dari 15 error dengan 31 burst ditinjau.
Simulasi oracle dengan koreksi sempurna atas burst ter-flag menaikkan
Macro-F1 varian terpilih dari 0,9591 menjadi 0,9657; angka ini merupakan
langit-langit dengan asumsi reviewer sempurna.

#heading(numbering: none)[4.3.7 Uji Stres Degradasi DL]

Uji stres menurunkan probabilitas DL pada fraksi frame terpilih (subset
acak bersarang, seed 7) menjadi $0{,}15 p_"DL" + 0{,}85 "uniform"$, dengan
probabilitas XGBoost dipertahankan. Fitur, fusi per frame, dan bobot fuzzy
dihitung ulang dari probabilitas terkorupsi memakai model yang sama.
Macro-F1 dipertahankan pada kisaran 0,9565–0,9575 untuk semua varian pada
semua tingkat korup, dengan jumlah error 15, 16, 16, dan 14 pada korup
0%, 20%, 40%, dan 60%. Stabilitas jumlah error tersebut didukung oleh kinerja
tunggal M1 (XGBoost) yang sudah mencapai Macro-F1 burst 0,9432 (@tab:aggregation),
sehingga pengalihan bobot otomatis ke XGBoost tidak menurunkan akurasi
klasifikasi pada subset uji ini. Sebaliknya, pada kualitas probabilitas, ECE
baseline naik menjadi 0,0835, 0,1548, dan 0,2263 pada korup 20%, 40%, dan 60%,
sedangkan varian TSK berada pada kisaran 0,0251–0,0269, 0,0412–0,0459, dan
0,0577–0,0641. Pada korup 60%, Brier baseline mencapai 0,1149 dan varian TSK
berada sekitar 0,039. Mekanisme gamma menggeser bobot fusi ke XGBoost
ketika margin DL runtuh, dan bobot reliabilitas menjaga kualitas
probabilitas pada kondisi tersebut.

#heading(numbering: none)[4.4 Pembahasan]

Kurasi dan routing membentuk dasar kinerja klasifikasi pada Bagian 4.3.3.
Filter rescue membuang 110 crop satwa dengan confidence deteksi rendah.
Pruning mengurangi 10.622 citra training dari kelas `bear`, `deer`, dan
`no_animals` dengan pemilihan yang menyebar ke beberapa rentang urutan dalam
burst panjang. Routing menentukan apakah model menerima crop atau citra
utuh, dengan satu head dipakai bersama oleh kedua jalur. Recall `wolf` dan
`lynx` pada validation memperlihatkan kemampuan head bersama tersebut pada
kelas dengan citra tanpa box yang sangat sedikit.

Kinerja klasifikasi menunjukkan sensitivitas terhadap pemisahan split.
Recall `bear` pada validation yang memisahkan klaster proksi lokasi jauh
lebih rendah daripada pada test (Bagian 4.3.3), sedangkan Macro-F1 keseluruhan
pada test berada pada kisaran yang lebih sempit antarmodel. Agregasi burst
Stage 3 menaikkan Macro-F1 dari level frame ke level burst dan memberikan
Brier terendah di antara konfigurasi Stage 3. Satu burst ekstrem,
`no_animals_b02324` dengan 522 frame, terprediksi sebagai `badger` pada level
frame oleh ketiga model; tanpa burst ini Macro-F1 frame pooled naik dari
0,8845 menjadi 0,9783, sedangkan Macro-F1 burst bergerak dari 0,9544 menjadi
0,9569. Keputusan per burst dengan demikian jauh lebih stabil terhadap
burst ekstrem daripada metrik per frame.

Pipeline reliabilitas fuzzy menghasilkan skor reliabilitas yang memandu antrean kurator.
Flag menangkap 60% error uji dengan meninjau 4,8% burst, dengan bucket
peninjauan kritis memperkaya error sekitar 21 kali base rate. Dekomposisi
pada Bagian 4.3.5 memisahkan peran fusi gamma dan bobot reliabilitas pada
kalibrasi probabilitas, dan uji stres pada Bagian 4.3.7 memperlihatkan
ketahanan kualitas probabilitas ketika margin DL menurun. Enam error tetap
berada pada status diterima otomatis, termasuk burst ekstrem yang
terprediksi `badger` dengan confidence tinggi. Ablasi pruning dan logit
adjustment berada pada pekerjaan lanjutan (Bagian 6).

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

*Satu seed dan satu split.* Pemodelan Stage 2 memakai satu seed dan satu
split terkunci; tahap agregasi memakai seed tersendiri. Variasi hasil
antar-seed dengan demikian tidak terukur, dan selisih kecil antarvarian
perlu ditafsirkan dengan hati-hati. Perbandingan agregasi dilakukan
berpasangan pada burst dan probabilitas yang sama.

*Seleksi post-hoc pada test.* Varian terpilih reliabilitas dipilih dengan ECE test
sebagai tie-breaker, dan sensitivitas ambang triage dihitung pada skor test.
Pemilihan operasional final untuk varian dan ambang perlu dilakukan pada
validation sebelum penerapan.

*Atribusi kalibrasi.* Baseline reliabilitas memakai fusi berkobot seimbang tanpa
gamma, sedangkan varian fuzzy memakai fusi gamma dan bobot reliabilitas.
Baris dekomposisi fusi gamma tanpa bobot fuzzy pada Bagian 4.3.5 memisahkan
kedua peran tersebut untuk kualitas probabilitas.

*Ukuran bukti uji.* Test memuat 15 error pada pipeline reliabilitas dan 16 error pada
Stage 3. Satu burst error setara sekitar 6,7 poin proporsi error tertangkap,
dan kelas `hare` serta `wolf` masing-masing memiliki 4 burst uji. Perbedaan
kecil antarvarian pada metrik flag bersifat indikatif. Resample per burst
untuk selisih Macro-F1 frame ke burst memberikan interval 95%
$[-0{,}0392, +0{,}1809]$ yang mencakup nol, mencerminkan dominasi satu burst
ekstrem pada variabilitas metrik frame.

*Uji stres level probabilitas.* Uji stres pada Bagian 4.3.7 beroperasi pada
probabilitas model. Efek degradasi piksel nyata seperti blur dan noise
inframerah terhadap ketiga model belum diukur.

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