#heading(numbering: none)[5 Kesimpulan]

Penelitian ini menyusun kurasi dan routing untuk subset Baikal dari PACTraD.
Anotasi tidak menyediakan ID kamera, ketersediaan bounding box berbeda antar
kelas, dan panjang burst sangat bervariasi. Manifest akhir bebas dari burst
yang melintasi split dan dari overlap klaster proksi lokasi antara training
dan validation. Hasil ini menunjukkan pemisahan pada tingkat grup dan proksi
latar, bukan pemisahan kamera yang terverifikasi.

Pada snapshot hybrid Stage 1 sebelum pemulihan lanjutan (110,305 citra),
cakupan Path A
`wolf` meningkat dari 93.2% menjadi 99.0% dan `badger` dari 59.6% menjadi
63.5%. Snapshot ini berbeda dari populasi 35,923 citra pada manifest akhir.
Pada data training, filter rescue mengeluarkan 110 crop satwa dengan confidence
deteksi rendah. Pruning berbasis water filling kemudian mengurangi data dari 26,555
menjadi 15,933 citra. Lima kelas dengan jumlah data terkecil tetap utuh, dan
rasio jumlah citra antara kelas terbesar dan terkecil turun dari 79.6:1 setelah filter rescue
menjadi 30.5:1 setelah pruning. Rasio 413.2:1 pada anotasi mentah merujuk pada
populasi yang berbeda.

Kinerja klasifikasi frame-level mencapai Macro-F1 validation tertinggi pada
M2b (0,9494), dengan kesulitan terbesar pada `bear` di split yang memisahkan
klaster proksi lokasi. Stage 3 merata-ratakan probabilitas terkalibrasi
ketiga model dalam satu burst dan mencapai Macro-F1 0,9544 pada test.
Pipeline reliabilitas fuzzy menghasilkan skor reliabilitas fuzzy untuk setiap frame; skor
tersebut dipakai sebagai bobot penggabungan burst dan sebagai dasar flag
triage. Pada ambang 30/65, flag meninjau 38 dari 794 burst (4,8%) dan
menangkap 9 dari 15 error uji, dengan bucket peninjauan kritis berisi
10 burst dan error rate 40,0%. Dekomposisi menunjukkan fusi gamma berbasis
margin menyumbang penurunan ECE terbesar pada pipeline hilir reliabilitas, sedangkan
bobot fuzzy mencapai Brier terendah dan menyediakan skor reliabilitas untuk
flag. Kesimpulan agregasi berlaku pada satu split terkunci dengan 15–16
error uji dan dukungan 4 burst untuk `hare` dan `wolf`, dengan pemilihan
varian dan ambang sebagai analisis post-hoc pada test.
