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

Agregasi Sugeno yang dirancang memisahkan bobot prediksi dari prioritas
pemeriksaan. Kelangkaan spesies hanya digunakan untuk menaikkan prioritas
pemeriksaan, sedangkan bobot agregasi memakai confidence dan mutu visual.
Namun, rumus skor mutu visual belum ditetapkan. Stage 2 masih dikerjakan dan
hasil model belum tersedia untuk dilaporkan, sedangkan Stage 3 belum dimulai.
Karena itu, belum ada bukti tentang kinerja klasifikasi maupun manfaat
agregasi untuk prediksi burst. Klaim kinerja klasifikasi memerlukan hasil
training dan evaluasi P3. Klaim tentang agregasi memerlukan definisi lengkap
untuk $u_2$ dan evaluasi P4.
