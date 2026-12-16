#heading(numbering: none)[2 Latar Belakang dan Penelitian Terkait]

#heading(numbering: none)[2.1 Pengenalan Long-Tail pada Citra Kamera Jebak]

PACTraD @pactrad menjadi pembanding terdekat karena penelitian ini memakai
subset Baikal yang sama. Pada protokol PACTraD, DINOv3 dengan mekanisme
attention yang diusulkan mencapai weighted F1 0.964 dan macro F1 0.829.
DINOv3 tanpa attention mencapai weighted F1 0.943. Selisih antara weighted F1
dan macro F1 memperlihatkan bahwa skor keseluruhan dapat menyamarkan kinerja
kelas minoritas. Angka tersebut tidak dapat dibandingkan langsung dengan
penelitian ini karena komposisi data dan protokol split berbeda. PACTraD
menyediakan anotasi klasifikasi, deteksi, dan segmentasi, serta validation yang
memisahkan lokasi kamera.

Cunha et al. @cunha membandingkan strategi long-tail pada empat dataset kamera
jebak. Square-root sampling meningkatkan kinerja kelas minoritas sekitar 15%,
tetapi menurunkan akurasi kelas mayoritas sedikitnya 3%. Metode dua cabang yang
mereka usulkan berupaya mempertahankan peningkatan pada kelas langka sembari
membatasi penurunan pada kelas mayoritas. Temuan ini menjadi alasan untuk
melaporkan kinerja per kelas, bukan hanya skor keseluruhan.

Liu dan Burghardt @liu menguji beragam metode long-tail pada dataset NACTI.
Mereka melaporkan bahwa kelas ekor masih dapat gagal dikenali ketika domain
bergeser tajam. Artinya, penyesuaian loss saja belum menjamin generalisasi.
Dalam penelitian ini, split berbasis grup dan metrik per kelas digunakan untuk
menilai kebocoran data dan kinerja kelas secara terpisah.

#heading(numbering: none)[2.2 Deteksi sebagai Keputusan Routing]

Pada sejumlah alur kamera jebak, detektor digunakan untuk membuat crop satwa
dan menyaring citra tanpa deteksi sebelum klasifikasi @beery. Pada data
penelitian ini, ketersediaan box berbeda tajam antar kelas. Karena itu, citra
tanpa deteksi tidak selalu aman untuk dianggap kosong: aturan tersebut berisiko
lebih sering menghilangkan `hare` dan `badger` daripada kelas yang hampir selalu
memiliki box.

Jika hasil deteksi hanya menentukan jalur input, ambang tetap perlu
memperhitungkan dampaknya pada tiap kelas. False positive dan box yang terlewat
memiliki konsekuensi berbeda untuk `deer` dan `hare`. Citra tanpa box juga
tetap perlu mendapat prediksi kelas. Desain dua jalur pada Bagian 3.2 mengikuti
prinsip ini: detektor menentukan bentuk input, sedangkan citra tanpa deteksi
tetap diteruskan ke model klasifikasi.

#heading(numbering: none)[2.3 Redundansi dan Pruning Berbasis Grup]

Arsip kamera jebak umumnya berisi burst, yaitu rangkaian citra dari satu
kejadian. Sha et al. @sha mengusulkan pruning bertingkat berdasarkan kelas dan
lokasi untuk menjaga keragaman saat mengurangi data. Penelitian ini menerapkan
kuota bertingkat pada burst yang direkonstruksi dari urutan citra. Kuota hanya
dihitung untuk training. Di dalam burst, citra dipilih secara deterministik
berdasarkan confidence dan posisinya dalam urutan.

Prinsip yang sama berlaku untuk pembagian data. Grup, bukan citra tunggal,
menjadi unit split agar citra yang hampir identik tidak tersebar ke training
dan evaluasi. Dalam arsip ini, satu burst `deer` dapat berisi lebih dari
seratus citra, sedangkan satu burst `bear` dapat melebihi seribu. Split yang
mengabaikan batas burst berisiko menempatkan citra serupa pada kedua sisi.
Pruning tanpa kuota kelas juga berisiko menghapus kelas langka atau tidak cukup
mengurangi data dari kelas mayoritas.

#heading(numbering: none)[2.4 Menggabungkan Prediksi dalam Burst]

Satu burst menghasilkan beberapa prediksi untuk satu kejadian. Cara
menggabungkannya menentukan label akhir. Ordered weighted averaging @yager
memperluas mean dengan memberi bobot menurut urutan nilai input. Beberapa
variannya menentukan bobot dari distribusi data. Namun, operator tersebut
tidak membedakan mutu sumber prediksi. Tanpa sinyal kualitas, citra tajam dan
buram diperlakukan sama. Confidence saja juga tidak cukup: prediksi yang salah
pada citra buram dapat memiliki confidence tinggi.

Inferensi fuzzy menyediakan cara memetakan sinyal keyakinan model menjadi
skor reliabilitas melalui aturan yang dapat dibaca. Sistem Takagi–Sugeno
@takagi memetakan input ke himpunan linguistik, lalu menggabungkan keluaran
aturan dengan rata-rata berbobot. Penelitian ini memakai sistem TSK orde
pertama dengan tiga input, yaitu margin probabilitas model deep learning,
margin probabilitas XGBoost, dan keselarasan distribusi keduanya. Konsekuen
linear aturan dilatih dengan ridge regression pada validation. Penggabungan
aturan mengikuti pendekatan ensemble Wang et al. @wang2025, yang memperlakukan
aturan sebagai weak learner pada bagging dan AdaBoost.R2.

Agregasi juga memerlukan probabilitas yang terkalibrasi. Guo et al. @guo
menunjukkan bahwa neural network modern dapat menghasilkan probabilitas yang
terlalu yakin, dan temperature scaling pada validation dapat memperbaikinya.
Penelitian ini menerapkan skalar suhu terpisah untuk kedua backbone deep
learning, masing-masing difit pada validation.

Burst juga dapat diproses sebagai sekuens menggunakan model recurrent atau berbasis attention untuk mempelajari penggabungan citra. 
Namun, panjang burst yang bervariasi dari satu hingga lebih dari seratus citra menuntut strategi pelatihan khusus. Di sisi lain, kebutuhan antrean pemeriksaan pada Bagian 3.5 menghendaki dasar keputusan yang mudah ditinjau, sehingga penelitian ini memilih pooling dengan bobot keandalan eksplisit. Sebagai batasan, rekonstruksi burst dalam penelitian ini turut mensyaratkan kesamaan label kelas. Homogenitas label di dalam tiap grup merupakan konsekuensi aturan tersebut, bukan jaminan bahwa setiap kejadian kamera hanya memuat satu spesies. Oleh karena itu, agregasi pada data ini terbatas pada grup yang dibentuk secara offline dari anotasi.

#heading(numbering: none)[2.5 Kesenjangan Penelitian]

Studi yang dibahas di atas menyoroti kurasi, long-tail, atau agregasi sebagai
masalah yang berbeda. Dalam cakupan pustaka yang ditinjau di sini, belum ada
studi yang menguji kurasi grup, routing untuk citra tanpa box, dan agregasi
burst berbobot keandalan pada arsip yang sama. Di antara studi yang dibahas,
belum tampak perbandingan agregasi dengan pooling terkalibrasi pada split yang
memisahkan burst dan klaster proksi lokasi. Penelitian ini merangkai keputusan
desain tersebut dalam satu alur pengolahan data. Perbandingan berpasangan
antara perataan sederhana dan pembobotan reliabilitas fuzzy pada probabilitas
yang sama mengisi kesenjangan tersebut, termasuk pemisahan peran fusi gamma
berbasis margin dari peran bobot reliabilitas.
