#heading(numbering: none)[1 Pendahuluan]

Kamera jebak dapat menghasilkan ratusan ribu citra dalam satu musim
pemantauan. Meninjau dan menganotasi gambar semuanya satu per satu membutuhkan waktu
yang tidak sedikit bagi tim peneliti. PACTraD @pactrad menyediakan
benchmark untuk klasifikasi, deteksi, dan segmentasi satwa di kawasan
konservasi. Penelitian ini memakai subset Baikal, yang memuat 116,973 citra
beranotasi dalam delapan kelas: tujuh mamalia (`wolf`, `lynx`, `badger`,
`hare`, `boar`, `bear`, `deer`) dan satu kelas latar belakang (`no_animals`).

Tugas klasifikasinya tampak sederhana: menentukan kelas untuk setiap citra.
Namun, beberapa kondisi data memengaruhi cara citra perlu disiapkan dan cara
kinerja model sebaiknya diukur.

*(P-i) ID kamera dan waktu pengambilan tidak tersedia.* Berkas anotasi hanya
memuat enam kolom (`image_name`, `object_detection_confidence`, `class`,
`height`, `width`, `xyxy`), tanpa ID kamera atau timestamp. Urutan citra untuk
analisis mengikuti baris dalam `dataset.json` dan bukan urutan waktu yang
terverifikasi. Dalam urutan tersebut, 99.87% pasangan citra yang bersebelahan
memiliki resolusi sama. Pada pasangan yang sama-sama memiliki box, rata-rata
intersection-over-union (IoU) antar-bounding box adalah 0.9363. Pola ini
menjadi petunjuk untuk membentuk kandidat burst, tetapi tidak memastikan bahwa
citra berdekatan berasal dari kejadian yang sama. Split acak tetap berisiko
menempatkan citra serupa pada training dan evaluasi. Latar citra juga dapat
digunakan untuk membentuk klaster proksi lokasi saat menyusun validation.

*(P-ii) Bounding box tidak tersedia merata di semua kelas.* Pada anotasi awal,
92.7% citra `hare` dan 49.7% citra `badger` tidak memiliki bounding box.
Sebaliknya, box tersedia pada hampir semua citra `deer`, `boar`, dan `bear`.
Jika model klasifikasi hanya menerima crop yang lolos deteksi, contoh `hare`
dan `badger` akan lebih sering terlewat. Karena itu, status deteksi sebaiknya
menentukan jalur input, bukan menentukan apakah citra perlu diklasifikasikan.

*(P-iii) Data berulang dan distribusi kelas timpang.* Kelas `deer` mencakup
73.1% anotasi awal dan rata-rata satu burst berisi 42.9 citra. Pada
`bear`, rata-ratanya 93.2 citra per burst. Jumlah anotasi pada kelas terbanyak
413.2 kali jumlah pada kelas tersedikit. Jadi, jumlah citra mentah tidak sebanding
dengan jumlah kejadian: sebagian kelas memiliki burst yang jauh lebih panjang
daripada kelas lain.

*(P-iv) Tingkat keyakinan prediksi dalam satu burst berbeda-beda.* Citra dari
kejadian yang sama dapat memiliki ketajaman, noise inframerah, oklusi, dan
exposure yang berbeda. Keyakinan model dan kesepakatan antarvarian cenderung
ikut berbeda pada citra yang sama. Penggabungan prediksi memerlukan bobot
yang mewakili perbedaan tingkat keyakinan tersebut.

Kondisi tersebut saling terkait. Pada sejumlah alur kamera jebak, detektor
digunakan lebih dulu untuk mengambil crop satwa dan menyaring citra tanpa
deteksi sebagai citra kosong @beery. Jika diterapkan begitu saja pada subset
ini, cara tersebut akan lebih sering menyingkirkan `hare` dan `badger`, yang
sering tidak memiliki box. Split acak juga berisiko menghasilkan skor terlalu
optimistis karena citra dari burst yang sama dapat tersebar di training dan
evaluasi. Saat prediksi dalam satu burst digabungkan, citra yang mutunya rendah
tetap bisa terlalu berpengaruh jika model memberinya confidence tinggi.

Penelitian ini menyusun alur kurasi dan routing data, lalu merancang protokol
klasifikasi serta agregasi prediksi pada tingkat burst. Empat keputusan
utamanya adalah:

- C1 — *Kurasi data tanpa kebocoran burst.* Burst direkonstruksi dari urutan
  citra dan klaster proksi lokasi dari latar. Grup utuh dialokasikan ke split
  sebelum pruning. Pada manifest akhir, tidak ada burst yang melintasi split.
  Klaster proksi lokasi juga tidak tumpang tindih antara training dan
  validation.
- C2 — *Routing untuk citra tanpa box.* Citra tanpa box masuk jalur rescue,
  bukan langsung diberi label latar. Perbandingan ambang pada sampel berstrata
  menetapkan nilai bersama 0.15. Filter confidence untuk crop satwa hasil
  rescue hanya diterapkan pada training.
- C3 — *Pruning untuk mengurangi redundansi.* Water filling membagi kuota
  bertahap ke kelas dan burst. Lima kelas dengan data paling sedikit
  dipertahankan utuh. Validation dan test tidak dipangkas.
- C4 — *Agregasi burst dan skor reliabilitas.* Stage 3 merata-ratakan
  probabilitas terkalibrasi dari tiga model dalam satu burst. Pipeline reliabilitas fuzzy
  melatih sistem fuzzy TSK yang memprediksi tingkat reliabilitas setiap frame
  dari margin kedua keluarga model dan kesepakatan di antara keduanya. Bobot
  reliabilitas dipakai dalam penggabungan burst dan menghasilkan skor triage
  sebagai dasar flag pemeriksaan kurator.

Keputusan C1–C4 diterapkan pada data dan dievaluasi pada split yang sama.
Audit kurasi mencakup kebocoran burst, overlap klaster proksi lokasi,
distribusi kelas, dan cakupan split. Hasil klasifikasi Stage 3 dan hasil
reliabilitas fuzzy dilaporkan pada Bagian 4.3: agregasi burst menghasilkan
Macro-F1 0,9544 pada test, sedangkan flag reliabilitas menangkap 9 dari 15
error uji dengan beban peninjauan kurator 4,8%.

Bagian 2 membahas penelitian terkait. Bagian 3 menjelaskan kurasi, routing,
dan protokol model. Bagian 4 melaporkan audit data serta status eksperimen.
Bagian 5 merangkum temuan yang sudah tersedia dan batas klaim penelitian ini.
