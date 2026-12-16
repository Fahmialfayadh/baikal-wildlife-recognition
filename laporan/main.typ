#import "template.typ": *

#let appendix-body = include "sections/07_appendix.typ"

#show: paper.with(
  title: [
    Agregasi Burst dan Reliabilitas Fuzzy pada Ensemble Dual-Path untuk Pengenalan Satwa Baikal
  ],
  authors: (
    (
      name: "Fahmi Alfayadh, Muhammad Azka Ananta Khairon, Rakha Makarim, Suhail Ainul Rofiq, Sulaiman Faiz Tsaqib",
      marker: "1",
      affiliation: "Rekayasa Kecerdasan Artificial, Institut Teknologi Sepuluh Nopember, Surabaya, Indonesia",
    ),
  ),
  abstract: [
Data kamera jebak pada subset Baikal PACTraD dicirikan oleh rangkaian burst citra, distribusi kelas yang timpang, serta ketersediaan anotasi bounding box yang tidak merata antarspesies. Untuk mencegah kebocoran data sekaligus menangani ketimpangan kelas dan kelengkapan anotasi, alur kurasi subset Baikal PACTraD disusun melalui rekonstruksi burst, pengklasteran proksi lokasi dari latar, pembagian berbasis grup, pruning dengan metode water filling pada data latih, dan routing dua jalur untuk citra tanpa bounding box. Tiga model dilatih pada himpunan terkurasi tersebut: dua model deep learning (ConvNeXt-V2-Tiny, DINOv2-Base) dan XGBoost berbasis embedding beku DINOv2. Tahap agregasi burst merata-ratakan probabilitas terkalibrasi ketiganya dan menaikkan Macro-F1 dari 0,8845 (level frame) menjadi 0,9544 pada data uji (794 burst). Sistem fuzzy TSK dilatih memprediksi bobot reliabilitas tiap frame dari margin dan kesepakatan kedua kelompok model. Bobot ini dipakai dalam penggabungan burst sekaligus menghasilkan skor triage 0–100 per burst. Pada ambang 30 dan 65, flag menandai 38 burst (4,8%) untuk peninjauan kurator dan menangkap 9 dari 15 error uji pada alur reliabilitas (Macro-F1 0,9591), dengan laju error 40,0% pada kategori kritis berbanding 0,8% pada kategori diterima otomatis. Dekomposisi tahap reliabilitas menunjukkan fusi adaptif berbasis margin menurunkan ECE dari 0,0183 menjadi 0,0093, sedangkan penambahan bobot fuzzy menghasilkan ECE 0,0122. Evaluasi dilakukan pada satu partisi uji terkunci dengan jumlah error yang kecil, sehingga daya generalisasi dan kekuatan statistik perbandingan klasifikasi terbatas pada konfigurasi tersebut.
  ],
  keywords: (
    "kamera jebak",
    "pengenalan satwa liar",
    "klasifikasi dua jalur",
    "agregasi burst",
    "agregasi fuzzy",
  ),
  appendix-body: appendix-body,
)

#include "sections/01_intro.typ"
#include "sections/02_related.typ"
#include "sections/03_method.typ"
#include "sections/04_experiments.typ"
#include "sections/05_conclusion.typ"
#include "sections/06_future.typ"

#heading(numbering: none)[Pernyataan]

*Ketersediaan data.* Citra dan anotasi PACTraD tersedia untuk umum di Zenodo
(record 20475463). Data yang masuk ke manifest penelitian ini dibatasi melalui
kurasi yang dijelaskan pada Bagian 4.1.

*Ketersediaan kode.* Kode Stage 0 sampai Stage 3 dan pipeline reliabilitas fuzzy tersedia di
repositori proyek, bersama skrip untuk memeriksa split dan pruning. Artefak
pemodelan Stage 2 berupa metrik dan matriks konfusi tersimpan pada
`artifact/stage2/`.

*Status eksperimen.* Seluruh tahap selesai dijalankan. Angka pada naskah
merujuk pada artefak hasil Stage 2, Stage 3, dan pipeline reliabilitas yang tersimpan di
repositori proyek.

*Konflik kepentingan.* Para penulis menyatakan tidak memiliki konflik
kepentingan.

#bibliography("refs.bib", style: "ieee", title: [Daftar Pustaka])
