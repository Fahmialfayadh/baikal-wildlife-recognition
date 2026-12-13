#import "template.typ": *

#let appendix-body = include "sections/07_appendix.typ"

#show: paper.with(
  title: [
    Klasifikasi Satwa Liar pada Data Kamera Jebak Berdistribusi Long-Tail:
    Kurasi Burst, Routing Dua Jalur, dan Rancangan Agregasi Berbasis Keandalan
  ],
  authors: (
    (
      name: "Nama Penulis",
      marker: "1",
      affiliation: "Departemen, Universitas, Kota, Negara",
    ),
  ),
  // Abstrak sengaja dibiarkan kosong sampai hasil pemodelan tersedia.
  abstract: text(fill: luma(150))[—],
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

*Ketersediaan kode.* Kode Stage 0, Stage 1, dan preprocessing tersedia di
repositori proyek, bersama skrip untuk memeriksa split dan pruning. Materialisasi
*Status eksperimen.* Stage 2 sedang dikerjakan dan hasilnya belum tersedia
untuk dilaporkan. Stage 3, termasuk kalibrasi dan agregasi, belum dimulai.

*Konflik kepentingan.* Para penulis menyatakan tidak memiliki konflik
kepentingan.

#bibliography("refs.bib", style: "ieee", title: [Daftar Pustaka])
