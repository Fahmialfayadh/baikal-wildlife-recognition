#import "../template.typ": t3

#heading(numbering: none)[Lampiran A: Basis Aturan Fuzzy]

Rule base ini merupakan kombinasi lengkap dari dua input kontinu dengan tiga
himpunan linguistik dan satu kategori kelangkaan dengan tiga tingkat. Partisi
dan fungsi keanggotaan trapesium yang digunakan dijelaskan pada Bagian 3.5.
Input $u_1$ dan $u_2$ berada pada skala $[0, 1]$ dan $[0, 100]$, sedangkan
$u_3$ bersifat kategorikal. Aturan $r$ ditulis sebagai berikut:

$ "IF " u_1 " is " A_i " AND " u_2 " is " B_j " AND " u_3 " is " C_k " THEN " z_r = c_(i j k), thin omega_r = omega_(i j) $

Konsekuen aturan dihitung menggunakan:

$ c_(i j k) = "clip"(15 + 32(2-i) + 12(2-j) + 14k, 10, 95), quad omega_(i j) = 0.04 + 0.30i + 0.18j $

Indeks $i, j, k in {0, 1, 2}$ menunjukkan himpunan dari tingkat terendah
hingga tertinggi. Koefisiennya mengatur kontribusi setiap faktor: ketidakpastian
model menyumbang 32 poin pada skor triage, kelangkaan 14 poin, dan kualitas
visual 12 poin. Dengan demikian, prediksi dengan confidence tinggi tetapi
meragukan tetap dapat masuk antrean pemeriksaan sebelum citra yang kurang jelas
namun prediksinya lebih masuk akal. Indeks $k$ tidak digunakan untuk menghitung
bobot citra, sesuai pemisahan fungsi pada Bagian 3.5.

@tab:rules memuat 27 aturan baseline yang dihasilkan dari koefisien tersebut.
Optimasi koefisien pada validation belum dilakukan. Jika kelak dilakukan,
nilai konsekuen pada tabel juga perlu diperbarui.

#counter(figure.where(kind: table)).update(0)

#figure(
  align(center, t3(
    ([ID], [$u_1$], [$u_2$], [$u_3$], [$z_r$], [Zona], [$omega_r$]),
    (
      ([R01], [rendah], [buruk], [umum], [95], [prioritas tinggi], [0.04]),
      ([R02], [rendah], [buruk], [menengah], [95], [prioritas tinggi], [0.04]),
      ([R03], [rendah], [buruk], [langka], [95], [prioritas tinggi], [0.04]),
      ([R04], [rendah], [cukup], [umum], [91], [prioritas tinggi], [0.22]),
      ([R05], [rendah], [cukup], [menengah], [95], [prioritas tinggi], [0.22]),
      ([R06], [rendah], [cukup], [langka], [95], [prioritas tinggi], [0.22]),
      ([R07], [rendah], [baik], [umum], [79], [prioritas tinggi], [0.40]),
      ([R08], [rendah], [baik], [menengah], [93], [prioritas tinggi], [0.40]),
      ([R09], [rendah], [baik], [langka], [95], [prioritas tinggi], [0.40]),
      ([R10], [sedang], [buruk], [umum], [71], [prioritas tinggi], [0.34]),
      ([R11], [sedang], [buruk], [menengah], [85], [prioritas tinggi], [0.34]),
      ([R12], [sedang], [buruk], [langka], [95], [prioritas tinggi], [0.34]),
      ([R13], [sedang], [cukup], [umum], [59], [normal], [0.52]),
      ([R14], [sedang], [cukup], [menengah], [73], [prioritas tinggi], [0.52]),
      ([R15], [sedang], [cukup], [langka], [87], [prioritas tinggi], [0.52]),
      ([R16], [sedang], [baik], [umum], [47], [normal], [0.70]),
      ([R17], [sedang], [baik], [menengah], [61], [normal], [0.70]),
      ([R18], [sedang], [baik], [langka], [75], [prioritas tinggi], [0.70]),
      ([R19], [tinggi], [buruk], [umum], [39], [normal], [0.64]),
      ([R20], [tinggi], [buruk], [menengah], [53], [normal], [0.64]),
      ([R21], [tinggi], [buruk], [langka], [67], [normal], [0.64]),
      ([R22], [tinggi], [cukup], [umum], [27], [terima otomatis], [0.82]),
      ([R23], [tinggi], [cukup], [menengah], [41], [normal], [0.82]),
      ([R24], [tinggi], [cukup], [langka], [55], [normal], [0.82]),
      ([R25], [tinggi], [baik], [umum], [15], [terima otomatis], [1.00]),
      ([R26], [tinggi], [baik], [menengah], [29], [terima otomatis], [1.00]),
      ([R27], [tinggi], [baik], [langka], [43], [normal], [1.00]),
    ),
    align: (center, center, center, center, center, center, center),
    size: 9pt,
    inset-y: 2.2pt,
    widths: (1.2cm, 3.0cm, 3.0cm, 3.0cm, 1.2cm, 3.0cm, 1.4cm),
  )),
  numbering: n => "A" + str(n),
  caption: [
    Rule base Sugeno orde-nol. Zona triage: terima otomatis ($z_r <= 35$),
    pemeriksaan biasa ($35 < z_r <= 70$), dan pemeriksaan prioritas tinggi ($z_r > 70$).
  ],
  supplement: [Tabel],
) <tab:rules>
