#import "../template.typ": t3

#heading(numbering: none)[Lampiran A: Aturan Terpilih TSK + AdaBoost.R2]

Basis aturan memuat 27 kombinasi penuh dari tiga tingkat linguistik pada
setiap input ($x_1$: margin DL, $x_2$: margin XGBoost, $x_3$: similaritas
kosinus). Fungsi keanggotaan Gaussian memakai pusat 0,15/0,50/0,85 (rendah,
sedang, tinggi) dan simpangan baku 0,20 untuk ketiga fitur pada ruang
terskala $[0, 1]$. Skala fitur difit hanya pada validation dengan rentang:
$x_1$ [0,0014; 0,9970], $x_2$ [0,0001; 0,9998], dan $x_3$ [0,0211; 1,0000].

Agregasi aturan AdaBoost.R2 memilih 18 dari 27 aturan. Inferensi memakai
rata-rata terbobot atas aturan terpilih,

$ hat(w)(x) = frac(sum_t alpha_t bar(f)_(r_t)(x) y_(r_t)(x), sum_t alpha_t bar(f)_(r_t)(x)) $

dengan $bar(f)_r$ firing strength ternormalisasi atas 27 aturan, $y_r(x)$
konsekuen linear aturan $r$, dan $alpha_t$ voting strength. Keluaran
dipangkas ke $[0, 1]$. @tab:rules memuat aturan terpilih terurut menurun
berdasarkan voting strength. Penomoran aturan mengikuti grid basis penuh
0–26 pada implementasi. Sembilan aturan yang terbuang adalah R0
(rendah/rendah/rendah), R1 (rendah/rendah/sedang), R3 (rendah/sedang/rendah),
R12 (sedang/sedang/rendah), R13 (sedang/sedang/sedang), R18
(tinggi/rendah/rendah), R19 (tinggi/rendah/sedang), R20
(tinggi/rendah/tinggi), dan R23 (tinggi/sedang/tinggi), dengan urutan tingkat
$x_1$/$x_2$/$x_3$.

#counter(figure.where(kind: table)).update(0)

#figure(
  align(center, t3(
    ([Rank], [Aturan], [$x_1$ / $x_2$ / $x_3$], [Konsekuen $w_r$], [$alpha$], [Galat]),
    (
      ([1], [R24], [tinggi/tinggi/rendah], [$-0{,}3686 + 0{,}3395x_1 + 0{,}4844x_2 + 0{,}6712x_3$], [2,9824], [0,0482]),
      ([2], [R26], [tinggi/tinggi/tinggi], [$0{,}3267 + 0{,}3975x_1 + 0{,}0053x_2 + 0{,}1924x_3$], [2,0180], [0,1173]),
      ([3], [R8], [rendah/tinggi/tinggi], [$-1{,}1787 - 0{,}2044x_1 + 2{,}8296x_2 - 0{,}7624x_3$], [1,1785], [0,2353]),
      ([4], [R17], [sedang/tinggi/tinggi], [$0{,}5588 + 0{,}3110x_1 + 0{,}6858x_2 - 0{,}5346x_3$], [1,0536], [0,2585]),
      ([5], [R4], [rendah/sedang/sedang], [$0{,}2310 + 0{,}8512x_1 + 0{,}0525x_2 - 0{,}3927x_3$], [0,8712], [0,2950]),
      ([6], [R6], [rendah/tinggi/rendah], [$0{,}0530 - 0{,}2504x_1 + 0{,}1735x_2 - 0{,}8070x_3$], [0,8387], [0,3018]),
      ([7], [R16], [sedang/tinggi/sedang], [$0{,}1802 - 0{,}0772x_1 + 0{,}2525x_2 - 0{,}6858x_3$], [0,6679], [0,3390]),
      ([8], [R9], [sedang/rendah/rendah], [$-0{,}5270 + 0{,}0792x_1 + 1{,}1319x_2 - 0{,}1059x_3$], [0,6635], [0,3400]),
      ([9], [R25], [tinggi/tinggi/sedang], [$0{,}8136 + 0{,}9537x_1 + 0{,}6644x_2 + 0{,}2478x_3$], [0,5043], [0,3765]),
      ([10], [R7], [rendah/tinggi/sedang], [$-0{,}6976 - 0{,}2366x_1 + 0{,}8474x_2 - 0{,}3101x_3$], [0,4424], [0,3912]),
      ([11], [R15], [sedang/tinggi/rendah], [$0{,}2556 - 0{,}7670x_1 + 0{,}2205x_2 - 0{,}7617x_3$], [0,4404], [0,3916]),
      ([12], [R5], [rendah/sedang/tinggi], [$0{,}6805 + 0{,}3475x_1 + 0{,}2181x_2 - 0{,}5363x_3$], [0,3965], [0,4021]),
      ([13], [R22], [tinggi/sedang/sedang], [$0{,}2164 + 0{,}5418x_1 + 0{,}1232x_2 + 0{,}5817x_3$], [0,2461], [0,4388]),
      ([14], [R11], [sedang/rendah/tinggi], [$-0{,}4194 - 0{,}5306x_1 - 1{,}5087x_2 + 1{,}4422x_3$], [0,2303], [0,4427]),
      ([15], [R2], [rendah/rendah/tinggi], [$0{,}6680 + 0{,}1230x_1 - 0{,}3227x_2 - 0{,}7436x_3$], [0,0485], [0,4879]),
      ([16], [R14], [sedang/sedang/tinggi], [$0{,}2710 + 1{,}0247x_1 + 0{,}9686x_2 - 0{,}3320x_3$], [0,0386], [0,4903]),
      ([17], [R21], [tinggi/sedang/rendah], [$0{,}0064 - 0{,}3377x_1 + 0{,}4453x_2 - 1{,}0492x_3$], [0,0326], [0,4918]),
      ([18], [R10], [sedang/rendah/sedang], [$0{,}7298 + 0{,}5919x_1 - 0{,}1379x_2 - 0{,}8521x_3$], [0,0021], [0,4995]),
    ),
    align: (center, center, left, left, right, right),
    size: 8pt,
    inset-y: 2.2pt,
    widths: (1.1cm, 1.4cm, 3.6cm, 6.8cm, 1.6cm, 1.6cm),
  )),
  numbering: n => "A" + str(n),
  caption: [
    18 aturan terpilih TSK + AdaBoost.R2 terurut berdasarkan voting strength
    $alpha = ln(1 / beta)$. Kolom galat memuat galat terbobot aturan pada
    validation saat pemilihan.
  ],
  supplement: [Tabel],
) <tab:rules>
