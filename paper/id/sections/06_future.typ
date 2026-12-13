#heading(numbering: none)[6 Arah Penelitian Selanjutnya]

Ada beberapa pekerjaan lanjutan yang mengikuti batas data dan status eksperimen
saat ini. Pertama, background-aware copy-paste dapat diuji pada Path A dengan
menempelkan crop satwa langka ke latar kosong dari klaster proksi lokasi lain,
seraya menyesuaikan mode warna dan noise. Kedua, skor triage pipeline reliabilitas fuzzy
dapat dipakai untuk menyusun antrean pemeriksaan dan mendukung active
learning. Anotasi baru dari zona prioritas tinggi dapat ditambahkan ke
training dengan tetap memisahkan burst dan klaster proksi lokasi. Ambang
operasi perlu dipilih pada validation, dan degradasi piksel nyata perlu
diuji terpisah dari degradasi level probabilitas pada Bagian 4.3.7. Ablasi
pruning train dan logit adjustment mengikuti pengaturan kuota yang sama
dengan penelitian ini.

Ketiga, proksi lokasi berbasis hash latar perlu dibandingkan dengan metadata
kamera yang sebenarnya untuk mengetahui seberapa baik pemisahan ini mendekati
lokasi fisik. Pengelompokan burst juga perlu diuji dengan timestamp atau metode
berbasis citra yang tidak memakai label kelas, agar bisa digunakan pada citra
baru. Keempat, agregasi saat ini menghasilkan satu label untuk tiap burst.
Jika satu kejadian dapat memuat beberapa satwa, agregasi perlu dikembangkan
pada tingkat deteksi, bukan hanya dengan pooling prediksi burst.
