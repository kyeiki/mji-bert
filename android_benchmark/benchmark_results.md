# Hasil Benchmark On-Device — Run 3 Nov 2026 (dipakai di naskah terkirim)

> **Naskah revisi memakai run ulang dengan model v2 (13 Des 2026) di bagian bawah berkas ini.**

Emulator: AVD `Medium_Phone_API_37.0` (x86_64, Android 17), headless, `-no-snapshot`,
profil dibatasi via flag emulator. Protokol: warmup 10× + 100 iterasi (seq 128, batch 1);
setiap profil dijalankan dua kali — **run hangat (kedua) yang dilaporkan**. Aplikasi:
`IndoBERTBenchmark` (ONNX Runtime 1.17.0), hasil via logcat `MJI_BENCH` + `results.txt`.

## Low-End (2 core / 2 GB RAM)
| Model | Size (MB) | Load (ms) | Latency mean (ms) | Latency median (ms) | PSS (MB) |
|---|---|---|---|---|---|
| student6_fp32.onnx | 327.8 | 2052 | 171.0 | **170.0** | 560.7 |
| student6_int8.onnx | 82.4 | 652 | 93.7 | **93.0** | 189.0 |
| student_lite_int8.onnx | 40.6 | 950 | 330.0 | **327.0** | 425.5 |

## Mid-Range (4 core / 4 GB RAM)
| Model | Size (MB) | Load (ms) | Latency mean (ms) | Latency median (ms) | PSS (MB) |
|---|---|---|---|---|---|
| student6_fp32.onnx | 327.8 | 2230 | 100.3 | **100.0** | 558.3 |
| student6_int8.onnx | 82.4 | 509 | 53.4 | **53.0** | 190.4 |
| student_lite_int8.onnx | 40.6 | 859 | 192.1 | **191.0** | 427.4 |

## Catatan analisis
- INT8 6-layer: 1,8–1,9× lebih cepat dari FP32 pada kedua profil; RAM puncak (PSS)
  189–190 MB vs 558–561 MB (3× lebih hemat) → muat nyaman di perangkat 2 GB.
- Student LITE paling lambat meski file terkecil: ALBERT mengeksekusi 12 layer
  penuh (parameter sharing menghemat memori, bukan komputasi) → temuan penting utk
  diskusi naskah (ukuran ≠ kecepatan).
- Variabilitas antar-run pada host: run dingin fp32 Mid-Range sempat 202 ms →
  protokol run-hangat dipakai utk kedua profil demi konsistensi.

---

# Run ulang dengan model protokol v2 (13 Des 2026) — dipakai di naskah revisi

Angka 3 Nov di atas **tidak dipakai lagi**: INT8 ultra-light saat itu hanya terkuantisasi sebagian
(40,6 MB), dan label "2 GB" pada profil low-end keliru (lihat *Koreksi* di bawah).

- **Model:** enam file ONNX dari `revision_v2/export/` (seed 42, protokol v2) — teacher, student
  6-layer, student ultra-light; masing-masing FP32 dan INT8 (kuantisasi penuh).
- **Emulator:** sama seperti 3 Nov (AVD `Medium_Phone_API_37.0`, emulator 37.2.13, image API 37
  Play Store x86_64, Android 17; host AMD Ryzen 7 5800H, 16 thread), headless, `-no-snapshot`.
- **Protokol:** tiap profil dijalankan beberapa kali terpisah (force-stop → buka; jeda ≥ 60 detik),
  tiap run 10 warm-up + 100 iterasi (seq 128, batch 1). Yang dilaporkan: **median antar-run dari
  median latensi tiap run**, beserta rentang median tiap run.
- **Pemilihan run:** latensi emulator bergantung pada beban host. Run 1–3 profil 2 core berjalan
  saat host dipakai berat (beban CPU host ±70%; seluruh run 2× lebih lambat, 240–251 detik) dan
  **tidak dipakai**. Yang dilaporkan adalah run dengan host tenang. Semua berkas mentah tetap
  disimpan di `results_v2/`; ringkasan dibuat dengan `parse_results.py`. Pada Aquos R3 tabel memakai
  run 8–12 (jeda pendinginan ≥ 5 menit); seri run beruntun 1–5 dan run 7 disimpan sebagai bukti perilaku
  beban beruntun. Pada POCO F6 tabel memakai run 2–6 seri beban berkelanjutan `pocof6s` (run 1 = pemanasan);
  seri mulai dingin `pocof6` dan seri jeda 5 detik `pocof6s5` disimpan sebagai bukti tambahan. Pengukuran
  yang terganggu (lima baris teacher di Aquos R3, run 6 Aquos R3, dan run emulator saat host sibuk)
  ditandai di `results_v2/exclusions.csv`.

## Profil 2 core (RAM efektif 4 GB) — run 4–8
| Model | Size (MB) | Load median (ms) | Latency mean (ms) | Latency median (ms) | Rentang median run (ms) | PSS (MB) |
|---|---|---|---|---|---|---|
| student6_fp32.onnx | 327.8 | 1926 | 135 | **133** | 125–170 | 562.7 |
| student6_int8.onnx | 82.4 | 521 | 72 | **71** | 66–100 | 193.8 |
| student_lite_fp32.onnx | 47.1 | 759 | 257 | **257** | 245–312 | 455.8 |
| student_lite_int8.onnx | 12.4 | 419 | 139 | **136** | 131–193 | 174.3 |
| teacher_fp32.onnx | 498.1 | 2235 | 272 | **257** | 248–275 | 905.4 |
| teacher_int8.onnx | 125.3 | 838 | 144 | **143** | 134–149 | 283.9 |

Beban CPU host rata-rata selama run 4–8: 14–19%.

## Profil 4 core / 4 GB — run 1–5
| Model | Size (MB) | Load median (ms) | Latency mean (ms) | Latency median (ms) | Rentang median run (ms) | PSS (MB) |
|---|---|---|---|---|---|---|
| student6_fp32.onnx | 327.8 | 1441 | 75 | **74** | 74–76 | 560.4 |
| student6_int8.onnx | 82.4 | 376 | 38 | **38** | 37–39 | 193.2 |
| student_lite_fp32.onnx | 47.1 | 622 | 149 | **148** | 146–157 | 457.9 |
| student_lite_int8.onnx | 12.4 | 412 | 76 | **75** | 74–75 | 173.8 |
| teacher_fp32.onnx | 498.1 | 1638 | 149 | **148** | 147–150 | 904.8 |
| teacher_int8.onnx | 125.3 | 692 | 76 | **75** | 74–77 | 285.8 |

Beban CPU host rata-rata selama run 1–5: 12% (maksimum 35%). RAM 4 GB di sini memang diminta
(`-memory 4096`); log emulator tidak memuat kenaikan RAM.

## Sharp Aquos R3 (HP fisik) — run 8–12 dengan jeda pendinginan, 13 Des 2026

Sharp Aquos R3 (SHV44): Snapdragon 855 (4× Cortex-A55 1,79 GHz, 3× Cortex-A76 2,42 GHz, 1× Cortex-A76
2,84 GHz), RAM 5,6 GB, Android 11, arm64-v8a, ONNX Runtime 1.17.0. Kondisi: layar menyala dan aplikasi
di latar depan, mengisi daya lewat USB (baterai 65%), mode pesawat mati, hemat daya mati. Antar run
ada jeda ≥ 5 menit, dan run baru dimulai setelah batas frekuensi CPU kembali ke maksimum perangkat
keras. Rincian perangkat di `results_v2/device_info_aquosr3.txt`, sensor selama sesi di
`results_v2/aquosr3_cooled_sensors.txt`.

| Model | Size (MB) | Load median (ms) | Latency mean (ms) | Latency median (ms) | Rentang median run (ms) | PSS (MB) |
|---|---|---|---|---|---|---|
| student6_fp32.onnx | 327.8 | 761 | 126 | **126** | 124–127 | 555.5 |
| student6_int8.onnx | 82.4 | 385 | 48 | **48** | 47–49 | 187.2 |
| student_lite_fp32.onnx | 47.1 | 652 | 274 | **273** | 267–274 | 435.2 |
| student_lite_int8.onnx | 12.4 | 578 | 99 | **98** | 98–100 | 164.0 |
| teacher_fp32.onnx | 498.1 | 1273 | 282 | **281** | 275–283 | 909.1 |
| teacher_int8.onnx | 125.3 | 770 | 102 | **102** | 101–103 | 278.3 |

Lima run (8–12), semuanya dipakai. Median tiap model hanya bergeser 2,0–4,2% antar run. Batas frekuensi
CPU tercatat di maksimum perangkat keras pada 146 dari 148 sampel selama sesi (dua sampel di awal
run 10 memperlihatkan penurunan sesaat pada satu cluster, tanpa efek yang terlihat pada hasilnya).
Selama run, zona termal core besar mencapai 81 °C dan baterai 32–36 °C.

**Mitigasi termal pada seri run beruntun (run 1–5, jeda 60 detik).** Pada seri pertama tanpa
pendinginan, teacher melambat hampir 2× di belakang: median teacher FP32 286, 290, 293, lalu
**528, 549** ms; teacher INT8 101, 105, lalu **185, 198, 210** ms. Empat model lain hanya bergeser
2–5%. Sesaat setelah run 5, batas frekuensi CPU tercatat diturunkan (cpu7 2,02 GHz dari 2,84 GHz;
cpu4–6 1,80 dari 2,42 GHz; cpu0–3 1,48 dari 1,79 GHz; baterai 38,7 °C), lalu kembali normal dua
menit kemudian. Run 7 setelah ±9 menit pendinginan memberi nilai cepat kembali (teacher FP32 288 ms,
INT8 103 ms) dengan batas frekuensi tetap di maksimum, aplikasi di cpuset `top-app`, dan empat thread
penuh di empat core besar (`results_v2/aquosr3_run7_sensors.txt`). Jadi kelambatan teacher di run 3–5
adalah efek panas yang menumpuk dari run beruntun, bukan sifat modelnya. Karena itu seri itu tidak
dipakai untuk tabel di atas; run 1–5 dan 7 tetap disimpan sebagai bukti perilaku beban beruntun, dan
lima baris yang terganggu ditandai di `results_v2/exclusions.csv`.

**Run 6 tidak sah.** Layar sudah mati setelah run 5, dan saat dibangunkan kunci layar dengan
screensaver tetap tampil di atas aplikasi. Aplikasi berjalan di latar belakang dan semua model
melambat seragam 3,3–3,9× (mis. student6 FP32 500 ms). Run ini tidak dipakai sama sekali.

**PSS diperiksa dengan model dijalankan sendirian** (`results_v2/aquos_r3_solo/`, 12:28–12:36): PSS sendirian
student 6-layer FP32 555,6 MB dan INT8 183,2; ultra-light FP32 434,1 dan INT8 160,6; teacher FP32 891,6 dan
INT8 268,7. Itu 0–18 MB (0–4%) di bawah PSS run berurutan pada tabel di atas, jadi di HP ini sisa memori model
sebelumnya kecil dan tabel tetap memakai PSS dari run 8–12. Pemeriksaan ini dilakukan karena di POCO F6
selisihnya besar (lihat bagian POCO F6).

## POCO F6 (HP fisik) — beban berkelanjutan, 13 Des 2026

Xiaomi POCO F6 (24069PC21G): Snapdragon 8s Gen 3 (SM8635: 1× Cortex-X4, 4× Cortex-A720, 3× Cortex-A520),
RAM 11,5 GB, Android 16, arm64-v8a, ONNX Runtime 1.17.0. Kondisi: layar menyala dan aplikasi di latar depan,
mengisi daya lewat USB (baterai 85–86%), mode pesawat aktif, hemat daya mati. Rincian perangkat dan semua seri
di `results_v2/device_info_pocof6.txt`.

Protokolnya berbeda dari Aquos R3 karena mitigasi termal HP ini bekerja dalam hitungan detik. Begitu beban
mulai, batas frekuensi CPU diturunkan bertahap (core A720 2,57 → 2,19 → 2,07 → 1,92 GHz; core X4 2,67 → 2,30 →
2,15 GHz) dan dengan beban terus-menerus mencapai 1,59 dan 1,46 GHz; batas baru kembali semula 2–5 menit
setelah beban berhenti. Protokol "mulai dingin dengan jeda ≥ 5 menit" karena itu memberi median yang tidak
stabil untuk model INT8 yang jendela ukurnya pendek (lihat seri mulai dingin di bawah). Tabel memakai **seri
beban berkelanjutan**: 6 run beruntun dengan jeda 30 detik, run pertama sebagai pemanasan, yang dilaporkan
run 2–6. Pada run 2–6 lima model terakhir diukur di batas 1,59 / 1,46 GHz (suhu baterai 39,7–41,8 °C).
Student 6-layer FP32, model pertama, terukur ±20 detik setelah run sebelumnya berakhir, saat batas core X4
sudah pulih sebagian (2,15; 1,90; 1,65; 1,65; 1,46 GHz), jadi angkanya condong cepat.

| Model | Size (MB) | Load median (ms) | Latency mean (ms) | Latency median (ms) | Rentang median run (ms) | PSS sendirian (MB) |
|---|---|---|---|---|---|---|
| student6_fp32.onnx | 327.8 | 645 | 119 | **103** | 102–131 | 633.8 |
| student6_int8.onnx | 82.4 | 474 | 41 | **39** | 36–40 | 279.3 |
| student_lite_fp32.onnx | 47.1 | 953 | 285 | **273** | 269–297 | 529.9 |
| student_lite_int8.onnx | 12.4 | 983 | 86 | **82** | 73–98 | 247.0 |
| teacher_fp32.onnx | 498.1 | 1408 | 294,5 | **277** | 272–322 | 977.1 |
| teacher_int8.onnx | 125.3 | 1148 | 89 | **79** | 72–95 | 386.3 |

INT8 2,6–3,5× lebih cepat dari FP32 (student 6-layer 103 → 39 ms, ultra-light 273 → 82, teacher 277 → 79).
Pada INT8, student 6-layer 2,0× lebih cepat dari teacher (39 vs 79 ms). Pada FP32 perbandingannya 2,7×
(103 vs 277 ms), tetapi student di sini diukur di batas frekuensi yang lebih tinggi. Bila keduanya diukur
di batas yang sama, student 6-layer FP32 lebih cepat 2,1–2,5×: di run 6 seri ini 131 vs 322 ms, di seri
jeda 5 detik 138–147 vs 294–344 ms. Ultra-light kembali sama dengan teacher (273 vs 277 ms; 82 vs 79 ms). Waktu muat teacher
1408 → 1148 ms dan student 6-layer 645 → 474 ms, tetapi di HP ini waktu muat bervariasi antar run
(student 6-layer INT8 301–613 ms) dan ultra-light tidak menurun (953 → 983 ms).

**PSS diukur sendirian.** Kolom PSS di atas berasal dari uji terpisah (`results_v2/pocof6_solo/`): tiap model
dijalankan sendirian, karena pada HP ini PSS dari run berurutan masih memuat sisa memori model sebelumnya.
Saat keenam model berjalan berurutan, PSS-nya 633–639 MB (student 6-layer FP32), 433–456 (INT8), 556–579
(ultra-light FP32), 556–575 (INT8), 980–1.023 (teacher FP32), dan 375–675 (teacher INT8). Model pertama tidak
terpengaruh dan model INT8 paling terpengaruh. PSS sendirian INT8 adalah 40–47% dari FP32. Di Aquos R3 uji
yang sama memberi nilai 0–18 MB di bawah PSS berurutan, jadi tabel HP itu tetap memakai PSS run 8–12; di
emulator uji sendirian belum dilakukan.

**Seri mulai dingin (run 1–5, jeda ≥ 5 menit; tidak dipakai di tabel).** Dengan protokol yang sama seperti
Aquos R3, median antar-run: student 6-layer FP32 94 [91–94] ms, INT8 54 [26–70]; ultra-light FP32
205 [204–208], INT8 58 [57–129]; teacher FP32 208 [205–273], INT8 75 [57–92]. Model FP32 dengan jendela ukur
panjang stabil, tetapi median INT8 berpindah-pindah karena jendela ukurnya (4–13 detik) kadang jatuh tepat
saat batas frekuensi berubah. Latensi minimum tiap run justru rapat (student 6-layer INT8 26–37 ms,
ultra-light INT8 55–59, teacher INT8 56–71). Run pertama (91, 26, 205, 57, 207, 60 ms) adalah pengukuran
terdekat ke keadaan dingin: saat model pertama diukur batas frekuensi masih di 2,19 GHz atau lebih tinggi,
dan saat model terakhir diukur sudah turun ke 1,92 / 2,15 GHz.

**Seri jeda 5 detik (run 2–6; bukti tambahan, tidak dipakai di tabel).** Dijalankan paling akhir, saat HP
sudah panas (baterai 40,7–42,2 °C) dan batas model berikutnya turun sampai 1,40 / 1,32 GHz: student 6-layer
FP32 143 [105–147] ms, INT8 41 [40–47]; ultra-light FP32 303 [277–347], INT8 84 [74–121]; teacher FP32
326 [275–344], INT8 93 [81–116]. Untuk lima model selain model pertama, latensinya 2–18% lebih lambat
daripada seri di tabel; student 6-layer FP32 jauh lebih lambat (143 vs 103 ms) karena di seri ini ia terukur
setelah batas frekuensi turun. Ringkasan seri tambahan dibuat dengan `parse_results.py --select pocof6=1-5`
atau `--select pocof6s5=2-6`.

## Koreksi untuk run 3 Nov
- **RAM profil low-end:** perintah `-memory 2048` diabaikan emulator untuk image ini. Log emulator
  mencatat `Increasing RAM size to 4096MB` dan `/proc/meminfo` di guest melaporkan
  `MemTotal 4007036 kB` (`results_v2/device_info_low.txt`). Emulator, AVD, dan image sistem
  bertanggal 2 Nov 2026 dan tidak berubah sejak itu, jadi profil "Low-End 2 core / 2 GB RAM" di
  naskah terkirim hampir pasti berjalan dengan 4 GB — ini inferensi dari perangkat lunak yang sama;
  RAM run 3 Nov tidak pernah dicatat. Naskah revisi memakai label "emulator 2 core / 4 GB".
- **INT8 ultra-light 3 Nov** (40,6 MB; 327 ms dan 191 ms) hanya terkuantisasi sebagian. Versi v2
  terkuantisasi penuh (12,4 MB).
- **Latensi bergantung pada beban host:** run yang sama 2× lebih lambat saat host sedang dipakai
  berat (lihat *Pemilihan run*).

## Catatan analisis (run v2)
- **INT8 hampir 2× lebih cepat dari FP32** pada kedua profil dan ketiga model (2 core: 1,80–1,89×;
  4 core: 1,95–1,97×), dengan PSS jauh lebih kecil (profil 2 core): student 6-layer 563 → 194 MB
  (−66%), ultra-light 456 → 174 MB (−62%), teacher 905 → 284 MB (−69%). Profil 4 core hampir sama.
- **Student 6-layer 2,0× lebih cepat dari teacher** (FP32 133 vs 257 ms; INT8 71 vs 143 ms pada
  profil 2 core) dengan akurasi 0,722 vs 0,746 (Macro-F1 test, `analysis/out/table_main_formatted.csv`).
- **Ultra-light: 9% parameter dan 10% ukuran file teacher, tetapi latensinya sama dengan teacher**
  (FP32 257 vs 257 ms; INT8 136 vs 143 ms) dan sekitar 1,9–2,0× lebih lambat dari student 6-layer.
  Sebabnya di konfigurasi model: 12 layer selebar BERT-base (`hidden_size` 768,
  `intermediate_size` 3072) dengan `num_hidden_groups` 1 — bobotnya dibagi antar-layer, jadi
  komputasi per layer tetap sama dengan teacher. PSS-nya pun hampir sama dengan student 6-layer
  INT8 (174 vs 194 MB). Berbagi bobot menghemat penyimpanan, bukan komputasi maupun RAM eksekusi.
- **4 core vs 2 core:** 1,7–1,9× lebih cepat untuk semua model, hampir sebanding dengan jumlah core;
  PSS tidak berubah.
- **Waktu muat model** menurun bersama ukuran file (profil 2 core: teacher FP32 2235 ms → INT8
  838 ms; student 6-layer FP32 1926 ms → INT8 521 ms).
- **Di HP fisik INT8 2,6–2,8× lebih cepat dari FP32**, lebih besar daripada di emulator (hampir 2×):
  student 6-layer 126 → 48 ms, ultra-light 273 → 98 ms, teacher 281 → 102 ms. PSS turun 62–69%.
  Student 6-layer 2,2× (FP32) dan 2,1× (INT8) lebih cepat dari teacher; ultra-light kembali sama
  dengan teacher (273 vs 281 ms; 98 vs 102 ms).
- **HP fisik lebih lambat daripada emulator 4 core dan lebih cepat daripada emulator 2 core**
  (student 6-layer INT8: 48 ms di HP, 38 dan 71 ms di emulator). Angka emulator tidak bisa
  dipakai memperkirakan latensi HP dalam nilai absolut.
- **Beban berkelanjutan memicu mitigasi termal** untuk model terberat: pada run beruntun berjeda
  60 detik, teacher 1,9× lebih lambat mulai run ketiga (lihat bagian Aquos R3). Dengan jeda ≥ 5
  menit antar run, kelambatan itu tidak terjadi.
- **Di POCO F6 (beban berkelanjutan, batas frekuensi 1,59 / 1,46 GHz) INT8 2,6–3,5× lebih cepat dari
  FP32**, lebih besar daripada di emulator (1,8–2,0×) dan di Aquos R3 (2,6–2,8×); PSS sendirian INT8
  40–47% dari FP32. INT8 di HP ini sepadan dengan emulator 4 core (student 6-layer 39 ms vs 38;
  teacher 79 vs 75) dan lebih cepat daripada Aquos R3 (48 dan 102 ms), sedangkan FP32 lebih lambat
  daripada di emulator 4 core (teacher 277 vs 148 ms) dan sama dengan Aquos R3 (277 vs 281 ms).
- **Latensi di POCO F6 bergantung pada keadaan termalnya:** teacher FP32 205–273 ms dalam seri mulai
  dingin, 272–322 ms setelah beberapa menit beban, 275–344 ms saat sudah panas; teacher INT8 57–92,
  72–95, dan 81–116 ms.
- **Mitigasi termal berbeda antar HP.** Di Aquos R3 pembatasan muncul setelah beberapa run beruntun dan
  mengenai model terberat. Di POCO F6 pembatasan muncul dalam 10–15 detik dan mengenai semua model, dan
  batasnya sudah pulih sebagian dalam jeda 20–30 detik. Jendela ukur pendek (4–13 detik untuk model INT8)
  karena itu mudah terbagi dua kondisi, dan protokol yang dilaporkan perlu menyebut keadaan termalnya.
- **PSS dari run berurutan bisa memuat sisa memori model sebelumnya.** Di POCO F6 selisihnya besar untuk
  model INT8 (mis. student 6-layer INT8 433–456 MB berurutan vs 279 MB sendirian), jadi PSS HP itu diukur
  sendirian. Di Aquos R3 pemeriksaan yang sama hanya memberi selisih 0–18 MB. Di emulator uji sendirian belum
  dilakukan. PSS sendirian di POCO F6 konsisten 78–118 MB lebih tinggi daripada di Aquos R3 untuk keenam model.
- Aplikasi hanya mengukur latensi dan memori, bukan akurasi di perangkat.
