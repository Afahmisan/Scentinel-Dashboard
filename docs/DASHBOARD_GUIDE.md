# Panduan Teknis Dashboard Scentinel

Dokumen ini merangkum penjelasan teknis, rumus fitur, aturan alarm, dan catatan metodologi yang sengaja dipisahkan dari tampilan antarmuka web agar layar operasional tetap ringkas saat pemantauan maupun presentasi.

## 1. Dua Model Live dan Keputusan Registry

Dashboard menjalankan dua jalur klasifikasi secara bersamaan pada aliran data 1 Hz dari ESP32-C3:

- Model 1 (`SVM RBF`): berjalan di Model Registry backend (`backend/app/ml.py`) menggunakan pipeline asli `MinMaxScaler + SVC(kernel="rbf")` per sampel. Model ini mengembalikan label kelas tunggal tanpa vektor probabilitas, serta menjadi sumber tunggal untuk `Keputusan registry` dan `Virtual alarm`.
- Model 2 (`XGBoost Shallow`): berjalan pada comparator backend (`backend/app/comparison.py`, bundle `research/artifacts/comparison.joblib`) menggunakan jendela geser 10 detik dan 15 fitur gas terkalibrasi tanpa input DHT11. Output berupa probabilitas 5 kelas yang dihaluskan memakai EMA (`alpha = 0.30`), dwell time 3 detik, dan histeresis 0.15 untuk mencegah kedipan label.

Panel `Live prediction` membandingkan kedua model ini secara langsung. Status `sepakat` atau `berbeda` menandakan apakah label kedua model cocok pada tick aktif.

## 2. Sistem Alarm 3-Tier dan Aktuasi Virtual

Setiap kelas asap dipetakan ke kebijakan `scentinel-3tier-v1` v3 (`backend/app/policies/alarm_policy.v1.json`):

| Tier | Kelas | Status di Dashboard | Aksi Alarm |
| --- | --- | --- | --- |
| Tier 1 | `netral` | Aman | Alarm nonaktif |
| Tier 2 | `dupa`, `rokok` | Alarm ditahan | Dicatat sebagai asap non-kebakaran tanpa menyalakan sirine |
| Tier 3 | `tissue`, `kardus` | Bahaya kebakaran | Memicu alarm virtual setelah 3 prediksi beruntun, pulih setelah 5 prediksi `QUIET` beruntun |
| OOD | Di luar 5 kelas | Pola tidak dikenal | Perlu verifikasi operator |

Aktuasi fisik (sirine/relay alarm) dinonaktifkan di backend dan tidak memiliki endpoint aktuator. Status `UNKNOWN` berarti tidak ada prediksi valid (misalnya sensor sedang pemanasan atau tidak ada model aktif) dan tidak pernah dihitung sebagai bukti udara aman.

## 3. Radar Odor Fingerprint, Activity Gate, dan OOD

- Normalisasi radar: keempat sumbu (`MQ-2`, `MQ-5`, `MQ-7`, `MQ-8`) dihitung dari rasio perubahan tegangan terhadap baseline udara bersih (`V0`), lalu dinormalisasi L2 dengan regularisasi `sigma0 = 50 mV` ke rentang 0 sampai 1. Bentuk poligon tetap stabil meski konsentrasi asap berubah. Baseline `V0` memakai hasil tombol `Kalibrasi V0` (rata-rata 8 detik udara bersih) atau jatuh ke nilai referensi pipeline (`v0_production_mv`) jika belum dikalibrasi.
- Activity gate: apabila besar vektor perubahan `||dV||` di bawah `350 mV`, sistem menahan klasifikasi dan membaca kondisi sebagai udara bersih.
- Deteksi Out-of-Distribution (OOD): jarak Mahalanobis dihitung terhadap centroid kelas terdekat menggunakan kovariansi Ledoit-Wolf pada 15 fitur gas. Batas ambang `8.06` berasal dari persentil ke-95 (p95) evaluasi out-of-fold.
- Kanal tambahan `MQ-135` dicatat hanya untuk pemantauan dan tidak masuk ke input klasifikasi 4 sensor inti.
- Grafik deret waktu menampilkan hingga 300 sampel (sekitar 5 menit pada 1 Hz). Jeda di atas 3 detik atau reboot perangkat digambar sebagai garis putus, bukan disambung interpolasi.

## 4. Protokol Evaluasi dan Perbandingan 6 Model

Halaman `Model comparison` memuat hasil evaluasi offline dari `outputs/evaluation_report.json` pada 25 sesi terkurasi (5 sesi terbaru per kelas):

- Validasi silang: 5-Fold `StratifiedGroupKFold` (pengelompokan per `session_id` agar sesi uji tidak pernah bocor ke data latih) dan 25-Fold Leave-One-Session-Out (LOSO). Semua fitur menggunakan 15 fitur gas tanpa DHT11.
- Brier score mengukur kualitas kalibrasi probabilitas (makin rendah makin terkalibrasi). Latensi diukur per jendela 10 detik.
- Evaluasi pengurangan false alarm membandingkan keenam model terhadap detektor asap konvensional yang diasumsikan memicu alarm pada semua 10 sesi asap non-kebakaran (`dupa` dan `rokok`). Rumus pengurangan adalah `1 - (false alarm model / false alarm konvensional)`.
- Feature importance dihitung dengan metode permutation importance (penurunan macro-F1 saat fitur diacak).
- Proyeksi 2D membandingkan PCA (menjaga variansi mentah sehingga `dupa`, `rokok`, dan `tissue` saling tumpang tindih) melawan Shrinkage LDA (memaksimalkan pemisahan antar kelas). Crosshair live di peta LDA memproyeksikan jendela aktif XGBoost secara real-time.
- Ablasi SVM menunjukkan alasan skor lebih tinggi ditolak: split acak per baris (95.5%) bocor karena sampel 1 detik bertetangga masuk train dan test; penambahan DHT11 (88.1%) tampak lebih tinggi namun memanfaatkan bias suhu Hari 2 dan tidak menaikkan akurasi level sesi (tetap 22/25 = 88%).

## 5. Kualitas Dataset, Audit Outlier, dan Drift Lintas Hari

Halaman `Dataset quality` memuat hasil audit dari `outputs/diagnostics_report.json`:

- Seleksi data: 5 sesi terbaru per kelas (total 25 sesi), menyingkirkan duplikat MD5 identik `Rokok/1.csv == Rokok/2.csv` dan berkas uji pendek `dataset_session_9.csv` (9 baris).
- Pembersihan baris: dari 5.468 baris mentah, 4.970 baris valid (90.9%) dipertahankan dan menghasilkan 960 jendela latih. Baris yang dibuang terdiri dari fase `warming_up` (478 baris), pompa mati awal (19 baris), dan fragmen sebelum reboot (1 baris). Pada timeline sesi, batang solid menunjukkan baris valid dan arsir oranye menunjukkan baris yang dibuang.
- Audit `Dupa/dataset_session_20.csv`: meski amplitudo responsnya lebih rendah (`1.096 mV` terhadap rata-rata `3.557 mV` pada 4 sesi dupa lain), arah pola sensornya konsisten dengan cosine similarity `0.9209` (tertinggi di antara kelima kelas), sehingga sesi dipertahankan sebagai sampel dupa konsentrasi rendah.
- Drift lintas hari MQ-5: kelima sesi `kardus` direkam pada Hari 2 saat suhu ruang naik ke 50 sampai 52 °C dengan kelembapan turun hingga 17 %RH, menggeser baseline MQ-5 sebesar `+663.1 mV`. Karena itu DHT11 hanya dipakai untuk diagnostik drift dan tidak dimasukkan ke input fitur model.

## 6. Halaman Pendukung Sistem

- Diagnostics (ADC): ADS1115 16-bit beroperasi pada gain 2/3 (`FSR 6144 mV`, resolusi `0.1875 mV/LSB`). Nilai raw mentah dan tegangan mV dibaca langsung dari payload telemetri tanpa interpolasi.
- Data collection: pembukaan sesi rekaman otomatis mengirim perintah pompa ON (`GPIO 10`, TTL 10 detik) dan mengembalikannya ke OFF saat sesi berhenti. Penghitung browser mencerminkan buffer tampilan aktif, sedangkan ekspor CSV berasal dari database server.
- SVM training dan Model registry: pelatihan memisahkan data uji berdasarkan grup sesi (bukan baris acak) agar evaluasi jujur. Aktivasi model memverifikasi checksum SHA-256 artefak serta kesesuaian profil hardware sebelum mengaktifkan inferensi.
- Settings: profil hardware (`hardware.profile.json`) mencatat pemetaan kanal ADC, alamat I2C, dan status verifikasi fisik tiap sensor.
