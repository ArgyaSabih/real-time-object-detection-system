# RTOD — Real-Time Object Detection System

Sistem deteksi objek real-time berbasis webcam menggunakan OpenCV dan YOLO.

## 1. Ikhtisar

RTOD adalah aplikasi desktop mandiri yang mengakuisisi aliran video dari webcam,
menjalankan inferensi model YOLO pre-trained (dataset COCO, 80 kelas) pada setiap
bingkai, lalu menampilkan bounding box, label kelas, dan skor keyakinan secara
langsung di layar.

## 2. Fitur

- Akuisisi webcam terintegrasi maupun eksternal melalui `cv2.VideoCapture`
- Deteksi 80 kelas objek COCO dengan model YOLO26n
- Deteksi banyak objek secara simultan dalam satu bingkai
- Bounding box berwarna konsisten per kelas, label + skor dengan latar kontras
- Panel informasi diagnostik: FPS, jumlah objek, nama model, ambang keyakinan
- Penyesuaian ambang keyakinan saat aplikasi berjalan
- Penyimpanan tangkapan layar bingkai teranotasi
- Konfigurasi terpusat pada satu berkas `config.py`

## 3. Kebutuhan Sistem

| Komponen       | Minimum                            | Rekomendasi                        |
| -------------- | ---------------------------------- | ---------------------------------- |
| Prosesor       | Intel Core i3 gen ke-8 atau setara | Intel Core i5/i7 gen ke-10 ke atas |
| Memori         | 4 GB                               | 8 GB atau lebih                    |
| Kartu grafis   | Tidak diperlukan (integrated)      | NVIDIA GPU dengan dukungan CUDA    |
| Penyimpanan    | 2 GB ruang kosong                  | 5 GB ruang kosong                  |
| Kamera         | Webcam 480p                        | Webcam 720p atau lebih tinggi      |
| Sistem operasi | Windows 10, Ubuntu 20.04, macOS 11 | Windows 11, Ubuntu 22.04, macOS 13 |
| Python         | 3.9                                | 3.11 atau lebih baru               |

## 4. Pemasangan

### 4.1 Menyiapkan lingkungan virtual

Lingkungan virtual terisolasi mencegah konflik versi antar-dependensi
(mitigasi risiko R-05).

Windows (PowerShell):

```bash
python -m venv .venv
```

```bash
.venv\Scripts\Activate.ps1
```

> **Windows — batas panjang path.** Apabila proyek berada pada direktori yang
> dalam, pemasangan `torch` dapat gagal dengan galat
> `[WinError 206] The filename or extension is too long`. Penyebabnya adalah
> batas MAX_PATH 260 karakter, bukan kesalahan konfigurasi proyek. Solusi
> termudah adalah menempatkan lingkungan virtual pada direktori berpath pendek:
>
> ```bash
> python -m venv C:\Users\<nama>\.venvs\rtod
> ```
>
> ```bash
> C:\Users\<nama>\.venvs\rtod\Scripts\Activate.ps1
> ```
>
> Alternatif lain adalah mengaktifkan dukungan path panjang pada Windows
> (memerlukan hak administrator dan mulai ulang).

Linux / macOS:

```bash
python3 -m venv .venv && source .venv/bin/activate
```

### 4.2 Memasang dependensi

```bash
pip install -r requirements.txt
```

### 4.3 Menyiapkan bobot model

Bobot `yolo26n.pt` terunduh otomatis ke direktori `models/` pada eksekusi
pertama. Untuk demonstrasi tanpa koneksi internet, unduh lebih dahulu
(mitigasi risiko R-06):

```bash
python -c "from ultralytics import YOLO; YOLO('models/yolo26n.pt')"
```

## 5. Menjalankan Aplikasi

```bash
python main.py
```

Jendela tampilan akan terbuka dan menampilkan aliran webcam beserta anotasi
hasil deteksi.

## 6. Pintasan Papan Ketik

| Tombol         | Fungsi                                                   |
| -------------- | -------------------------------------------------------- |
| `Q` atau `Esc` | Menghentikan aplikasi dan melepaskan seluruh sumber daya |
| `S`            | Menyimpan tangkapan layar ke `output/screenshots/`       |
| `H`            | Menampilkan atau menyembunyikan panel informasi          |
| `P`            | Menjeda dan melanjutkan pemrosesan                       |
| `+` / `-`      | Menaikkan atau menurunkan ambang keyakinan sebesar 0,05  |

## 7. Konfigurasi

| Parameter              | Nilai Baku   | Rentang          | Keterangan                                            |
| ---------------------- | ------------ | ---------------- | ----------------------------------------------------- |
| `CONFIDENCE_THRESHOLD` | 0.50         | 0.10 – 0.95      | Ambang minimum skor keyakinan                         |
| `IOU_THRESHOLD`        | 0.45         | 0.30 – 0.70      | Ambang tumpang tindih pada NMS                        |
| `INPUT_SIZE`           | 416          | 320 / 416 / 640  | Dimensi sisi masukan model (lihat bagian 10)          |
| `MAX_DETECTIONS`       | 50           | 1 – 300          | Batas objek yang dilaporkan per bingkai               |
| `DEVICE`               | `cpu`        | `cpu` / `cuda:0` | Perangkat komputasi                                   |
| `CAMERA_INDEX`         | 0            | 0 – 4            | Indeks perangkat kamera                               |
| `FRAME_WIDTH`          | 640          | 320 – 1280       | Lebar bingkai akuisisi                                |
| `FRAME_HEIGHT`         | 480          | 240 – 720        | Tinggi bingkai akuisisi                               |
| `MODEL_NAME`           | `yolo26n.pt` | —                | Berkas bobot; `yolo26s.pt` untuk akurasi lebih tinggi |
| `CLASS_FILTER`         | `None`       | daftar indeks    | Pembatasan pada subhimpunan kelas                     |
| `MIRROR_HORIZONTAL`    | `True`       | bool             | Mode pencerminan horizontal                           |

## 8. Struktur Proyek

```
rtod_object_detection/
├── main.py                      # Titik masuk; orkestrasi perulangan utama
├── config.py                    # Seluruh parameter konfigurasi terpusat
├── requirements.txt             # Daftar dependensi beserta versinya
├── README.md                    # Petunjuk pemasangan dan pengoperasian
│
├── src/
│   ├── __init__.py
│   ├── camera.py                # M1  Akuisisi video dari webcam
│   ├── detector.py              # M3+M4  Model, inferensi, pascapemrosesan
│   ├── visualizer.py            # M5  Bounding box, label, panel informasi
│   ├── fps_counter.py           # Pengukuran laju bingkai
│   └── utils.py                 # Warna kelas, penamaan berkas
│
├── models/
│   └── yolo26n.pt               # Bobot pre-trained (terunduh otomatis)
│
├── output/
│   └── screenshots/             # Tangkapan layar hasil perintah pengguna
│
├── tools/                       # Instrumentasi pengujian (PRD Bab 10.1)
│   ├── benchmark_backend.py     # Pengujian Kinerja antar-backend
│   └── stability_test.py        # Pengujian Ketahanan 30 menit
│
└── tests/
    ├── test_utils.py
    ├── test_config_validate.py
    ├── test_fps_counter.py
    ├── test_detector_postprocess.py
    └── test_visualizer.py
```

## 9. Arsitektur Pipeline

```
WEBCAM
  │ bingkai BGR mentah
  ▼
M1  Video Capture      camera.py       cv2.VideoCapture
  ▼
M2  Preprocessing      detector.py     resize, letterbox, normalisasi
  ▼
M3  Inference Engine   detector.py     model YOLO (forward pass)
  ▼
M4  Postprocessing     detector.py     filter confidence + NMS
  ▼
M5  Visualizer         visualizer.py   bounding box, label, HUD
  ▼
M6  Display Window     main.py         cv2.imshow
  ▼
M7  Resource Release   main.py         release() + destroyAllWindows()
```

Tahap M2 dieksekusi di dalam pipeline Ultralytics dengan parameter yang
diteruskan dari `config.py`.

### Kontrak data antarmodul

Keluaran `Detector.detect()` berupa `List[Detection]`:

```python
Detection(
    class_id=0,                     # indeks kelas COCO (0-79)
    class_name="person",            # nama kelas
    confidence=0.94,                # skor keyakinan 0.0 - 1.0
    bbox=(x1, y1, x2, y2),          # koordinat piksel pada bingkai asli
)
```

## 10. Pengujian

Menjalankan seluruh pengujian unit dan integrasi:

```bash
python -m unittest discover -s tests -v
```

Pengujian tidak memerlukan webcam maupun bobot model — masukan sintetis dipakai
agar dapat dieksekusi pada lingkungan mana pun.

| Berkas                         | Cakupan                                                                                      |
| ------------------------------ | -------------------------------------------------------------------------------------------- |
| `test_utils.py`                | Pemetaan warna per kelas, penamaan berstempel waktu, keunikan jalur berkas, pembatasan nilai |
| `test_config_validate.py`      | Penolakan parameter di luar rentang, sinkronisasi bobot ekspor dengan `INPUT_SIZE`           |
| `test_fps_counter.py`          | Rerata bergerak FPS, jendela sampel, reset                                                   |
| `test_detector_postprocess.py` | Penyaringan ambang, pemotongan koordinat, urutan, kontrak data                               |
| `test_visualizer.py`           | Penggambaran anotasi, kasus tepi bingkai, panel informasi                                    |

Pengujian kinerja dan ketahanan dijalankan melalui `tools/`:

```bash
python tools/benchmark_backend.py
```

```bash
python tools/stability_test.py 30
```

Keduanya memerlukan webcam yang tidak sedang dipakai proses lain, dan
**benchmark harus dijalankan pada mesin idle** — beban lain merusak hasilnya
secara signifikan (lihat peringatan pada bagian 10a).

Pengujian fungsional dan penerimaan dilakukan secara manual
mengikuti kasus uji TC-01 s.d. TC-14 pada Bab 10.2 PRD.

## 10a. Hasil Pengukuran pada Perangkat Uji

Pengukuran dilakukan dengan webcam nyata dan bobot `yolo26n.pt`, resolusi
akuisisi 640×480, perangkat CPU tanpa GPU, 60 bingkai terukur setelah 10
bingkai pemanasan.

Perangkat uji: AMD Ryzen 5 6600H (6 inti / 12 utas), tanpa GPU diskret,
akuisisi webcam 1280×720, backend PyTorch, `input_size=416`.

| Metrik (Bab 11.2 PRD)   | Target     | Hasil                   | Status    |
| ----------------------- | ---------- | ----------------------- | --------- |
| Laju bingkai efektif    | ≥ 15 FPS   | 16,7 FPS                | Terpenuhi |
| Latensi inferensi p95   | ≤ 200 ms   | 64,5 ms                 | Terpenuhi |
| Skor keyakinan rerata   | ≥ 0,70     | 0,89                    | Terpenuhi |
| Waktu inisialisasi      | ≤ 10 detik | 7,2 detik               | Terpenuhi |
| Penggunaan memori (RSS) | ≤ 2 GB     | 329 MB                  | Terpenuhi |
| Stabilitas operasi      | ≥ 30 menit | 29,5 menit, tanpa henti | Terpenuhi |

### Uji ketahanan 30 menit (NFR-05, AC-08)

Dijalankan dengan `tools/stability_test.py`. Log terperinci tersimpan pada
`output/benchmarks/stability_log.csv`.

| Aspek                  | Hasil                     |
| ---------------------- | ------------------------- |
| Durasi                 | 29,5 menit tanpa henti    |
| Bingkai diproses       | 25.024                    |
| Kegagalan baca bingkai | 0                         |
| RSS awal → akhir       | 328,6 MB → 323,1 MB       |
| Drift memori           | **−2,1 MB** (−4,3 MB/jam) |
| RSS puncak             | 329,3 MB                  |
| Crash                  | tidak ada                 |

Drift memori bernilai **negatif**, artinya tidak ada kebocoran memori.

Temuan penting: laju bingkai **menurun** sepanjang sesi, dari 16,7 FPS pada
lima menit pertama menjadi sekitar 14 FPS pada sepertiga akhir. Sebagian
disebabkan proses lain yang berjalan bersamaan selama pengujian, namun pola
penurunan pada beban CPU berkelanjutan juga konsisten dengan pembatasan termal
(thermal throttling) yang lazim pada laptop. Implikasinya, **pengukuran FPS
berdurasi pendek cenderung terlalu optimistis** dibandingkan operasi
berkepanjangan, sehingga margin terhadap ambang 15 FPS perlu disediakan.

### Perbandingan backend inferensi

Dijalankan dengan `tools/benchmark_backend.py` pada mesin idle, citra masukan
identik untuk seluruh kombinasi, 40 iterasi terukur setelah 8 iterasi
pemanasan.

| `input_size` | PyTorch            | ONNX Runtime           | OpenVINO           |
| ------------ | ------------------ | ---------------------- | ------------------ |
| 320          | 64,6 ms (15,5 FPS) | **27,2 ms (36,8 FPS)** | 33,5 ms (29,8 FPS) |
| 416          | 61,1 ms (16,4 FPS) | **29,5 ms (33,9 FPS)** | 40,3 ms (24,8 FPS) |
| 640          | 92,6 ms (10,8 FPS) | **57,7 ms (17,3 FPS)** | 86,1 ms (11,6 FPS) |

ONNX Runtime konsisten menjadi yang tercepat, kira-kira dua kali lipat
kecepatan PyTorch, diikuti OpenVINO. Perlu dicatat bahwa OpenVINO umumnya
paling optimal pada prosesor Intel, sedangkan perangkat uji ini menggunakan
prosesor AMD.

**Peringatan metodologis.** Pengukuran pertama dilakukan sementara uji
ketahanan masih berjalan, dan hasilnya menyimpang jauh — OpenVINO pada 640
terukur 193,6 ms, lebih dari dua kali lipat nilai sebenarnya, sehingga sempat
disimpulkan lebih lambat daripada PyTorch. Benchmark inferensi **wajib**
dijalankan pada mesin yang tidak menjalankan beban lain.

### Penyimpangan dari nilai baku PRD

`INPUT_SIZE` diubah dari **640** menjadi **416**, karena
pada backend PyTorch nilai 640 hanya mencapai 10,8 FPS sehingga NFR-01 dan
AC-06 yang berstatus **wajib** tidak terpenuhi. Penurunan `input_size`
merupakan strategi mitigasi risiko R-01 yang ditetapkan PRD itu sendiri.

Nilai 640 sesuai PRD dapat dipulihkan dengan mengganti `MODEL_NAME` menjadi
`yolo26n_640.onnx` (17,3 FPS). Namun marginnya hanya sekitar 15% terhadap
ambang 15 FPS, sementara uji ketahanan menunjukkan penurunan laju bingkai pada
operasi berkepanjangan dengan besaran serupa. Konfigurasi tersebut karenanya
perlu diverifikasi dengan `tools/stability_test.py` sebelum ditetapkan.

Kombinasi paling lapang adalah `yolo26n_416.onnx` pada `INPUT_SIZE = 416`
(33,9 FPS), yang menyediakan margin lebih dari dua kali lipat ambang wajib.

## 11. Pemecahan Masalah

**Kamera tidak dapat diakses (TC-02).**
Tutup aplikasi lain yang memakai kamera (Zoom, Teams, Meet, peramban). Periksa
izin akses kamera pada pengaturan sistem operasi. Untuk webcam eksternal, ubah
`CAMERA_INDEX` pada `config.py` menjadi 1 atau 2.

**FPS di bawah 15 (risiko R-01).**
Cara paling efektif adalah beralih ke bobot ONNX — sekitar dua kali lebih cepat
tanpa mengubah `input_size`. Bangkitkan artefaknya dengan
`python tools/benchmark_backend.py`, lalu ubah `MODEL_NAME` menjadi
`yolo26n_416.onnx` pada `config.py`. Alternatif lain: turunkan `INPUT_SIZE` ke
320, turunkan resolusi akuisisi, atau aktifkan GPU melalui `DEVICE = "cuda:0"`.
Lihat bagian 10a untuk perbandingan kuantitatif.

**Objek tidak terdeteksi.**
Pastikan objek termasuk dalam 80 kelas COCO (Lampiran A PRD). Turunkan
`CONFIDENCE_THRESHOLD` atau tekan `-` saat aplikasi berjalan. Periksa kondisi
pencahayaan ruangan.

**Pemasangan gagal: `[WinError 206] The filename or extension is too long`.**
Batas MAX_PATH 260 karakter pada Windows. Buat lingkungan virtual pada
direktori berpath pendek sesuai catatan pada bagian 4.1.

**Bobot model gagal diunduh.**
Eksekusi pertama membutuhkan koneksi internet. Unduh bobot lebih dahulu sesuai
bagian 4.3, atau salin berkas `.pt` secara manual ke direktori `models/`.

## 12. Batasan Versi 1.0

Pelatihan ulang / fine-tuning model,
pelacakan objek antar-bingkai, penyimpanan ke basis data atau rekaman video,
antarmuka grafis desktop maupun web, penyebaran ke server atau perangkat tepi,
autentikasi pengguna, serta sumber masukan selain webcam.

## 13. Lisensi

Proyek akademik. Seluruh pustaka yang digunakan berlisensi sumber terbuka.
Ultralytics YOLO berlisensi AGPL-3.0.
