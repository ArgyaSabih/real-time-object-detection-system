# Direktori Bobot Model

Direktori ini menampung bobot model pre-trained YOLO.

Pada eksekusi pertama, `src/detector.py` mengunduh `yolo26n.pt` secara otomatis
ke direktori ini apabila berkas belum tersedia. Unduhan hanya terjadi satu kali
dan memerlukan koneksi internet.

## Unduh manual

Untuk demonstrasi tanpa koneksi internet, unduh bobot terlebih dahulu:

```bash
python -c "from ultralytics import YOLO; YOLO('models/yolo26n.pt')"
```

Pastikan berkas `models/yolo26n.pt` sudah ada sebelum jadwal demonstrasi.

## Mengganti varian model

Ubah `MODEL_NAME` pada `config.py`:

| Varian         | Berkas       | Karakteristik                                |
| -------------- | ------------ | -------------------------------------------- |
| YOLO26n (baku) | `yolo26n.pt` | Paling ringan, tercepat pada CPU             |
| YOLO26s        | `yolo26s.pt` | Akurasi lebih tinggi, inferensi lebih lambat |

Berkas `.pt` tidak disertakan pada repositori karena berukuran besar.
