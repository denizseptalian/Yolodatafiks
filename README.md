# Uji Model YOLO11n Kematangan Sawit

Aplikasi Streamlit untuk menguji model YOLO11n (TFLite) pada gambar buah kelapa sawit. Unggah gambar, dan aplikasi menampilkan kotak deteksi beserta kelas kematangannya. File model lain juga bisa diunggah untuk dibandingkan.

## Isi repositori

- `test_model_app.py`: aplikasi Streamlit
- `best_model.tflite`: model bawaan yang dimuat otomatis
- `requirements.txt, packages.txt`: daftar paket

## Menjalankan secara lokal

```bash
pip install -r requirements.txt
streamlit run test_model_app.py
```

Untuk Streamlit Community Cloud, `requirements.txt` berisi paket Python dan `packages.txt` berisi paket sistem (apt) yang dibutuhkan.
