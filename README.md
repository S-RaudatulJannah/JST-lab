# JST Lab — Neural Network Classification

JST Lab merupakan proyek mata kuliah **Jaringan Saraf Tiruan (JST)** yang mengintegrasikan empat arsitektur jaringan saraf tiruan untuk klasifikasi audio dan gambar. Aplikasi berbasis web ini menyediakan pengujian satu model, perbandingan empat model pada input yang sama, serta visualisasi hasil eksperimen yang telah dilaporkan oleh anggota kelompok.

Sistem menggunakan **16 model hasil training** (4 arsitektur × 4 dataset), dengan preprocessing dan konfigurasi kelas sesuai masing-masing model.

## Fitur

- Dashboard ringkasan model, dataset, dan performa test set.
- Klasifikasi menggunakan satu arsitektur.
- Perbandingan MLP, MobileNetV2, VGG16, dan CNN pada input yang sama.
- Rekam suara langsung melalui mikrofon khusus Flora Vokal, dengan timer, visualisasi gelombang, pemutar ulang, dan ekspor internal ke WAV mono PCM 16-bit, 16 kHz.
- Upload file WAV atau gambar JPG, JPEG, PNG, dan BMP (maksimal 20 MB).
- Tampilan kelas prediksi, skor model, Top 5 probabilitas, parameter, ukuran model, dan waktu proses.
- Visualisasi accuracy, precision, recall, F1-score, confusion matrix, learning curve, dan eksperimen tambahan yang tersedia.
- Unduh laporan dan grafik eksperimen asli.

## Dataset

| Dataset | Jenis input | Jumlah kelas |
| :--- | :--- | ---: |
| Flora Vokal | Audio / ucapan nama bunga | 10 |
| Cats and Dogs | Gambar | 2 |
| Down Syndrome | Gambar dataset akademik | 2 |
| Motif Batik | Gambar | 20 |

Dataset Down Syndrome hanya digunakan untuk **evaluasi akademik terhadap sampel yang diizinkan**. Aplikasi tidak ditujukan untuk diagnosis atau skrining medis.

## Arsitektur model

| Arsitektur | Input model | Runtime |
| :--- | :--- | :--- |
| Multi-Layer Perceptron (MLP) | Vektor fitur (dimensi sesuai dataset) | TensorFlow 2.22.0 |
| MobileNetV2 | 224 × 224 × 3 | TensorFlow 2.22.0 |
| VGG16 | 224 × 224 × 3 | TensorFlow 2.15.1 melalui layanan lokal |
| Convolutional Neural Network (CNN) | 160 × 160 × 3 | TensorFlow 2.22.0 |

```mermaid
flowchart LR
    A[Input gambar / audio WAV] --> B[FastAPI]
    R[Rekam suara Flora Vokal] --> A
    B --> C[Preprocessing sesuai model]
    C --> D[MLP / MobileNetV2 / CNN]
    C --> E[Layanan VGG16 lokal]
    D --> F[Prediksi dan probabilitas]
    E --> F
    F --> G[Antarmuka JST Lab]
    H[Manifest hasil eksperimen] --> G
```

MLP menggunakan fitur yang sesuai dengan setiap dataset, sementara model konvolusional memproses representasi gambar, termasuk spektrogram untuk input audio. VGG16 berjalan dalam environment terpisah untuk mempertahankan kompatibilitas checkpoint H5 asli.

## Hasil evaluasi

Accuracy pada laporan pengujian asli kelompok:

| Dataset | MLP | MobileNetV2 | VGG16 | CNN |
| :--- | ---: | ---: | ---: | ---: |
| Flora Vokal | 90.00% | 90.00% | 87.50% | 10.00% |
| Cats and Dogs | 59.42% | 95.65% | 81.16% | 56.52% |
| Down Syndrome | 79.40% | 87.00% | 89.75% | 69.33% |
| Motif Batik | 19.55% | 29.73% | 26.29% | 12.16% |

Seluruh metrik, jumlah sampel uji, sumber, dan berkas visualisasi tersedia pada [summary_metrics.csv](experiments/summary_metrics.csv), [manifest.json](experiments/manifest.json), serta direktori [experiments](experiments/).

**Catatan interpretasi:** Jumlah dan pembagian test set antararsitektur tidak seluruhnya identik. Perbandingan ini bersifat deskriptif, bukan benchmark terkontrol. Skor model untuk satu input bukan accuracy test set. Kurva training MLP merupakan kurva baseline; evaluasi VGG16 Flora dilaporkan pada epoch 30 sedangkan checkpoint disimpan pada epoch 26; confusion matrix VGG16 Down Syndrome ditandai sebagai estimasi.

## Teknologi

- **Backend:** Python, FastAPI, Uvicorn
- **Machine learning:** TensorFlow/Keras, NumPy, scikit-learn, joblib
- **Preprocessing:** librosa, SciPy, SoundFile, scikit-image, Pillow
- **Frontend:** HTML, CSS, JavaScript, Web Audio API
- **Visualisasi/analisis:** Matplotlib, Pandas
- **Environment:** uv, virtual environment terpisah untuk web dan VGG16

## Struktur repository

```text
JST-lab/
├── experiments/
│   ├── mlp/
│   ├── mobilenetv2/
│   ├── vgg16/
│   ├── cnn/
│   ├── manifest.json
│   └── summary_metrics.csv
├── website/
│   ├── static/
│   │   ├── css/
│   │   └── js/
│   ├── templates/
│   │   └── index.html
│   ├── main.py
│   ├── model_registry.py
│   ├── preprocessing.py
│   ├── inference.py
│   └── experiment_reports.py
├── prepare_models.py
├── verify_models.py
├── convert_vgg.py
├── vgg_service.py
├── test_vgg_service.py
├── integration_metadata.json
├── model_compatibility_results.csv
└── README_WEBSITE_FINAL.txt
```

Folder virtual environment, dataset mentah, notebook yang belum diperiksa, arsip model, dan bobot model **tidak disertakan di GitHub**. File model harus diperoleh melalui penyimpanan kelompok yang diizinkan.

## Instalasi dan penggunaan

Panduan berikut menggunakan Windows PowerShell. Prasyarat: Git, uv, koneksi internet untuk instalasi dependensi, dan paket model asli dari kelompok.

### 1. Clone repository

```powershell
git clone https://github.com/S-RaudatulJannah/JST-lab.git
cd JST-lab
```

### 2. Siapkan virtual environment

Web utama menggunakan Python 3.13, sedangkan VGG16 menggunakan Python 3.10 dengan TensorFlow 2.15.1.

```powershell
uv python install 3.13 3.10
uv venv .venv-web --python 3.13
uv venv .venv-vgg --python 3.10
```

Instal dependensi utama:

```powershell
uv pip install --python .\.venv-web\Scripts\python.exe "tensorflow==2.22.0" "scikit-learn==1.6.1" "scikit-image==0.25.2" "librosa==0.11.0" fastapi uvicorn python-multipart jinja2 numpy scipy soundfile pillow pandas matplotlib joblib
```

Instal runtime VGG16:

```powershell
uv pip install --python .\.venv-vgg\Scripts\python.exe "tensorflow==2.15.1"
```

Versi library lain mengikuti resolusi dependensi yang kompatibel. Untuk mereproduksi environment secara persis, gunakan hasil `uv pip freeze` dari environment asli kelompok; daftar pin lengkap belum disertakan dalam repository.

### 3. Siapkan model hasil training

Dapatkan secara terpisah paket model yang diizinkan, lalu letakkan di folder `model_packages/` pada root proyek. Skrip `prepare_models.py` mengharapkan sepuluh ZIP dengan awalan nama berikut:

- `flora_mlp_export`, `cats_dogs_mlp_export`, `down_syndrome_mlp_export`, `batik_mlp_export`
- `Rafina-MobileNetV2`
- `VGG16_BungaAudio_Dila`, `VGG16_CatsDogs_Rafina`, `VGG16_DownSyndrome_Naura`, `VGG16_MotifBatik_Resti`
- `Hasil CNN`

Jalankan ekstraksi:

```powershell
.\.venv-web\Scripts\python.exe -u .\prepare_models.py
```

Model akan tersusun pada `models/<architecture>/<dataset>/` bersama preprocessing config, label, dan scaler apabila diperlukan. VGG16 tetap menggunakan `model.h5`; arsitektur lainnya menggunakan `model.keras`. Jangan melakukan konversi VGG16 untuk menjalankan layanan normal. Gunakan hanya paket model terpercaya, termasuk file pickle/joblib.

Jika paket model tidak tersedia, halaman utama dan laporan eksperimen masih dapat disajikan, tetapi klasifikasi dan daftar model tidak dapat digunakan sepenuhnya.

### 4. Jalankan layanan VGG16 (terminal 1)

```powershell
.\.venv-vgg\Scripts\python.exe -u .\vgg_service.py
```

Layanan aktif pada `http://127.0.0.1:8765`. Biarkan terminal berjalan.

### 5. Jalankan website utama (terminal 2)

```powershell
.\.venv-web\Scripts\python.exe -m uvicorn website.main:app --host 127.0.0.1 --port 8000
```

Buka [http://127.0.0.1:8000](http://127.0.0.1:8000) di browser.

### 6. Uji Flora Vokal dengan rekam suara

1. Pilih menu **Klasifikasi** atau **Perbandingan Model**.
2. Pilih dataset **Flora Vokal**.
3. Pilih metode **Rekam suara** lalu izinkan akses mikrofon.
4. Ucapkan satu nama bunga, misalnya “matahari”, lalu berhenti merekam. Batas rekam otomatis adalah 6 detik.
5. Dengarkan hasil rekaman dan ulangi bila diperlukan.
6. Jalankan prediksi atau bandingkan empat model.

Fitur mikrofon memerlukan browser modern yang mendukung AudioWorklet dan akses mikrofon melalui localhost atau HTTPS. Metode upload WAV tetap tersedia.

## API

Dokumentasi interaktif FastAPI tersedia di [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

| Method | Endpoint | Fungsi |
| :--- | :--- | :--- |
| GET | `/api/health` | Status backend |
| GET | `/api/datasets` | Daftar dataset |
| GET | `/api/models` | Metadata model |
| POST | `/api/predict` | Klasifikasi satu model |
| POST | `/api/compare` | Perbandingan empat model |
| GET | `/api/experiment-reports/manifest` | Indeks laporan asli |
| GET | `/api/experiment-reports/file/{path}` | Akses berkas laporan |

## Verifikasi

Dengan paket model dan kedua runtime sudah tersedia:

```powershell
.\.venv-web\Scripts\python.exe -u .\website\model_registry.py
.\.venv-web\Scripts\python.exe -u .\website\preprocessing.py
.\.venv-web\Scripts\python.exe -u .\website\inference.py
```

Pengujian integrasi sebelumnya berhasil menjalankan inferensi 16/16 model melalui dua runtime. File `model_compatibility_results.csv` merekam pengujian awal dalam runtime web sebelum pemisahan VGG16. Pengujian ulang pada mesin lain dan pengujian mikrofon fisik diperlukan setelah instalasi.

## Tujuan akademik

Proyek ini dikembangkan untuk pembelajaran jaringan saraf tiruan, integrasi model, dan perbandingan hasil eksperimen. Penggunaan dataset, notebook, dan checkpoint harus mengikuti izin serta lisensi pemilik masing-masing.
