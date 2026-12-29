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
├── requirements-web.txt
├── requirements-vgg.txt
├── README_WEBSITE_FINAL.txt
└── README.md
```

Folder virtual environment, dataset mentah, notebook, arsip model, dan bobot model **tidak disertakan di GitHub**. Folder `models/` disiapkan melalui ZIP terpisah pada langkah instalasi. Jangan memasukkan kembali ZIP, dataset, atau bobot model ke Git.

## Instalasi dan penggunaan

Panduan berikut menggunakan **Windows PowerShell** pada folder root proyek. Siapkan Git, [uv](https://docs.astral.sh/uv/), koneksi internet untuk instalasi dependensi, dan akses ke file model kelompok.

### 1. Clone repository

```powershell
git clone https://github.com/S-RaudatulJannah/JST-lab.git
cd JST-lab
```

Jika repository sudah pernah di-clone, buka folder tersebut dan jalankan `git pull origin main` untuk memperoleh dokumentasi serta requirements terbaru. Simpan perubahan lokal terlebih dahulu jika ada.

### 2. Unduh dan ekstrak 16 model siap pakai

Bobot dan berkas konfigurasi model disediakan secara terpisah karena ukuran file besar. **Setelah clone, folder `models/` memang belum tersedia.**

**[Google Drive — unduh models_jst_lab.zip](https://drive.google.com/drive/folders/1gCKei_8ukX72s8qwMEtsSpQ4xcbDjN7R)**

Tautan tersebut membuka folder bersama TUBES JST. Pilih dan unduh hanya file `models_jst_lab.zip` (sekitar 747 MB). Gunakan akun yang sudah memiliki izin. Jika akses ditolak, hubungi pengelola folder; akses untuk dataset atau berkas lain tidak diperlukan.

1. Letakkan `models_jst_lab.zip` di root proyek, sejajar dengan `website/` dan `requirements-web.txt`.
2. Jika folder `models/` sudah ada dari instalasi sebelumnya, pindahkan atau ubah namanya terlebih dahulu sebagai cadangan agar tidak mencampur versi model.
3. Ekstrak ZIP menggunakan PowerShell:

```powershell
Expand-Archive -LiteralPath .\models_jst_lab.zip -DestinationPath .
```

Struktur setelah ekstraksi:

```text
JST-lab/
├── models/
│   ├── mlp/
│   │   ├── flora/
│   │   ├── cats_dogs/
│   │   ├── down_syndrome/
│   │   └── batik/
│   ├── mobilenetv2/   # empat dataset
│   ├── vgg16/         # empat dataset
│   └── cnn/           # empat dataset
├── experiments/
├── website/
├── requirements-web.txt
├── requirements-vgg.txt
└── vgg_service.py
```

Pastikan tidak terjadi folder bertingkat `models/models/`. Periksa dua contoh checkpoint:

```powershell
Test-Path .\models\mlp\flora\model.keras
Test-Path .\models\vgg16\flora\model.h5
```

Kedua perintah seharusnya menghasilkan `True`. Seluruh model akan diperiksa pada langkah verifikasi.

**Tidak perlu training ulang, mengunduh dataset mentah, menjalankan `prepare_models.py`, maupun mengonversi VGG16.** ZIP ini dimaksudkan untuk langsung menyediakan checkpoint, label kelas, konfigurasi preprocessing, dan scaler yang dibutuhkan. Skrip `prepare_models.py` tetap tersedia sebagai alternatif jika anggota kelompok memiliki paket ekspor model asli. Gunakan hanya checkpoint dan file pickle/joblib dari sumber kelompok yang terpercaya.

### 3. Buat environment dan instal dependensi

Web utama menggunakan Python 3.13 (TensorFlow 2.22.0), sedangkan VGG16 menggunakan Python 3.10 (TensorFlow 2.15.1). Jangan menggabungkan keduanya dalam satu environment.

```powershell
uv python install 3.13 3.10
uv venv .venv-web --python 3.13
uv venv .venv-vgg --python 3.10
```

Jika kedua environment sudah tersedia dan kompatibel, lewati pembuatan ulang. Instal dependensi sesuai versi yang dicatat dari environment Windows asli:

```powershell
uv pip install --python .\.venv-web\Scripts\python.exe -r .\requirements-web.txt
uv pip install --python .\.venv-vgg\Scripts\python.exe -r .\requirements-vgg.txt
```

Kedua daftar dependensi berasal dari `uv pip freeze` pada komputer pengembang. Instalasi ulang pada komputer atau sistem operasi berbeda belum diverifikasi. Panduan dan daftar dependensi ini ditujukan untuk Windows, bukan jaminan kompatibilitas lintas platform.

### 4. Verifikasi model

```powershell
.\.venv-web\Scripts\python.exe -u .\website\model_registry.py
```

Target keluaran: `Registry berhasil: 16/16`. Jika hasil belum 16/16, periksa lokasi dan kelengkapan hasil ekstraksi ZIP sebelum melanjutkan.

### 5. Jalankan layanan VGG16 (terminal 1)

```powershell
.\.venv-vgg\Scripts\python.exe -u .\vgg_service.py
```

Layanan aktif pada `http://127.0.0.1:8765`. Biarkan terminal berjalan.

### 6. Jalankan website utama (terminal 2)

Buka terminal PowerShell kedua di root proyek:

```powershell
.\.venv-web\Scripts\python.exe -m uvicorn website.main:app --host 127.0.0.1 --port 8000
```

Buka [http://127.0.0.1:8000](http://127.0.0.1:8000) di browser. Kedua terminal harus tetap aktif selama pengujian. Tidak diperlukan aktivasi virtual environment secara manual karena masing-masing perintah menggunakan executable Python yang tepat.

### 7. Uji Flora Vokal dengan rekam suara

1. Pilih menu **Klasifikasi** atau **Perbandingan Model**.
2. Pilih dataset **Flora Vokal**.
3. Pilih metode **Rekam suara** lalu izinkan akses mikrofon.
4. Ucapkan satu nama bunga, misalnya “matahari”, lalu berhenti merekam. Batas rekam otomatis adalah 6 detik.
5. Dengarkan hasil rekaman dan ulangi bila diperlukan.
6. Jalankan prediksi atau bandingkan empat model.

Fitur mikrofon memerlukan browser modern yang mendukung AudioWorklet dan akses mikrofon melalui localhost atau HTTPS. Metode upload WAV tetap tersedia.

## Troubleshooting

| Gejala | Solusi |
| :--- | :--- |
| Website menampilkan `Backend / model bermasalah`, tetapi halaman terbuka | Periksa folder `models/`. Endpoint `/api/models` membutuhkan file checkpoint dan konfigurasi dari ZIP. Jalankan verifikasi registry hingga 16/16. |
| VGG16 gagal, tetapi arsitektur lain berhasil | Pastikan terminal layanan VGG16 masih aktif pada port 8765 menggunakan `.venv-vgg`. |
| Uvicorn gagal dengan `WinError 10048` | Port 8000 sedang digunakan. Hentikan server lama dengan Ctrl+C pada terminal yang tepat, lalu jalankan ulang. |
| `uv` tidak dikenali | Instal uv dan buka kembali terminal. |
| Mikrofon ditolak atau tidak tersedia | Buka aplikasi melalui localhost, izinkan mikrofon di pengaturan browser, atau gunakan upload WAV. |
| Tidak dapat mengunduh ZIP | Minta izin dari pengelola folder Google Drive; jangan mengubah izin akses data kelompok menjadi publik tanpa persetujuan. |

Untuk membedakan masalah server dan file model, buka `/api/health` dan `/api/models` pada port 8000. Status `/api/health` yang siap tidak membuktikan bahwa 16 model telah terpasang; diperlukan verifikasi registry dan kedua runtime.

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
