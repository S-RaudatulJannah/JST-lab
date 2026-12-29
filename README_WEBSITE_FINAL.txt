JST Lab — Website versi final (rekam suara Flora Vokal)
=====================================================
Prasyarat: proyek MLP yang sudah memiliki models, experiments (226 berkas),
.venv-web, .venv-vgg, dan vgg_service.py.

INSTALASI
1. Hentikan Uvicorn pada terminal server dengan Ctrl+C. Biarkan layanan
   VGG16 berjalan pada port 8765 (jika sudah aktif).
2. Simpan website_final.zip di root MLP.
3. Backup website lama:
   Rename-Item -LiteralPath .\website -NewName ("website_backup_" + (Get-Date -Format "yyyyMMdd_HHmmss"))
4. Ekstrak:
   Expand-Archive -LiteralPath .\website_final.zip -DestinationPath .
5. Jalankan:
   .\.venv-web\Scripts\python.exe -m uvicorn website.main:app --host 127.0.0.1 --port 8000
6. Buka http://127.0.0.1:8000/ dan tekan Ctrl+F5.
7. Jika port 8000 sudah digunakan, hentikan hanya server lama (bukan semua Python).

REKAM SUARA
- Klasifikasi atau Perbandingan Model > dataset Flora Vokal > Rekam suara.
- Klik Mulai rekam, izinkan mikrofon, segera ucapkan satu nama bunga,
  klik Berhenti. Rekaman otomatis berhenti maksimal 6 detik.
- Dengarkan hasil rekaman lewat pemutar audio, pilih Rekam ulang jika perlu.
- Klik Jalankan prediksi / Bandingkan empat model.
- Mode Upload audio WAV tetap tersedia. Pengujian gambar tidak berubah.
- Audio direkam sebagai PCM WAV mono 16-bit 16 kHz (mengikuti sampel WAV
  asli). Backend tetap menerapkan preprocessing masing-masing model.
- Memerlukan browser modern dengan AudioWorklet dan izin microphone.
  Gunakan localhost/127.0.0.1 atau HTTPS; fallback manual ke Upload jika
  tidak tersedia.

PERUBAHAN
- Tampilan dashboard, input, hasil prediksi, dan detail eksperimen dirapikan.
- Pratinjau gambar hanya untuk Cats and Dogs/Motif Batik; untuk Down Syndrome
  tidak ada pratinjau wajah dan konfirmasi sampel akademik tetap wajib.
- API asli predict, compare, health, datasets, models tetap digunakan.
- Preprocessing.py, inference.py, model_registry.py, experiment_reports.py
  dipertahankan byte-for-byte. Hanya registrasi router duplikat di main.py
  dibuang, tanpa mengubah fungsi endpoint.
- Tidak ada training ulang, perubahan bobot, atau hasil evaluasi baru.
- MLP learning curve tetap baseline, VGG Flora berbeda epoch checkpoint
  dan laporan, VGG Down Syndrome confusion matrix estimasi.

PENGUJIAN
- Sintaks JS/Python; DOM ID dan URL aset; simulasi UI/rekam, upload,
  perbandingan; encoder WAV dan audio worklet (simulasi), penolakan izin,
  cancel, file export, seluruh 223 berkas terindeks melalui API.
- API multipart asli diuji dengan inference stub, bukan model asli.
- Preprocessing CNN audio asli pada WAV hasil encoder lolos (160x160x3).
- Lingkungan ini tidak memiliki librosa, TensorFlow, bobot 16 model, atau
  browser/mikrofon fisik yang dapat dipakai untuk verifikasi visual/rekam
  langsung. Pengujian akhir pada komputer pengguna diperlukan.
