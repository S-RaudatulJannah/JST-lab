JST Lab — arsip hasil eksperimen

Ekstrak seluruh isi ZIP langsung ke folder experiments.
manifest.json: indeks berkas dan provenance untuk antarmuka website.
summary_metrics.csv: rekap 16 model.

- Accuracy, precision_macro, recall_macro, f1_macro pada skala 0–1.
- Skor evaluasi test set tidak sama dengan confidence satu prediksi.
- Pembagian dan jumlah sampel uji antar model dapat berbeda; jangan menyimpulkan ranking arsitektur yang adil tanpa evaluasi pada test set identik.
- Eksperimen hyperparameter dan ablation yang tersimpan adalah hasil validasi, bukan hasil test final.
- Dataset Down Syndrome hanya untuk evaluasi akademik agregat, bukan diagnosis.

Catatan khusus:
mlp/flora: Learning curves yang disertakan adalah baseline, bukan kurva model final. Tabel diambil dari tampilan output notebook yang tersimpan; jika output terpotong, bagian hilang tidak direkonstruksi.
mlp/cats_dogs: Learning curves yang disertakan adalah baseline, bukan kurva model final. Tabel diambil dari tampilan output notebook yang tersimpan; jika output terpotong, bagian hilang tidak direkonstruksi.
mlp/down_syndrome: Learning curves yang disertakan adalah baseline, bukan kurva model final. Tabel diambil dari tampilan output notebook yang tersimpan; jika output terpotong, bagian hilang tidak direkonstruksi.
mlp/batik: Learning curves yang disertakan adalah baseline, bukan kurva model final. Tabel diambil dari tampilan output notebook yang tersimpan; jika output terpotong, bagian hilang tidak direkonstruksi.
vgg16/flora: README integrasi: evaluasi dilaporkan pada epoch 30, checkpoint .h5 pada epoch 26; metrik tidak diverifikasi ulang pada checkpoint deployment.
vgg16/down_syndrome: Confusion matrix pada sumber dinyatakan estimasi; jangan dipresentasikan sebagai hasil hitung aktual.

Tidak ada file bobot model atau dataset mentah. Tidak ada training ulang.
