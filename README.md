# Rekomendasi Menu Kopi (Tugas Besar Machine Learning, Part 3)

Aplikasi web (Streamlit) yang memakai model MLP PyTorch (`model/model_kopi.pth`) untuk merekomendasikan
tiga menu kopi berdasarkan jam, hari, bulan, dan jenis pembayaran. Lanjutan dari Part 2 (Coffee Sales Dataset, Kaggle).

## Jalankan
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Struktur
| File | Fungsi |
|---|---|
| `app.py` | Antarmuka pengguna (Streamlit) |
| `predictor.py` | Memuat `.pth`, preprocessing input, rekomendasi Top-3 |
| `mlp.py` | Arsitektur MLP (64, 32, dropout 0,3) |
| `train.py` | Melatih model dan menyimpan `model/model_kopi.pth` |
| `notebook/Part3_train_model_colab.ipynb` | Versi Google Colab untuk melatih dan mengunduh `.pth` |
| `model/model_kopi.pth` | Bobot model + encoder + metrik |
| `data/Coffe_sales.csv` | Dataset Coffee Sales (Kaggle, CC0) |

## Hasil model (data uji 20%, 710 baris)
- Akurasi 0,269 (tebakan menu terbanyak: 0,228)
- Top-3 accuracy 0,658
- F1 macro 0,169

## Catatan
Data hanya berisi waktu dan harga transaksi, tanpa selera pelanggan. Hasil adalah pola penjualan, bukan prediksi selera individu.
Kolom harga (`money`) sengaja tidak dipakai karena bocor (harga menentukan menu).
Semua transaksi di data memakai kartu, jadi jenis pembayaran tidak memengaruhi hasil dan tidak ditampilkan sebagai pilihan.
