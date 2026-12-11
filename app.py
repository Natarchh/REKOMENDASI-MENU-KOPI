"""Aplikasi Rekomendasi Menu Kopi (Streamlit) memakai model MLP PyTorch (model/model_kopi.pth).

Tugas Besar Machine Learning, Part 3.
Jalankan: streamlit run app.py
"""
import os
import subprocess
import sys

import pandas as pd
import streamlit as st

from predictor import HARI, load, recommend, time_of_day

MODEL_PATH = "model/model_kopi.pth"
DATA_PATH = "data/Coffe_sales.csv"

NAMA_HARI = {"Mon": "Senin", "Tue": "Selasa", "Wed": "Rabu", "Thu": "Kamis", "Fri": "Jumat", "Sat": "Sabtu", "Sun": "Minggu"}
NAMA_BULAN = {"Jan": "Januari", "Feb": "Februari", "Mar": "Maret", "Apr": "April", "May": "Mei", "Jun": "Juni",
              "Jul": "Juli", "Aug": "Agustus", "Sep": "September", "Oct": "Oktober", "Nov": "November", "Dec": "Desember"}
URUT_BULAN = list(NAMA_BULAN)
NAMA_WAKTU = {"Morning": "Pagi (06-11)", "Afternoon": "Siang-sore (12-16)", "Night": "Malam (17-22)"}
DESKRIPSI = {
    "Americano": "Espresso dengan air panas. Kuat, ringan, tanpa susu.",
    "Americano with Milk": "Americano dengan tambahan susu. Lebih lembut.",
    "Cappuccino": "Espresso, susu panas, dan busa susu tebal.",
    "Cocoa": "Minuman cokelat tanpa kopi.",
    "Cortado": "Espresso seimbang dengan sedikit susu hangat.",
    "Espresso": "Kopi pekat dalam porsi kecil.",
    "Hot Chocolate": "Cokelat panas yang manis dan hangat.",
    "Latte": "Espresso dengan banyak susu dan busa tipis.",
}

st.set_page_config(page_title="Rekomendasi Menu Kopi", page_icon="☕", layout="centered")


def model_tersedia():
    return os.path.exists(MODEL_PATH)


@st.cache_resource
def get_model():
    return load(MODEL_PATH)


st.title("☕ Rekomendasi Menu Kopi")
st.caption("Tugas Besar Machine Learning · Part 3 · Reno Suryawinata")

# --- Jika model belum ada: beri penjelasan dan tawarkan melatih dari dataset ---
if not model_tersedia():
    st.error(f"File model `{MODEL_PATH}` tidak ditemukan.")
    if os.path.exists(DATA_PATH):
        st.info("Dataset tersedia. Klik tombol di bawah untuk melatih model (sekitar 1 menit).")
        if st.button("Latih model sekarang"):
            with st.spinner("Melatih model..."):
                hasil = subprocess.run([sys.executable, "train.py"], capture_output=True, text=True)
            if hasil.returncode == 0 and model_tersedia():
                st.success("Model selesai dilatih. Memuat ulang aplikasi...")
                st.rerun()
            else:
                st.code((hasil.stderr or hasil.stdout)[-1500:])
    else:
        st.info("Letakkan `model_kopi.pth` di folder `model/`, atau letakkan `Coffe_sales.csv` di folder `data/` "
                "lalu jalankan `python train.py`.")
    st.stop()

model, ck = get_model()
m = ck["metrics"]
tab_rek, tab_model = st.tabs(["Rekomendasi", "Tentang model"])

with tab_rek:
    st.write("Pilih waktu pemesanan. Model memperkirakan menu yang paling sering dipesan pada waktu itu.")
    with st.form("form"):
        c1, c2 = st.columns(2)
        jam = c1.slider("Jam pesan", 6, 22, 10, help="Jam operasional pada data: 06.00 sampai 22.00")
        hari_pilihan = ck["cats"]["Weekday"]
        urut_hari = [h for h in HARI if h in hari_pilihan]
        hari = c2.selectbox("Hari", urut_hari, index=urut_hari.index("Fri") if "Fri" in urut_hari else 0,
                            format_func=lambda x: NAMA_HARI.get(x, x))
        bulan_pilihan = [b for b in URUT_BULAN if b in ck["cats"]["Month_name"]]
        bulan = c1.selectbox("Bulan", bulan_pilihan, format_func=lambda x: NAMA_BULAN.get(x, x))
        c2.caption("Pembayaran: kartu. Semua data latih memakai kartu, jadi tidak ada pilihan lain.")
        kirim = st.form_submit_button("Rekomendasikan", width="stretch")

    if kirim:
        cash = ck["cats"]["cash_type"][0]
        semua = recommend(model, ck, jam, hari, bulan, cash, k=len(ck["classes"]))
        st.caption(f"Waktu: {NAMA_WAKTU[time_of_day(jam)]} · {NAMA_HARI[hari]} · {NAMA_BULAN[bulan]}")
        st.subheader("Tiga menu yang paling mungkin")
        for i, (nama, p) in enumerate(semua[:3], 1):
            st.write(f"**{i}. {nama}**")
            st.progress(min(1.0, p), text=f"{p * 100:.1f}%")
            st.caption(DESKRIPSI.get(nama, ""))
        with st.expander("Lihat peluang semua menu"):
            df = pd.DataFrame({"Menu": [n for n, _ in semua], "Peluang (%)": [round(p * 100, 1) for _, p in semua]})
            st.bar_chart(df.set_index("Menu"))
            st.dataframe(df, hide_index=True, width="stretch")
        if semua[0][1] < 0.35:
            st.info("Peluang menu teratas relatif kecil. Waktu pemesanan saja belum cukup menentukan satu menu, "
                    "jadi lihat ketiga rekomendasi sebagai pilihan yang sama-sama masuk akal.")

with tab_model:
    st.subheader("Seberapa bisa dipercaya model ini?")
    a, b, c = st.columns(3)
    a.metric("Akurasi data uji", f"{m['akurasi_uji']:.3f}", f"+{m['akurasi_uji'] - m['baseline']:.3f} vs tebakan",
             help="Selisih terhadap menebak menu yang paling sering dipesan")
    b.metric("Top-3 accuracy", f"{m['top3_akurasi']:.3f}", help="Menu yang benar masuk tiga rekomendasi teratas")
    c.metric("F1 macro", f"{m['f1_macro']:.3f}")
    st.write(f"Tebakan menu paling sering dipesan: **{m['baseline']:.3f}**. "
             f"Model terbaik tercapai pada epoch ke-{m['epoch_terbaik']}.")
    st.warning("Model hanya memakai waktu pemesanan. Data tidak berisi selera pelanggan, sehingga hasilnya adalah "
               "perkiraan pola penjualan, bukan prediksi selera pribadi. Menu yang benar sering masuk tiga teratas "
               "(sekitar dua dari tiga pesanan), tetapi jarang menjadi urutan pertama.")
    st.subheader("Cara kerja")
    st.markdown(
        "1. Input (jam, hari, bulan) diubah menjadi 25 fitur: one-hot untuk waktu/hari/bulan dan angka terstandar.\n"
        "2. MLP PyTorch (64 neuron, 32 neuron, dropout 0,3) menghitung skor untuk 8 menu.\n"
        "3. Softmax mengubah skor menjadi peluang. Tiga peluang tertinggi ditampilkan."
    )
    st.caption("Kolom harga tidak dipakai karena bocor (harga menentukan menu).")
