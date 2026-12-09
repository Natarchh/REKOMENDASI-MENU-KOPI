"""Aplikasi rekomendasi menu kopi (Streamlit) memakai model PyTorch model_kopi.pth."""
import streamlit as st
from predictor import load, recommend, HARI

st.set_page_config(page_title="Rekomendasi Menu Kopi", page_icon="☕", layout="centered")


@st.cache_resource
def get_model():
    return load()


model, ck = get_model()
st.title("☕ Rekomendasi Menu Kopi")
st.caption("Tugas Besar Machine Learning · Part 3 · Reno Suryawinata")

with st.form("form"):
    c1, c2 = st.columns(2)
    hour = c1.slider("Jam pesan", 6, 22, 10)
    weekday = c2.selectbox("Hari", ck["cats"]["Weekday"], index=ck["cats"]["Weekday"].index("Fri") if "Fri" in ck["cats"]["Weekday"] else 0)
    month = c1.selectbox("Bulan", ck["cats"]["Month_name"])
    cash = ck["cats"]["cash_type"][0]   # di data semua transaksi memakai kartu, jadi bukan pilihan pengguna
    c2.caption("Pembayaran: kartu. Semua data latih memakai kartu, jadi tidak ada pilihan lain.")
    go = st.form_submit_button("Rekomendasikan", use_container_width=True)

if go:
    st.subheader("Tiga menu yang paling mungkin")
    for i, (name, p) in enumerate(recommend(model, ck, hour, weekday, month, cash), 1):
        st.write(f"**{i}. {name}**")
        st.progress(min(1.0, p), text=f"{p*100:.1f}%")

m = ck["metrics"]
with st.expander("Seberapa bisa dipercaya model ini?"):
    st.write(f"- Akurasi data uji: **{m['akurasi_uji']:.3f}** (tebakan menu paling sering: {m['baseline']:.3f})")
    st.write(f"- Top-3 accuracy: **{m['top3_akurasi']:.3f}** (menu yang benar masuk 3 teratas)")
    st.warning("Model hanya memakai waktu dan jenis pembayaran. Data tidak berisi selera pelanggan, "
               "jadi hasilnya perkiraan pola penjualan, bukan prediksi selera pribadi.")
