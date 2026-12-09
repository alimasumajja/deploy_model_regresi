# =====================================================================
# app.py - Aplikasi web prediksi dengan Streamlit (Tampilan Ditingkatkan)
# Jalankan dengan:  streamlit run app.py
# =====================================================================
import json
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Prediksi Regresi Linear",
    page_icon="📊",
    layout="centered",
)

# ------------------------- Gaya Kustom (CSS) -------------------------
st.markdown(
    """
    <style>
    /* Memperhalus jarak atas halaman */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    /* Kartu hasil prediksi utama */
    .result-card {
        background: linear-gradient(135deg, #f0fdf4 0%, #dcfce7 100%);
        border: 1px solid #86efac;
        border-left: 6px solid #16a34a;
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        margin: 1rem 0;
    }
    .result-label {
        color: #166534;
        font-size: 0.9rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.25rem;
    }
    .result-value {
        color: #14532d;
        font-size: 2.2rem;
        font-weight: 800;
        line-height: 1.2;
    }
    .result-unit {
        font-size: 1rem;
        font-weight: 500;
        color: #15803d;
    }
    /* Kartu metrik di sidebar */
    .sidebar-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.6rem;
    }
    .sidebar-card-title {
        font-size: 0.78rem;
        color: #64748b;
        margin-bottom: 0.1rem;
    }
    .sidebar-card-val {
        font-size: 1.15rem;
        font-weight: 700;
        color: #0f172a;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# @st.cache_resource membuat model dimuat sekali saja, bukan setiap kali
# pengguna menekan tombol.
@st.cache_resource
def muat_berkas():
    model = joblib.load("model_regresi.joblib")
    with open("metadata.json", encoding="utf-8") as f:
        meta = json.load(f)
    return model, meta


model, meta = muat_berkas()


def label(nama):
    """Nama kolom yang ramah dibaca; jatuh ke nama aslinya bila tak ada."""
    return meta.get("label_kolom", {}).get(nama, nama)


# ------------------------- Header Aplikasi ---------------------------
st.title(f"🛒 {meta['judul_aplikasi']}")
st.markdown(
    f"Aplikasi ini memperkirakan **{meta['label_target']}** "
    f"dalam satuan `{meta['satuan_target']}` menggunakan model **Regresi Linear** "
    "yang dilatih pada data publik Kaggle."
)
st.divider()

# ------------------------- Formulir Masukan --------------------------
with st.form("formulir_prediksi"):
    st.subheader("📝 Masukkan Data Transaksi")
    st.caption("Isi parameter transaksi di bawah ini, lalu tekan tombol hitung.")
    masukan = {}

    # Tata letak 2 kolom agar form lebih ringkas dan enak dilihat
    kolom_grid = st.columns(2)

    for idx, nama in enumerate(meta["kolom_numerik"]):
        batas = meta["rentang_numerik"][nama]
        with kolom_grid[idx % 2]:
            if batas.get("bulat"):
                masukan[nama] = st.number_input(
                    label=label(nama),
                    min_value=int(batas["min"]),
                    max_value=int(batas["max"]),
                    value=int(batas["median"]),
                    step=1,
                    help=f"Rentang valid: {int(batas['min'])} – {int(batas['max'])}",
                )
            else:
                masukan[nama] = st.number_input(
                    label=label(nama),
                    min_value=float(batas["min"]),
                    max_value=float(batas["max"]),
                    value=float(batas["median"]),
                    step=0.1,
                    format="%.2f",
                    help=f"Rentang valid: {batas['min']:.2f} – {batas['max']:.2f}",
                )

    if meta["kolom_kategorik"]:
        st.markdown("---")
        kolom_kat_grid = st.columns(2)
        for idx, nama in enumerate(meta["kolom_kategorik"]):
            with kolom_kat_grid[idx % 2]:
                masukan[nama] = st.selectbox(
                    label=label(nama),
                    options=meta["kategori_opsi"][nama],
                )

    st.markdown("")
    tombol = st.form_submit_button(
        "🔍 Hitung Prediksi",
        type="primary",
        use_container_width=True,
    )

# ------------------------- Proses Prediksi ---------------------------
if tombol:
    urutan = meta["kolom_numerik"] + meta["kolom_kategorik"]
    baris = pd.DataFrame([masukan])[urutan]

    hasil = float(model.predict(baris)[0])
    mae = meta["metrik_uji"]["mae"]

    # Regresi Linear tidak dibatasi: pada kombinasi masukan ekstrem ia dapat
    # menghasilkan nilai negatif, padahal target tidak mungkin negatif.
    if hasil < 0:
        st.warning(
            f"Model menghasilkan nilai negatif ({hasil:,.2f} "
            f"{meta['satuan_target']}). Regresi Linear tidak memiliki batas bawah, "
            "sehingga kombinasi masukan yang ekstrem dapat keluar dari rentang "
            "yang masuk akal. Perlakukan hasil ini sebagai 'mendekati nilai "
            "terendah', bukan sebagai angka yang sahih."
        )
    else:
        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-label">Perkiraan {meta['label_target']}</div>
                <div class="result-value">
                    {hasil:,.2f} <span class="result-unit">{meta['satuan_target']}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        # Indikator visual skala 0 - 10
        proporsi = min(max(hasil / 10.0, 0.0), 1.0)
        st.progress(proporsi, text=f"Visualisasi skor: {hasil:,.2f} dari 10,00")

    st.info(
        f"ℹ️ Rata-rata kesalahan model pada data uji adalah **±{mae:,.2f} "
        f"{meta['satuan_target']} (MAE)**. Angka di atas merupakan perkiraan "
        "statistik, bukan kepastian mutlak."
    )

    with st.expander("🔎 Lihat rincian data yang dikirim ke model"):
        st.dataframe(baris, use_container_width=True, hide_index=True)

# ------------------------- Informasi Model ---------------------------
with st.sidebar:
    st.header("📈 Tentang Model")
    st.caption("Evaluasi pada data uji (200 transaksi)")

    st.markdown(
        f"""
        <div class="sidebar-card">
            <div class="sidebar-card-title">R² (Koefisien Determinasi)</div>
            <div class="sidebar-card-val">{meta['metrik_uji']['r2']:.4f}</div>
        </div>
        <div class="sidebar-card">
            <div class="sidebar-card-title">MAE (Rata-rata Kesalahan)</div>
            <div class="sidebar-card-val">{meta['metrik_uji']['mae']:,.2f} <span style="font-size:0.8rem;font-weight:400;">poin</span></div>
        </div>
        <div class="sidebar-card">
            <div class="sidebar-card-title">RMSE</div>
            <div class="sidebar-card-val">{meta['metrik_uji']['rmse']:,.2f} <span style="font-size:0.8rem;font-weight:400;">poin</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()
    st.markdown(f"**🗓️ Tanggal latih:** {meta['tanggal_latih']}")
    st.markdown(f"**⚙️ Scikit-learn:** `{meta['versi_sklearn']}`")
    st.markdown(f"**📂 Dataset:** [Buka di Kaggle]({meta['sumber_dataset']})")