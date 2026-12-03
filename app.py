import os
import warnings
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# ============================================================
# KONFIGURASI APLIKASI
# ============================================================
st.set_page_config(
    page_title="Prediksi Prestasi Akademik Mahasiswa",
    page_icon="🎓",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
LOGO_PATH = os.path.join(ASSETS_DIR, "logo_uksw.png")
print("BASE DIR:", BASE_DIR)
print("ASSETS DIR:", ASSETS_DIR)
print("ISI FOLDER ASSETS:", os.listdir(ASSETS_DIR))
print("LOGO PATH:", LOGO_PATH)
print("LOGO ADA:", os.path.exists(LOGO_PATH))

GRADE_MAP = {
    0: "Fail", 1: "DD", 2: "DC", 3: "CC",
    4: "CB", 5: "BB", 6: "BA", 7: "AA"
}

FEATURE_DESCRIPTIONS = {
    "1": "Usia mahasiswa",
    "2": "Jenis kelamin",
    "3": "Jenis sekolah menengah",
    "4": "Jenis beasiswa",
    "5": "Pekerjaan tambahan",
    "6": "Aktivitas seni atau olahraga",
    "7": "Status memiliki pasangan",
    "8": "Total pendapatan (jika tersedia)",
    "9": "Transportasi ke universitas",
    "10": "Jenis tempat tinggal",
    "11": "Pendidikan ibu",
    "12": "Pendidikan ayah",
    "13": "Jumlah saudara",
    "14": "Status orang tua",
    "15": "Pekerjaan ibu",
    "16": "Pekerjaan ayah",
    "17": "Jam belajar per minggu",
    "18": "Frekuensi membaca nonilmiah",
    "19": "Frekuensi membaca ilmiah",
    "20": "Kehadiran seminar",
    "21": "Pengaruh kegiatan terhadap keberhasilan",
    "22": "Kehadiran perkuliahan",
    "23": "Persiapan ujian tengah semester 1",
    "24": "Pola persiapan ujian tengah semester 2",
    "25": "Kebiasaan mencatat",
    "26": "Kebiasaan mendengarkan di kelas",
    "27": "Diskusi dalam pembelajaran",
    "28": "Penilaian metode flip classroom",
    "29": "IPK kumulatif semester sebelumnya",
    "COURSE ID": "Kode mata kuliah"
}

@st.cache_data
def load_csv(filename):
    path = os.path.join(DATA_DIR, filename)
    return pd.read_csv(path) if os.path.exists(path) else None

@st.cache_data
def load_dictionary():
    path = os.path.join(DATA_DIR, "data_dictionary.xlsx")
    return pd.read_excel(path) if os.path.exists(path) else None

@st.cache_resource
def load_model():
    path = os.path.join(DATA_DIR, "model_random_forest.pkl")
    if not os.path.exists(path):
        return None, "File model_random_forest.pkl tidak ditemukan di folder data."
    try:
        # Model disimpan dari scikit-learn 1.6.1.
        # Versi scikit-learn di requirements.txt dipatok agar kompatibel.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = joblib.load(path)
        return model, None
    except Exception as exc:
        return None, (
            "Model gagal dimuat. Pastikan versi scikit-learn sama dengan saat "
            "model disimpan (1.6.1). Detail: " + str(exc)
        )

raw_df = load_csv("data_asli.csv")
processed_df = load_csv("data_preprocessing.csv")
distribution_df = load_csv("distribusi_grade.csv")
evaluation_df = load_csv("hasil_evaluasi.csv")
confusion_df = load_csv("confusion_matrix.csv")
predictions_df = load_csv("hasil_prediksi.csv")
shap_global_df = load_csv("hasil_shap_global.csv")
shap_local_df = load_csv("shap_lokal.csv")
dictionary_df = load_dictionary()
model, model_error = load_model()

# Fitur model sesuai file preprocessing penelitian:
# kolom 1-29 dan COURSE ID. Kolom STUDENT ID dan 30 tidak digunakan.
if processed_df is not None:
    FEATURE_COLUMNS = [c for c in processed_df.columns if c != "GRADE"]
else:
    FEATURE_COLUMNS = [str(i) for i in range(1, 30)] + ["COURSE ID"]

def show_missing_files():
    st.error("Sebagian file penelitian belum ditemukan. Pastikan seluruh file berada di folder data.")
    st.code("data/data_asli.csv, data/data_preprocessing.csv, data/model_random_forest.pkl, dan file hasil lainnya")

def metric_value(name):
    if evaluation_df is None:
        return None
    row = evaluation_df.loc[evaluation_df["Metrik"] == name, "Nilai"]
    return float(row.iloc[0]) if len(row) else None

# ============================================================
# SIDEBAR DAN NAVIGASI
# ============================================================
st.sidebar.title("🎓 Menu Aplikasi")
menu = st.sidebar.radio(
    "Pilih halaman:",
    [
        "Home",
        "Dataset",
        "Exploration",
        "Modelling",
        "Evaluation",
        "Prediction",
        "Explainability (SHAP)",
        "Conclusion"
    ]
)
st.sidebar.divider()
st.sidebar.caption("Penelitian: Random Forest dan Explainable Machine Learning")
st.sidebar.caption("Sumber dataset: UCI Machine Learning Repository")

# ============================================================
# HOME
# ============================================================

# ============================================================
# HOME
# ============================================================
if menu == "Home":

    st.title("🎓 Aplikasi Prediksi Prestasi Akademik Mahasiswa")
    st.subheader(
        "Random Forest dengan Pendekatan Explainable Machine Learning"
    )

    st.divider()

       # IDENTITAS PENELITI
    col_logo, col_identitas = st.columns([1, 4])

    with col_logo:
        st.write("Lokasi logo:", LOGO_PATH)
        st.write("File logo ditemukan:", os.path.exists(LOGO_PATH))

        if os.path.exists(LOGO_PATH):
            st.image(LOGO_PATH, width=150)
        else:
            st.warning("Logo UKSW belum ditemukan.")

    with col_identitas:
        st.markdown("### IDENTITAS PENELITI")
        st.markdown("**Nama:** NONY ADRIANA BANSELE")
        st.markdown("**NIM:** 632026005")
        st.markdown("**Program Studi:** MAGISTER SAINS DATA")
        st.markdown("**Universitas:** UNIVERSITAS KRISTEN SATYA WACANA")
        st.markdown("**Salatiga**")
    st.divider()

    st.markdown("### Tentang Aplikasi")

    st.write(
        "Aplikasi ini merupakan implementasi hasil penelitian "
        "Pengembangan Model Prediksi Prestasi Akademik Mahasiswa "
        "Menggunakan Random Forest dengan Pendekatan Explainable "
        "Machine Learning."
    )

    st.write(
        "Aplikasi menyediakan fasilitas untuk menampilkan dataset, "
        "eksplorasi data, pemodelan Random Forest, evaluasi model, "
        "prediksi kategori GRADE, serta penjelasan model menggunakan SHAP."
    )

    st.divider()

    st.markdown("### Ringkasan Dataset")

    c1, c2, c3 = st.columns(3)

    if raw_df is not None:
        c1.metric("Jumlah observasi", f"{len(raw_df)}")
        c2.metric("Jumlah kolom data asli", f"{raw_df.shape[1]}")

    if distribution_df is not None:
        c3.metric("Kategori target", f"{distribution_df.shape[0]}")

    st.info(
        "Catatan: aplikasi ini menggunakan model dan hasil eksperimen "
        "yang telah dihasilkan di Google Colab. Prediksi merupakan "
        "keluaran model penelitian, bukan keputusan akademik resmi."
    )

    st.markdown(
        "**Alur penggunaan:** Dataset → Exploration → Modelling → "
        "Evaluation → Prediction → Explainability."
    )


# ============================================================
# DATASET
# ============================================================
elif menu == "Dataset":
    st.title("📁 Dataset Penelitian")
    if raw_df is None or processed_df is None:
        show_missing_files()
    else:
        tab1, tab2, tab3 = st.tabs(["Data Asli", "Data Preprocessing", "Data Dictionary"])
        with tab1:
            st.write(f"Ukuran data: **{raw_df.shape[0]} baris × {raw_df.shape[1]} kolom**")
            st.dataframe(raw_df, use_container_width=True)
            st.download_button(
                "Unduh data asli (CSV)",
                raw_df.to_csv(index=False).encode("utf-8"),
                "data_asli.csv",
                "text/csv"
            )
        with tab2:
            st.write(f"Ukuran data: **{processed_df.shape[0]} baris × {processed_df.shape[1]} kolom**")
            st.caption("STUDENT ID dan fitur 30 tidak disertakan pada data yang digunakan model utama.")
            st.dataframe(processed_df, use_container_width=True)
            st.download_button(
                "Unduh data preprocessing (CSV)",
                processed_df.to_csv(index=False).encode("utf-8"),
                "data_preprocessing.csv",
                "text/csv"
            )
        with tab3:
            if dictionary_df is not None:
                st.dataframe(dictionary_df, use_container_width=True)
                st.download_button(
                    "Unduh data dictionary (Excel)",
                    open(os.path.join(DATA_DIR, "data_dictionary.xlsx"), "rb").read(),
                    "data_dictionary.xlsx"
                )
            else:
                st.warning("File data_dictionary.xlsx belum ditemukan.")

# ============================================================
# EXPLORATION
# ============================================================
elif menu == "Exploration":
    st.title("📊 Eksplorasi Data")
    if raw_df is None or distribution_df is None:
        show_missing_files()
    else:
        st.subheader("Ringkasan dataset")
        a, b, c = st.columns(3)
        a.metric("Jumlah mahasiswa", len(raw_df))
        b.metric("Jumlah fitur asli", raw_df.shape[1] - 2)
        b.metric("Data kosong", int(raw_df.isna().sum().sum()))
        c.metric("Data duplikat", int(raw_df.duplicated().sum()))

        st.subheader("Distribusi kategori GRADE")
        chart_df = distribution_df.set_index("Kategori")["Jumlah Mahasiswa"]
        st.bar_chart(chart_df)
        st.dataframe(distribution_df, use_container_width=True)

        st.subheader("Statistik ringkas")
        st.dataframe(raw_df.describe(include="all").transpose(), use_container_width=True)

# ============================================================
# MODELLING
# ============================================================
elif menu == "Modelling":
    st.title("🌳 Model Random Forest")
    st.write(
        "Model yang digunakan adalah Random Forest Classifier untuk memprediksi "
        "kategori nilai akhir mahasiswa (GRADE)."
    )
    st.markdown("""
    **Konfigurasi terbaik dari proses GridSearchCV:**
    - `n_estimators = 300`
    - `max_depth = 5`
    - `min_samples_split = 2`
    - `min_samples_leaf = 1`
    - Seleksi model menggunakan F1 Macro pada cross-validation.
    """)
    st.metric("Best CV F1 Macro", "25,27%")
    st.caption(
        "Nilai tersebut merupakan skor rata-rata cross-validation yang tercatat "
        "dari eksperimen Google Colab, bukan skor test."
    )
    if model is not None:
        st.success("File model Random Forest berhasil dimuat.")
    else:
        st.error(model_error or "Model belum dapat dimuat.")

# ============================================================
# EVALUATION
# ============================================================
elif menu == "Evaluation":
    st.title("📈 Evaluasi Model")
    if evaluation_df is None:
        show_missing_files()
    else:
        cols = st.columns(4)
        metric_names = ["Accuracy", "Precision Macro", "Recall Macro", "F1 Macro"]
        for col, name in zip(cols, metric_names):
            val = metric_value(name)
            col.metric(name, f"{val:.2%}" if val is not None else "-")

        st.subheader("Seluruh metrik evaluasi")
        display_eval = evaluation_df.copy()
        display_eval["Nilai"] = display_eval["Nilai"].map(lambda x: f"{x:.4f} ({x:.2%})")
        st.dataframe(display_eval, use_container_width=True)

        st.subheader("Confusion Matrix")
        if confusion_df is not None:
            cm = confusion_df.copy()
            if cm.columns[0].startswith("Unnamed"):
                cm = cm.set_index(cm.columns[0])
            else:
                cm = cm.set_index(cm.columns[0])
            st.dataframe(cm, use_container_width=True)
            fig, ax = plt.subplots(figsize=(8, 5))
            im = ax.imshow(cm.values, interpolation="nearest")
            ax.set_xticks(range(len(cm.columns)), labels=cm.columns, rotation=45)
            ax.set_yticks(range(len(cm.index)), labels=cm.index)
            ax.set_xlabel("Prediksi")
            ax.set_ylabel("Aktual")
            ax.set_title("Confusion Matrix")
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    ax.text(j, i, str(cm.iloc[i, j]), ha="center", va="center")
            fig.colorbar(im, ax=ax)
            st.pyplot(fig)
            plt.close(fig)

        st.warning(
            "Hasil evaluasi menunjukkan performa model masih terbatas. "
            "Nilai accuracy pada data uji adalah sekitar 41,38%, sehingga prediksi "
            "perlu dipakai sebagai informasi pendukung, bukan keputusan tunggal."
        )

# ============================================================
# PREDICTION
# ============================================================
elif menu == "Prediction":
    st.title("🔮 Prediksi Prestasi Akademik Mahasiswa")
    st.write(
        "Masukkan nilai kategori fitur sesuai pengkodean dataset UCI. "
        "Pilihan yang tersedia diambil dari nilai yang benar-benar muncul pada dataset."
    )

    if model is None:
        st.error(model_error or "Model belum tersedia.")
    elif processed_df is None:
        show_missing_files()
    else:
        with st.form("prediction_form"):
            st.subheader("Input karakteristik mahasiswa")
            st.caption("Kode kategori ditampilkan sesuai data asli; arti setiap variabel dapat dilihat pada menu Dataset → Data Dictionary.")
            input_values = {}
            left, right = st.columns(2)
            for idx, feature in enumerate(FEATURE_COLUMNS):
                target_col = left if idx % 2 == 0 else right
                values = sorted(pd.to_numeric(processed_df[feature], errors="coerce").dropna().unique().tolist())
                if not values:
                    values = [0]
                label = f"{feature} — {FEATURE_DESCRIPTIONS.get(str(feature), 'Kode fitur')}"
                default_value = int(processed_df[feature].mode().iloc[0])
                with target_col:
                    input_values[feature] = st.selectbox(
                        label,
                        options=[int(v) for v in values],
                        index=([int(v) for v in values].index(default_value)
                               if default_value in [int(v) for v in values] else 0),
                        key=f"feature_{feature}"
                    )
            submitted = st.form_submit_button("Proses Prediksi", type="primary")

        if submitted:
            try:
                input_df = pd.DataFrame([input_values], columns=FEATURE_COLUMNS)
                # Menyamakan tipe data dengan data preprocessing.
                for col in FEATURE_COLUMNS:
                    input_df[col] = pd.to_numeric(input_df[col])
                prediction = int(model.predict(input_df)[0])
                category = GRADE_MAP.get(prediction, f"Kelas {prediction}")
                st.success(f"Prediksi kategori GRADE: **{category}** (kode {prediction})")
                st.info(
                    "Hasil ini adalah prediksi model berdasarkan pola data pelatihan. "
                    "Hasil tidak menjamin nilai akhir mahasiswa yang sebenarnya."
                )
                st.dataframe(input_df, use_container_width=True)
            except Exception as exc:
                st.error(
                    "Prediksi belum berhasil. Periksa kesesuaian versi library dan "
                    "struktur fitur model. Detail teknis: " + str(exc)
                )

# ============================================================
# EXPLAINABILITY / SHAP
# ============================================================
elif menu == "Explainability (SHAP)":
    st.title("🔍 Explainable Machine Learning dengan SHAP")
    st.write(
        "Halaman ini menampilkan hasil SHAP yang sudah dihitung pada eksperimen "
        "Google Colab. SHAP membantu menjelaskan kontribusi fitur terhadap keluaran model."
    )
    tab1, tab2 = st.tabs(["SHAP Global", "SHAP Lokal"])
    with tab1:
        st.subheader("Faktor dengan kontribusi rata-rata terbesar")
        if shap_global_df is not None:
            st.dataframe(shap_global_df.head(20), use_container_width=True)
            top = shap_global_df.head(15).sort_values("Mean Absolute SHAP")
            fig, ax = plt.subplots(figsize=(9, 6))
            ax.barh(top["Fitur"], top["Mean Absolute SHAP"])
            ax.set_xlabel("Mean Absolute SHAP")
            ax.set_ylabel("Fitur hasil encoding")
            ax.set_title("Top 15 Feature Importance berdasarkan SHAP")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
    with tab2:
        st.subheader("Contoh penjelasan satu observasi uji")
        if shap_local_df is not None:
            st.caption(
                "Contoh lokal ini berasal dari observasi uji yang tersimpan pada hasil penelitian, "
                "bukan SHAP dinamis untuk setiap input baru."
            )
            st.dataframe(shap_local_df.head(20), use_container_width=True)
            top_local = shap_local_df.head(15).sort_values("Absolut SHAP")
            fig, ax = plt.subplots(figsize=(9, 6))
            ax.barh(top_local["Fitur"], top_local["Nilai SHAP"])
            ax.axvline(0, linewidth=1)
            ax.set_xlabel("Nilai SHAP (arah kontribusi)")
            ax.set_title("Kontribusi SHAP pada contoh observasi")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

# ============================================================
# CONCLUSION
# ============================================================
elif menu == "Conclusion":
    st.title("📝 Kesimpulan Penelitian")
    st.write(
        "Model Random Forest telah dibangun untuk mengklasifikasikan prestasi akademik "
        "mahasiswa ke dalam delapan kategori GRADE. Evaluasi pada data uji menghasilkan "
        "accuracy sekitar 41,38% dan F1 Macro sekitar 39,44%."
    )
    st.write(
        "Hasil tersebut menunjukkan bahwa model sudah dapat digunakan sebagai prototipe "
        "prediksi, tetapi kinerjanya masih perlu ditingkatkan. Jumlah data yang relatif "
        "kecil dan distribusi kelas yang tidak seimbang menjadi hal yang perlu "
        "dipertimbangkan dalam pengembangan berikutnya."
    )
    st.write(
        "Penjelasan SHAP memberikan gambaran fitur yang berkontribusi terhadap prediksi "
        "model. Kontribusi SHAP merupakan penjelasan perilaku model, bukan bukti bahwa "
        "suatu fitur menyebabkan perubahan prestasi akademik."
    )
    st.warning(
        "Aplikasi ini merupakan alat bantu analisis penelitian. Keputusan akademik "
        "tetap harus mempertimbangkan penilaian dosen dan konteks mahasiswa."
    )
