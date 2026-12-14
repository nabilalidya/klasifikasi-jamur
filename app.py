import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

st.set_page_config(
    page_title="MycoGuard - Klasifikasi Keamanan Jamur",
    page_icon="🍄",
    layout="wide"
)

CSS_STYLE = """
<style>
.stApp {
    background: linear-gradient(165deg, #EFF6FF 0%, #DBEAFE 55%, #BFDBFE 100%);
    color: #0B192C;
}
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #091526 0%, #172E4D 100%);
    border-right: 2px solid #38BDF8;
}
section[data-testid="stSidebar"] * {
    color: #E0F2FE !important;
}
section[data-testid="stSidebar"] div.stButton > button {
    background: rgba(56, 189, 248, 0.18) !important;
    border: 1px solid #38BDF8 !important;
    color: #FFFFFF !important;
    border-radius: 10px !important;
    width: 100%;
}
.hero-box {
    background: linear-gradient(135deg, #091526 0%, #172E4D 60%, #1D4ED8 100%);
    padding: 2rem 2.2rem;
    border-radius: 18px;
    border: 1.5px solid #7DD3FC;
    box-shadow: 0 12px 28px rgba(9, 21, 38, 0.22);
    margin-bottom: 1.2rem;
    color: #FFFFFF;
}
.badge-top {
    background-color: rgba(186, 230, 253, 0.18);
    color: #7DD3FC;
    padding: 4px 14px;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 700;
    border: 1px solid #38BDF8;
    display: inline-block;
    margin-bottom: 0.7rem;
}
.pill-row {
    margin-top: 1rem;
}
.pill-item {
    background-color: rgba(224, 242, 254, 0.15);
    color: #E0F2FE;
    padding: 5px 13px;
    border-radius: 999px;
    font-size: 0.8rem;
    border: 1px solid rgba(125, 211, 252, 0.45);
    margin-right: 8px;
    display: inline-block;
}
.disclaimer-card {
    background: linear-gradient(90deg, #DBEAFE 0%, #E0F2FE 100%);
    border: 1.5px solid #1D4ED8;
    border-left: 6px solid #091526;
    padding: 0.9rem 1.2rem;
    border-radius: 12px;
    color: #091526;
    font-size: 0.88rem;
    margin-bottom: 1.2rem;
}
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: linear-gradient(180deg, rgba(239, 246, 255, 0.9) 0%, rgba(219, 234, 254, 0.85) 100%);
    border: 1.5px solid #1E3A8A;
    border-radius: 16px;
    padding: 1.2rem;
}
.step-banner {
    background: linear-gradient(90deg, #091526 0%, #1E3A8A 100%);
    color: #E0F2FE;
    padding: 0.65rem 1.1rem;
    border-radius: 10px;
    font-weight: 700;
    margin-bottom: 1rem;
    border-left: 5px solid #38BDF8;
}
div.stButton > button {
    background: linear-gradient(90deg, #091526 0%, #1D4ED8 100%);
    color: #FFFFFF;
    font-weight: 700;
    border-radius: 10px;
    border: 1px solid #7DD3FC;
    padding: 0.6rem 1.4rem;
}
</style>
"""
st.markdown(CSS_STYLE, unsafe_allow_html=True)

MAPPING = {
    "cap-shape": {
        "Cembung (Convex - x)": "x", "Lonceng (Bell - b)": "b", "Datar (Flat - f)": "f",
        "Berbenjol (Knobbed - k)": "k", "Cekung (Sunken - s)": "s", "Kerucut (Conical - c)": "c"
    },
    "cap-surface": {
        "Halus (Smooth - s)": "s", "Bersisik (Scaly - y)": "y",
        "Berserat (Fibrous - f)": "f", "Beralur (Grooves - g)": "g"
    },
    "cap-color": {
        "Cokelat (Brown - n)": "n", "Kuning (Yellow - y)": "y", "Putih (White - w)": "w",
        "Abu-abu (Gray - g)": "g", "Merah (Red - e)": "e", "Merah Muda (Pink - p)": "p",
        "Kuning Kecokelatan (Buff - b)": "b", "Ungu (Purple - u)": "u",
        "Kayu Manis (Cinnamon - c)": "c", "Hijau (Green - r)": "r"
    },
    "bruises": {
        "Ada Memar (Ya - t)": "t", "Tidak Ada Memar (Tidak - f)": "f"
    },
    "odor": {
        "Tidak Berbau (None - n)": "n", "Bau Busuk (Foul - f)": "f", "Bau Amis (Fishy - y)": "y",
        "Bau Pedas/Menyengat (Spicy - s)": "s", "Bau Kacang Almond (Almond - a)": "a",
        "Bau Adas Manis (Anise - l)": "l", "Bau Tajam/Menyengat (Pungent - p)": "p",
        "Bau Kreosot/Asap (Creosote - c)": "c", "Bau Apek (Musty - m)": "m"
    },
    "gill-attachment": {
        "Bebas (Free - f)": "f", "Menempel (Attached - a)": "a"
    },
    "gill-spacing": {
        "Rapat (Close - c)": "c", "Renggang (Crowded - w)": "w"
    },
    "gill-size": {
        "Lebar (Broad - b)": "b", "Sempit (Narrow - n)": "n"
    },
    "gill-color": {
        "Hitam (Black - k)": "k", "Cokelat (Brown - n)": "n", "Putih (White - w)": "w",
        "Merah Muda (Pink - p)": "p", "Kuning Kecokelatan (Buff - b)": "b",
        "Abu-abu (Gray - g)": "g", "Cokelat Tua (Chocolate - h)": "h",
        "Ungu (Purple - u)": "u", "Merah (Red - e)": "e",
        "Kuning (Yellow - y)": "y", "Oranye (Orange - o)": "o", "Hijau (Green - r)": "r"
    },
    "stalk-shape": {
        "Menyempit ke Bawah (Tapering - t)": "t", "Membesar ke Bawah (Enlarging - e)": "e"
    },
    "stalk-root": {
        "Membulat/Umbi (Bulbous - b)": "b", "Sama Rata (Equal - e)": "e",
        "Gada (Club - c)": "c", "Berakar (Rooted - r)": "r"
    },
    "stalk-surface-above-ring": {
        "Halus (Smooth - s)": "s", "Seperti Sutra (Silky - k)": "k",
        "Berserat (Fibrous - f)": "f", "Bersisik (Scaly - y)": "y"
    },
    "stalk-surface-below-ring": {
        "Halus (Smooth - s)": "s", "Seperti Sutra (Silky - k)": "k",
        "Berserat (Fibrous - f)": "f", "Bersisik (Scaly - y)": "y"
    },
    "stalk-color-above-ring": {
        "Putih (White - w)": "w", "Merah Muda (Pink - p)": "p", "Abu-abu (Gray - g)": "g",
        "Cokelat (Brown - n)": "n", "Kuning Kecokelatan (Buff - b)": "b", "Oranye (Orange - o)": "o",
        "Merah (Red - e)": "e", "Kayu Manis (Cinnamon - c)": "c", "Kuning (Yellow - y)": "y"
    },
    "stalk-color-below-ring": {
        "Putih (White - w)": "w", "Merah Muda (Pink - p)": "p", "Abu-abu (Gray - g)": "g",
        "Cokelat (Brown - n)": "n", "Kuning Kecokelatan (Buff - b)": "b", "Oranye (Orange - o)": "o",
        "Merah (Red - e)": "e", "Kayu Manis (Cinnamon - c)": "c", "Kuning (Yellow - y)": "y"
    },
    "veil-color": {
        "Putih (White - w)": "w", "Cokelat (Brown - n)": "n",
        "Oranye (Orange - o)": "o", "Kuning (Yellow - y)": "y"
    },
    "ring-number": {
        "Satu (One - o)": "o", "Dua (Two - t)": "t", "Tidak Ada (None - n)": "n"
    },
    "ring-type": {
        "Menggantung (Pendant - p)": "p", "Menghilang (Evanescent - e)": "e",
        "Besar (Large - l)": "l", "Melebar (Flaring - f)": "f", "Tidak Ada (None - n)": "n"
    },
    "spore-print-color": {
        "Cokelat (Brown - n)": "n", "Hitam (Black - k)": "k", "Putih (White - w)": "w",
        "Cokelat Tua (Chocolate - h)": "h", "Hijau (Green - r)": "r", "Ungu (Purple - u)": "u",
        "Oranye (Orange - o)": "o", "Kuning (Yellow - y)": "y", "Kuning Kecokelatan (Buff - b)": "b"
    },
    "population": {
        "Beberapa/Berkelompok (Several - v)": "v", "Soliter/Sendiri (Solitary - y)": "y",
        "Tersebar (Scattered - s)": "s", "Banyak (Numerous - n)": "n",
        "Melimpah (Abundant - a)": "a", "Berkoloni (Clustered - c)": "c"
    },
    "habitat": {
        "Hutan (Woods - d)": "d", "Rerumputan (Grasses - g)": "g", "Jalur Setapak (Paths - p)": "p",
        "Dedaunan (Leaves - l)": "l", "Perkotaan (Urban - u)": "u",
        "Padang Rumput (Meadows - m)": "m", "Limbah/Sampah (Waste - w)": "w"
    }
}

@st.cache_resource
def load_and_train(model_name):
    df = pd.read_csv("mushrooms.csv")
    df['stalk-root'] = df['stalk-root'].replace('?', np.nan)
    df['stalk-root'] = df['stalk-root'].fillna(df['stalk-root'].mode()[0])
    df_clean = df.drop(columns=['veil-type'])

    X = df_clean.drop(columns=['class'])
    y = df_clean['class']

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    X_encoded = pd.get_dummies(X, drop_first=False, dtype=int)

    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    if model_name == "Random Forest":
        clf = RandomForestClassifier(n_estimators=100, random_state=42)
    else:
        clf = DecisionTreeClassifier(random_state=42)

    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred)
    }
    return clf, X_encoded.columns, metrics

if "step" not in st.session_state:
    st.session_state.step = 1
if "analyzed" not in st.session_state:
    st.session_state.analyzed = False
if "answers" not in st.session_state:
    st.session_state.answers = {k: list(v.keys())[0] for k, v in MAPPING.items()}

with st.sidebar:
    st.markdown("## ⚙️ Pengaturan")
    st.image(
        "https://upload.wikimedia.org/wikipedia/commons/thumb/3/32/Amanita_muscaria_3_vliegenzwammen_op_rij.jpg/640px-Amanita_muscaria_3_vliegenzwammen_op_rij.jpg",
        caption="Contoh Morfologi Jamur Liar",
        use_container_width=True
    )
    selected_model = st.radio(
        "Model yang digunakan",
        ["Random Forest", "Decision Tree (Pembanding)"]
    )
    if st.button("↺ Kembali ke langkah awal"):
        st.session_state.step = 1
        st.session_state.analyzed = False
        st.rerun()

    st.markdown("---")
    st.caption(
        "Model dilatih ulang dari dataset UCI Mushroom (8.124 sampel) saat aplikasi dibuka, "
        "dengan langkah yang sama seperti pada notebook (cleaning, one-hot encoding, split 80:20)."
    )
    st.caption("Disusun oleh: **Nabila Lidya Ananda (2455301132)** • 3 TI E")

model, feature_columns, metrics = load_and_train(selected_model)

HERO_HTML = """
<div class="hero-box">
    <div class="badge-top">🍄 Klasifikasi Keamanan Konsumsi Jamur</div>
    <h1 style="margin:0; font-size:2.1rem; font-weight:800;">MycoGuard: Deteksi Aman atau Beracun</h1>
    <p style="margin:0.4rem 0 0 0; color:#E0F2FE; font-size:1rem;">
        Gambaran pola keamanan konsumsi jamur berdasarkan 21 ciri fisik morfologi menggunakan algoritma Machine Learning.
    </p>
    <div class="pill-row">
        <span class="pill-item">3 langkah mudah</span>
        <span class="pill-item">Data UCI Mushroom (8.124)</span>
        <span class="pill-item">Random Forest Classifier</span>
    </div>
</div>
<div class="disclaimer-card">
    ℹ️ <b>Catatan Akademik:</b> Hasil analisis hanya untuk pembelajaran mata kuliah Machine Learning, bukan verifikasi ahli mikologi atau saran medis lapangan.
</div>
"""
st.markdown(HERO_HTML, unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs([
    "🍄 Isi parameter jamur",
    "📊 Hasil dan evaluasi",
    "📖 Tentang aplikasi"
])

with tab1:
    step = st.session_state.step
    st.progress(step / 3)

    if step == 1:
        st.markdown('<div class="step-banner">Langkah 1 dari 3 • Ciri Tudung, Aroma & Habitat</div>', unsafe_allow_html=True)
        with st.container(border=True):
            c1, c2 = st.columns(2)
            step1_fields = [
                ("odor", "Aroma / Bau Jamur (Odor)"),
                ("cap-shape", "Bentuk Tudung (Cap Shape)"),
                ("cap-surface", "Permukaan Tudung (Cap Surface)"),
                ("cap-color", "Warna Tudung (Cap Color)"),
                ("bruises", "Memar pada Tubuh (Bruises)"),
                ("spore-print-color", "Warna Jejak Spora (Spore Print)"),
                ("habitat", "Habitat Tumbuh (Habitat)")
            ]
            for idx, (feat, label) in enumerate(step1_fields):
                target_col = c1 if idx < 4 else c2
                with target_col:
                    opts = list(MAPPING[feat].keys())
                    curr = st.session_state.answers[feat]
                    st.session_state.answers[feat] = st.selectbox(label, opts, index=opts.index(curr), key=f"in_{feat}")

        if st.button("Lanjut ke Langkah 2 ➔", key="next1"):
            st.session_state.step = 2
            st.rerun()

    elif step == 2:
        st.markdown('<div class="step-banner">Langkah 2 dari 3 • Ciri Insang, Populasi & Selubung</div>', unsafe_allow_html=True)
        with st.container(border=True):
            c1, c2 = st.columns(2)
            step2_fields = [
                ("gill-color", "Warna Insang (Gill Color)"),
                ("gill-size", "Ukuran Insang (Gill Size)"),
                ("gill-spacing", "Jarak Antar-Insang (Gill Spacing)"),
                ("gill-attachment", "Perlekatan Insang (Gill Attachment)"),
                ("population", "Pola Populasi (Population)"),
                ("veil-color", "Warna Selubung (Veil Color)"),
                ("ring-number", "Jumlah Cincin (Ring Number)")
            ]
            for idx, (feat, label) in enumerate(step2_fields):
                target_col = c1 if idx < 4 else c2
                with target_col:
                    opts = list(MAPPING[feat].keys())
                    curr = st.session_state.answers[feat]
                    st.session_state.answers[feat] = st.selectbox(label, opts, index=opts.index(curr), key=f"in_{feat}")

        col_prev, col_next = st.columns(2)
        with col_prev:
            if st.button("⬅ Kembali ke Langkah 1", key="prev2"):
                st.session_state.step = 1
                st.rerun()
        with col_next:
            if st.button("Lanjut ke Langkah 3 ➔", key="next2"):
                st.session_state.step = 3
                st.rerun()

    elif step == 3:
        st.markdown('<div class="step-banner">Langkah 3 dari 3 • Ciri Batang & Tipe Cincin</div>', unsafe_allow_html=True)
        with st.container(border=True):
            c1, c2 = st.columns(2)
            step3_fields = [
                ("stalk-shape", "Bentuk Batang (Stalk Shape)"),
                ("stalk-root", "Bentuk Akar Batang (Stalk Root)"),
                ("stalk-surface-above-ring", "Permukaan Batang Atas Cincin"),
                ("stalk-surface-below-ring", "Permukaan Batang Bawah Cincin"),
                ("stalk-color-above-ring", "Warna Batang Atas Cincin"),
                ("stalk-color-below-ring", "Warna Batang Bawah Cincin"),
                ("ring-type", "Tipe Cincin (Ring Type)")
            ]
            for idx, (feat, label) in enumerate(step3_fields):
                target_col = c1 if idx < 4 else c2
                with target_col:
                    opts = list(MAPPING[feat].keys())
                    curr = st.session_state.answers[feat]
                    st.session_state.answers[feat] = st.selectbox(label, opts, index=opts.index(curr), key=f"in_{feat}")

        col_prev3, col_done = st.columns(2)
        with col_prev3:
            if st.button("⬅ Kembali ke Langkah 2", key="prev3"):
                st.session_state.step = 2
                st.rerun()
        with col_done:
            if st.button("🔍 Analisis Keamanan Jamur", key="analyze_btn"):
                st.session_state.analyzed = True
                st.success("✅ Analisis selesai! Silakan klik tab **📊 Hasil dan evaluasi** di atas untuk melihat hasil prediksi.")

with tab2:
    user_codes = {k: MAPPING[k][v] for k, v in st.session_state.answers.items()}
    input_df = pd.DataFrame([user_codes])
    input_encoded = pd.get_dummies(input_df, dtype=int).reindex(columns=feature_columns, fill_value=0)

    pred = model.predict(input_encoded)[0]
    proba = model.predict_proba(input_encoded)[0]

    r1, r2 = st.columns([1.4, 1])
    with r1:
        with st.container(border=True):
            st.markdown(f"#### Hasil Prediksi ({selected_model})")
            if pred == 0:
                st.success("✅ **AMAN DIKONSUMSI (EDIBLE)**")
                st.metric("Probabilitas Aman Dikonsumsi", f"{proba[0]*100:.1f}%")
                st.write("Berdasarkan kombinasi 21 ciri morfologi yang Anda pilih, model memprediksi jamur ini tergolong aman dikonsumsi.")
            else:
                st.error("⚠️ **BERACUN / BERBAHAYA (POISONOUS)**")
                st.metric("Probabilitas Beracun", f"{proba[1]*100:.1f}%")
                st.write("Berdasarkan kombinasi 21 ciri morfologi yang Anda pilih, model mendeteksi indikasi kuat bahwa jamur ini beracun dan tidak aman dikonsumsi.")

    with r2:
        with st.container(border=True):
            st.markdown("#### Evaluasi Model (Data Uji)")
            m1, m2 = st.columns(2)
            m1.metric("Accuracy", f"{metrics['accuracy']*100:.2f}%")
            m2.metric("Precision", f"{metrics['precision']*100:.2f}%")
            m1.metric("Recall", f"{metrics['recall']*100:.2f}%")
            m2.metric("F1-Score", f"{metrics['f1']*100:.2f}%")

with tab3:
    t_col1, t_col2 = st.columns([1.5, 1])
    with t_col1:
        with st.container(border=True):
            st.markdown("#### 📖 Tentang Aplikasi MycoGuard")
            st.write(
                "Aplikasi ini merupakan bagian dari Laporan Akhir Project mata kuliah Pembelajaran Mesin (Machine Learning) "
                "di Program Studi Teknik Informatika, Politeknik Caltex Riau."
            )
            st.write("- **Penyusun:** Nabila Lidya Ananda (NIM: 2455301132) — Kelas 3 TI E")
            st.write("- **Dataset:** UCI Mushroom Classification (8.124 sampel, 21 fitur morfologi aktif setelah pembersihan)")
            st.write("- **Preprocessing:** Imputasi modus pada `stalk-root`, penghapusan `veil-type`, dan One-Hot Encoding (115 fitur biner)")
            st.write("- **Algoritma Utama:** Random Forest Classifier (100 trees, rasio split 80:20 stratified)")
    with t_col2:
        with st.container(border=True):
            st.markdown("#### 🍄 Panduan Anatomi Jamur")
            st.image(
                "https://upload.wikimedia.org/wikipedia/commons/thumb/e/e1/Agaricus_bisporus_Zuchtchampignon.jpg/640px-Agaricus_bisporus_Zuchtchampignon.jpg",
                caption="Struktur Tudung, Insang & Batang",
                use_container_width=True
            )
            st.info(
                "**1. Tudung (Cap):** Bagian atas berbentuk payung.\n\n"
                "**2. Insang (Gill):** Bilah tipis di bawah tudung penghasil spora.\n\n"
                "**3. Cincin (Ring):** Sisa selubung yang melingkari batang.\n\n"
                "**4. Batang (Stalk):** Penopang tudung dari permukaan tanah."
            )
