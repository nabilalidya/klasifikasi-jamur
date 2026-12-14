import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

st.set_page_config(
    page_title="MycoGuard AI - Klasifikasi Keamanan Jamur",
    page_icon="🍄",
    layout="wide"
)

CSS_STYLE = """
<style>
.stApp {
    background: linear-gradient(160deg, #E0F2FE 0%, #BAE6FD 45%, #93C5FD 100%);
    color: #091526;
}
header[data-testid="stHeader"] {
    background: transparent;
}
.navy-hero {
    background: linear-gradient(125deg, #061124 0%, #0F294A 50%, #1D4ED8 100%);
    padding: 2.2rem 2.5rem;
    border-radius: 18px;
    color: #FFFFFF;
    border: 1.5px solid #7DD3FC;
    box-shadow: 0 14px 32px rgba(6, 17, 36, 0.28);
    margin-bottom: 1.2rem;
}
.hero-tag {
    background: linear-gradient(90deg, rgba(56,189,248,0.25), rgba(14,165,233,0.15));
    color: #7DD3FC;
    padding: 5px 14px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.8px;
    display: inline-block;
    border: 1px solid #38BDF8;
    margin-bottom: 0.7rem;
}
.hero-h1 {
    font-size: 2.1rem;
    font-weight: 800;
    margin: 0;
    background: linear-gradient(90deg, #FFFFFF 0%, #BAE6FD 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero-desc {
    color: #E0F2FE;
    font-size: 0.98rem;
    margin-top: 0.5rem;
    margin-bottom: 0.6rem;
}
.hero-author {
    color: #7DD3FC;
    font-size: 0.85rem;
    margin: 0;
}
.note-banner {
    background: linear-gradient(90deg, #0F294A 0%, #1E3A8A 100%);
    color: #F0F9FF;
    padding: 0.9rem 1.3rem;
    border-radius: 12px;
    border-left: 6px solid #38BDF8;
    font-size: 0.88rem;
    margin-bottom: 1.4rem;
    box-shadow: 0 6px 16px rgba(15, 41, 74, 0.18);
}
.stat-card {
    background: linear-gradient(145deg, #091526 0%, #173459 100%);
    padding: 1.1rem 1.3rem;
    border-radius: 14px;
    border: 1px solid #38BDF8;
    color: #FFFFFF;
    text-align: center;
    box-shadow: 0 8px 18px rgba(9, 21, 36, 0.18);
    margin-bottom: 1.2rem;
}
.stat-num {
    font-size: 1.65rem;
    font-weight: 800;
    color: #7DD3FC;
    margin: 0;
}
.stat-lbl {
    font-size: 0.8rem;
    color: #E0F2FE;
    margin: 0.2rem 0 0 0;
}
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: linear-gradient(180deg, rgba(224, 242, 254, 0.85) 0%, rgba(186, 230, 253, 0.75) 100%);
    border: 1.5px solid #0F294A;
    border-radius: 16px;
    padding: 1rem;
    box-shadow: 0 8px 20px rgba(15, 41, 74, 0.1);
}
.card-header-navy {
    background: linear-gradient(90deg, #091526 0%, #1E3A8A 100%);
    color: #E0F2FE;
    padding: 0.65rem 1rem;
    border-radius: 10px;
    font-weight: 700;
    font-size: 0.98rem;
    margin-bottom: 0.9rem;
    border-left: 4px solid #38BDF8;
}
label[data-testid="stWidgetLabel"] p {
    color: #091526 !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
}
div[data-baseweb="select"] > div {
    background: linear-gradient(90deg, #F0F9FF 0%, #E0F2FE 100%) !important;
    border: 1.5px solid #1D4ED8 !important;
    border-radius: 9px !important;
    color: #091526 !important;
}
div.stButton > button {
    background: linear-gradient(90deg, #061124 0%, #1E3A8A 50%, #0284C7 100%);
    color: #FFFFFF;
    font-weight: 800;
    border: 1.5px solid #7DD3FC;
    border-radius: 12px;
    padding: 0.85rem 2rem;
    width: 100%;
    font-size: 1.08rem;
    margin-top: 1rem;
    box-shadow: 0 10px 22px rgba(6, 17, 36, 0.25);
}
div.stButton > button:hover {
    background: linear-gradient(90deg, #1E3A8A 0%, #0284C7 100%);
    border-color: #FFFFFF;
}
.res-edible {
    background: linear-gradient(135deg, #0284C7 0%, #0369A1 55%, #0F294A 100%);
    padding: 1.8rem;
    border-radius: 16px;
    color: #FFFFFF;
    border: 2px solid #BAE6FD;
    box-shadow: 0 12px 26px rgba(2, 132, 199, 0.3);
}
.res-poison {
    background: linear-gradient(135deg, #061124 0%, #0F294A 60%, #1E3A8A 100%);
    padding: 1.8rem;
    border-radius: 16px;
    color: #F0F9FF;
    border: 2px solid #38BDF8;
    box-shadow: 0 12px 26px rgba(6, 17, 36, 0.35);
}
.perf-panel {
    background: linear-gradient(160deg, #091526 0%, #172E4D 100%);
    padding: 1.6rem;
    border-radius: 16px;
    color: #E0F2FE;
    border: 1.5px solid #38BDF8;
    box-shadow: 0 10px 24px rgba(9, 21, 36, 0.22);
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
def load_and_train_model():
    df = pd.read_csv("mushrooms.csv")
    df['stalk-root'] = df['stalk-root'].replace('?', np.nan)
    modus_stalk = df['stalk-root'].mode()[0]
    df['stalk-root'] = df['stalk-root'].fillna(modus_stalk)
    df_clean = df.drop(columns=['veil-type'])

    X = df_clean.drop(columns=['class'])
    y = df_clean['class']

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    X_encoded = pd.get_dummies(X, drop_first=False, dtype=int)

    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)

    y_pred = rf.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred)
    }
    return rf, X_encoded.columns, metrics

model, feature_columns, metrics = load_and_train_model()

HERO_HTML = """
<div class="navy-hero">
    <div class="hero-tag">🍄 MACHINE LEARNING • ACADEMIC PROJECT • 3 TIE</div>
    <h1 class="hero-h1">MycoGuard: Klasifikasi Keamanan Konsumsi Jamur</h1>
    <p class="hero-desc">Sistem pendukung keputusan berbasis <b>Random Forest Classifier</b> untuk mendeteksi keamanan konsumsi jamur berdasarkan 21 ciri fisik morfologi.</p>
    <p class="hero-author">Disusun oleh: <b>Nabila Lidya Ananda (2455301132)</b> • Program Studi Teknik Informatika • Politeknik Caltex Riau</p>
</div>
<div class="note-banner">
    ℹ️ <b>Informasi Penting:</b> Aplikasi ini merupakan prototipe akademik menggunakan dataset UCI Mushroom Classification (8.124 sampel) dan tidak menggantikan verifikasi ahli mikologi di lapangan.
</div>
"""
st.markdown(HERO_HTML, unsafe_allow_html=True)

s1, s2, s3, s4 = st.columns(4)
with s1:
    st.markdown('<div class="stat-card"><p class="stat-num">8.124</p><p class="stat-lbl">Total Sampel Jamur</p></div>', unsafe_allow_html=True)
with s2:
    st.markdown('<div class="stat-card"><p class="stat-num">21</p><p class="stat-lbl">Atribut Morfologi</p></div>', unsafe_allow_html=True)
with s3:
    st.markdown('<div class="stat-card"><p class="stat-num">100 Trees</p><p class="stat-lbl">Random Forest</p></div>', unsafe_allow_html=True)
with s4:
    st.markdown('<div class="stat-card"><p class="stat-num">100%</p><p class="stat-lbl">Akurasi Data Uji</p></div>', unsafe_allow_html=True)

st.markdown("### 📋 Input Parameter Ciri Fisik Morfologi Jamur")

user_input = {}
col1, col2, col3 = st.columns(3)

with col1:
    with st.container(border=True):
        st.markdown('<div class="card-header-navy">1. Tudung, Aroma & Habitat</div>', unsafe_allow_html=True)
        for feat, label in [
            ("odor", "Aroma / Bau Jamur (Odor)"),
            ("cap-shape", "Bentuk Tudung (Cap Shape)"),
            ("cap-surface", "Permukaan Tudung (Cap Surface)"),
            ("cap-color", "Warna Tudung (Cap Color)"),
            ("bruises", "Memar pada Tubuh (Bruises)"),
            ("spore-print-color", "Warna Jejak Spora (Spore Print)"),
            ("habitat", "Habitat Tumbuh (Habitat)")
        ]:
            choice = st.selectbox(label, list(MAPPING[feat].keys()), key=feat)
            user_input[feat] = MAPPING[feat][choice]

with col2:
    with st.container(border=True):
        st.markdown('<div class="card-header-navy">2. Insang, Populasi & Selubung</div>', unsafe_allow_html=True)
        for feat, label in [
            ("gill-color", "Warna Insang (Gill Color)"),
            ("gill-size", "Ukuran Insang (Gill Size)"),
            ("gill-spacing", "Jarak Antar-Insang (Gill Spacing)"),
            ("gill-attachment", "Perlekatan Insang (Gill Attachment)"),
            ("population", "Pola Populasi (Population)"),
            ("veil-color", "Warna Selubung (Veil Color)"),
            ("ring-number", "Jumlah Cincin (Ring Number)")
        ]:
            choice = st.selectbox(label, list(MAPPING[feat].keys()), key=feat)
            user_input[feat] = MAPPING[feat][choice]

with col3:
    with st.container(border=True):
        st.markdown('<div class="card-header-navy">3. Batang & Tipe Cincin</div>', unsafe_allow_html=True)
        for feat, label in [
            ("stalk-shape", "Bentuk Batang (Stalk Shape)"),
            ("stalk-root", "Bentuk Akar Batang (Stalk Root)"),
            ("stalk-surface-above-ring", "Permukaan Batang Atas Cincin"),
            ("stalk-surface-below-ring", "Permukaan Batang Bawah Cincin"),
            ("stalk-color-above-ring", "Warna Batang Atas Cincin"),
            ("stalk-color-below-ring", "Warna Batang Bawah Cincin"),
            ("ring-type", "Tipe Cincin (Ring Type)")
        ]:
            choice = st.selectbox(label, list(MAPPING[feat].keys()), key=feat)
            user_input[feat] = MAPPING[feat][choice]

if st.button("🔍 Analisis Keamanan Konsumsi Jamur"):
    input_df = pd.DataFrame([user_input])
    input_encoded = pd.get_dummies(input_df, dtype=int)
    input_encoded = input_encoded.reindex(columns=feature_columns, fill_value=0)

    pred = model.predict(input_encoded)[0]
    proba = model.predict_proba(input_encoded)[0]

    st.markdown("### 📊 Hasil Analisis Model")
    r1, r2 = st.columns([1.45, 1])

    with r1:
        with st.container(border=True):
            if pred == 0:
                st.markdown('<div class="card-header-navy">✅ STATUS: AMAN DIKONSUMSI (EDIBLE)</div>', unsafe_allow_html=True)
                st.metric("Tingkat Keyakinan (Probabilitas Aman)", f"{proba[0]*100:.1f}%")
                st.success("Berdasarkan kombinasi 21 ciri morfologi yang dimasukkan, model memprediksi jamur ini tergolong AMAN DIKONSUMSI.")
            else:
                st.markdown('<div class="card-header-navy">⚠️ STATUS: BERACUN / BERBAHAYA (POISONOUS)</div>', unsafe_allow_html=True)
                st.metric("Tingkat Keyakinan (Probabilitas Beracun)", f"{proba[1]*100:.1f}%")
                st.error("Berdasarkan kombinasi 21 ciri morfologi yang dimasukkan, model mendeteksi indikasi kuat bahwa jamur ini BERACUN dan tidak aman dikonsumsi.")

    with r2:
        with st.container(border=True):
            st.markdown('<div class="card-header-navy">📈 Kinerja Model (Data Uji)</div>', unsafe_allow_html=True)
            m1, m2 = st.columns(2)
            m1.metric("Accuracy", f"{metrics['accuracy']*100:.2f}%")
            m2.metric("Precision", f"{metrics['precision']*100:.2f}%")
            m1.metric("Recall", f"{metrics['recall']*100:.2f}%")
            m2.metric("F1-Score", f"{metrics['f1']*100:.2f}%")

