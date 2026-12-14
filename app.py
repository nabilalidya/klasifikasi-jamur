import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

st.set_page_config(
    page_title="MycoGuard - Klasifikasi Keamanan Jamur",
    page_icon="🍄",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background: linear-gradient(180deg, #DBEAFE 0%, #BFDBFE 100%);
}
div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #93C5FD;
    border: 2px solid #0B192C;
    border-radius: 12px;
    padding: 12px;
}
div.stButton > button {
    background-color: #0B192C;
    color: #E0F2FE;
    font-weight: bold;
    border: 2px solid #1D4ED8;
    border-radius: 10px;
    padding: 0.6rem 1.5rem;
    width: 100%;
    font-size: 1.05rem;
}
div.stButton > button:hover {
    background-color: #1E3A8A;
    color: #FFFFFF;
}
</style>
""", unsafe_allow_html=True)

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
        "Kuning Kecokelatan (Buff - b)": "b", "Merah Muda (Pink - p)": "p", "Putih (White - w)": "w",
        "Cokelat (Brown - n)": "n", "Abu-abu (Gray - g)": "g", "Cokelat Tua (Chocolate - h)": "h",
        "Ungu (Purple - u)": "u", "Hitam (Black - k)": "k", "Merah (Red - e)": "e",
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
        "Putih (White - w)": "w", "Cokelat (Brown - n)": "n", "Hitam (Black - k)": "k",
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

with st.container(border=True):
    st.title("🍄 MycoGuard: Klasifikasi Keamanan Konsumsi Jamur")
    st.subheader("Implementasi Algoritma Random Forest Classifier berdasarkan Ciri Fisik Morfologi")
    st.caption("Disusun oleh: Nabila Lidya Ananda (2455301132) • Kelas 3 TIE • Politeknik Caltex Riau")

st.info("ℹ️ **Catatan Akademik:** Aplikasi ini merupakan prototipe eksperimen mata kuliah Machine Learning menggunakan dataset UCI Mushroom Classification (8.124 sampel) dan bukan pengganti verifikasi ahli mikologi di lapangan.")

st.subheader("📋 Input Parameter Morfologi Jamur (21 Atribut)")

user_input = {}
col1, col2, col3 = st.columns(3)

with col1:
    with st.container(border=True):
        st.markdown("#### 1. Tudung, Aroma & Habitat")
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
        st.markdown("#### 2. Insang, Populasi & Selubung")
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
        st.markdown("#### 3. Batang & Tipe Cincin")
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

    st.subheader("📊 Hasil Analisis Model")
    res_col1, res_col2 = st.columns([1.4, 1])

    with res_col1:
        with st.container(border=True):
            if pred == 0:
                st.success("✅ **AMAN DIKONSUMSI (EDIBLE)**")
                st.metric("Probabilitas Aman Konsumsi", f"{proba[0]*100:.1f}%")
