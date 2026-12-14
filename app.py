import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Konfigurasi Halaman
st.set_page_config(
    page_title="MycoGuard - Klasifikasi Keamanan Jamur",
    page_icon="🍄",
    layout="wide"
)

# Custom CSS: Perpaduan Warna Navy & Biru Muda
st.markdown("""
<style>
    /* Background Utama */
    .stApp {
        background-color: #F0F7FF;
    }
    
    /* Header Banner */
    .hero-banner {
        background: linear-gradient(135deg, #0B192C 0%, #1E3E62 65%, #3B82F6 100%);
        padding: 2.2rem 2.5rem;
        border-radius: 16px;
        color: #FFFFFF;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 25px rgba(11, 25, 44, 0.15);
    }
    .hero-badge {
        background-color: rgba(186, 230, 253, 0.2);
        color: #BAE6FD;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.5px;
        display: inline-block;
        margin-bottom: 0.6rem;
        border: 1px solid rgba(186, 230, 253, 0.4);
    }
    .hero-title {
        font-size: 2.1rem;
        font-weight: 800;
        margin: 0;
        color: #FFFFFF;
    }
    .hero-subtitle {
        font-size: 1rem;
        color: #E0F2FE;
        margin-top: 0.4rem;
        margin-bottom: 0;
    }

    /* Card Container */
    .custom-card {
        background-color: #FFFFFF;
        padding: 1.5rem;
        border-radius: 14px;
        border-top: 4px solid #0B192C;
        box-shadow: 0 4px 15px rgba(11, 25, 44, 0.06);
        margin-bottom: 1.2rem;
    }
    .section-title {
        color: #0B192C;
        font-size: 1.1rem;
        font-weight: 700;
        margin-bottom: 1rem;
        border-bottom: 2px solid #E0F2FE;
        padding-bottom: 0.4rem;
    }

    /* Hasil Prediksi */
    .result-safe {
        background: linear-gradient(135deg, #E0F2FE 0%, #BAE6FD 100%);
        border-left: 6px solid #0284C7;
        padding: 1.5rem;
        border-radius: 12px;
        color: #0C4A6E;
    }
    .result-poison {
        background: linear-gradient(135deg, #1E293B 0%, #0F172A 100%);
        border-left: 6px solid #38BDF8;
        padding: 1.5rem;
        border-radius: 12px;
        color: #F8FAFC;
    }
    .metrics-card {
        background-color: #FFFFFF;
        border: 1px solid #BAE6FD;
        border-top: 5px solid #1E3E62;
        padding: 1.5rem;
        border-radius: 12px;
        color: #0B192C;
        box-shadow: 0 4px 12px rgba(11, 25, 44, 0.05);
    }

    /* Tombol Prediksi */
    div.stButton > button:first-child {
        background: linear-gradient(90deg, #0B192C 0%, #1D4ED8 100%);
        color: white;
        font-weight: 700;
        border: none;
        padding: 0.75rem 2rem;
        border-radius: 10px;
        width: 100%;
        font-size: 1.05rem;
        transition: all 0.3s ease;
    }
    div.stButton > button:first-child:hover {
        background: linear-gradient(90deg, #1E3A8A 0%, #2563EB 100%);
        box-shadow: 0 6px 18px rgba(29, 78, 216, 0.3);
    }

    /* Kotak Peringatan */
    .disclaimer-box {
        background-color: #E0F2FE;
        border: 1px solid #7DD3FC;
        color: #0B192C;
        padding: 0.9rem 1.2rem;
        border-radius: 10px;
        font-size: 0.88rem;
        margin-bottom: 1.5rem;
    }
</style>
""", unsafe_allow_html=True)

# Kamus Mapping Label Bahasa Indonesia -> Kode Dataset UCI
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
    
    # Data Cleaning (sesuai Progress 1 & 2)
    df['stalk-root'] = df['stalk-root'].replace('?', np.nan)
    modus_stalk = df['stalk-root'].mode()[0]
    df['stalk-root'] = df['stalk-root'].fillna(modus_stalk)
    df_clean = df.drop(columns=['veil-type'])
    
    X = df_clean.drop(columns=['class'])
    y = df_clean['class']
    
    le = LabelEncoder()
    y_encoded = le.fit_transform(y) # e=0, p=1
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

# --- HEADER ---
st.markdown("""
<div class="hero-banner">
    <div class="hero-badge">🍄 MACHINE LEARNING • ACADEMIC PROJECT • 3 TIE</div>
    <h1 class="hero-title">MycoGuard: Klasifikasi Keamanan Konsumsi Jamur</h1>
    <p class="hero-subtitle">Sistem pendukung keputusan berbasis algoritma <b>Random Forest Classifier</b> untuk memprediksi jamur aman konsumsi (Edible) atau beracun (Poisonous) berdasarkan ciri fisik morfologi.</p>
    <p style="font-size: 0.85rem; color: #93C5FD; margin-top: 0.8rem; margin-bottom: 0;">Disusun oleh: <b>Nabila Lidya Ananda (2455301132)</b> • Politeknik Caltex Riau</p>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="disclaimer-box">
