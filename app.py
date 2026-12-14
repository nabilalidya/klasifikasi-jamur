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

st.markdown(
    """
    <style>
    /* Hilangkan putih: Full gradasi biru muda lembut */
    .stApp {
        background: linear-gradient(180deg, #DBEAFE 0%, #BFDBFE 50%, #E0F2FE 100%);
        color: #0B192C;
    }
    header[data-testid="stHeader"] {
        background-color: rgba(219, 234, 254, 0.8);
    }
    
    /* Banner Utama Navy Gradasi Biru */
    .hero-banner {
        background: linear-gradient(135deg, #091526 0%, #172E4D 55%, #1D4ED8 100%);
        padding: 2.2rem 2.5rem;
        border-radius: 18px;
        color: #FFFFFF;
        margin-bottom: 1.2rem;
        border: 1px solid #38BDF8;
        box-shadow: 0 12px 28px rgba(9, 21, 38, 0.22);
    }
    .hero-badge {
        background-color: rgba(56, 189, 248, 0.2);
        color: #BAE6FD;
        padding: 5px 14px;
        border-radius: 20px;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.6px;
        display: inline-block;
        margin-bottom: 0.7rem;
        border: 1px solid #38BDF8;
    }
    .hero-title {
        font-size: 2.15rem;
        font-weight: 800;
        margin: 0;
        color: #FFFFFF;
    }
    .hero-subtitle {
        font-size: 1rem;
        color: #E0F2FE;
        margin-top: 0.45rem;
        margin-bottom: 0;
    }

    /* Kotak Peringatan Biru Muda & Navy */
    .disclaimer-box {
        background: linear-gradient(90deg, #172E4D 0%, #1E3A8A 100%);
        border-left: 6px solid #38BDF8;
        color: #F0F9FF;
        padding: 0.95rem 1.3rem;
        border-radius: 12px;
        font-size: 0.9rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 12px rgba(9, 21, 38, 0.12);
    }

    /* Header Section Form */
    .form-header {
        background-color: #0B192C;
        color: #E0F2FE;
        padding: 0.7rem 1.1rem;
        border-radius: 10px 10px 0 0;
        font-weight: 700;
        font-size: 1rem;
        border-bottom: 3px solid #38BDF8;
        margin-top: 0.5rem;
    }

    /* Styling Container Form & Selectbox (Tanpa Putih) */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: rgba(186, 230, 253, 0.55);
        border: 1.5px solid #1E3A8A;
        border-radius: 14px;
        padding: 1rem;
    }
    label[data-testid="stWidgetLabel"] p {
        color: #0B192C !important;
        font-weight: 600 !important;
        font-size: 0.9rem !important;
    }
    div[data-baseweb="select"] > div {
        background-color: #E0F2FE !important;
        border: 1.5px solid #1E3A8A !important;
        border-radius: 8px !important;
        color: #0B192C !important;
        font-weight: 500 !important;
    }

    /* Tombol Prediksi Navy */
    div.stButton > button:first-child {
        background: linear-gradient(90deg, #091526 0%, #1E3A8A 50%, #0284C7 100%);
        color: #FFFFFF;
        font-weight: 800;
        border: 1.5px solid #7DD3FC;
        padding: 0.85rem 2rem;
        border-radius: 12px;
        width: 100%;
        font-size: 1.1rem;
        margin-top: 1rem;
        box-shadow: 0 8px 20px rgba(9, 21, 38, 0.25);
    }
    div.stButton > button:first-child:hover {
        background: linear-gradient(90deg, #1E3A8A 0%, #0284C7 100%);
        border-color: #FFFFFF;
    }

    /* Kartu Hasil Prediksi */
    .result-safe {
        background: linear-gradient(135deg, #0284C7 0%, #0369A1 100%);
        border: 2px solid #BAE6FD;
        padding: 1.6rem;
        border-radius: 14px;
        color: #FFFFFF;
        box-shadow: 0 8px 20px rgba(2, 132, 199, 0.25);
    }
    .result-poison {
        background: linear-gradient(135deg, #091526 0%, #172554 100%);
        border: 2px solid #38BDF8;
        padding: 1.6rem;
        border-radius: 14px;
        color: #F0F9FF;
        box-shadow: 0 8px 20px rgba(9, 21, 38, 0.3);
    }
    .metrics-box {
        background: linear-gradient(135deg, #172E4D 0%, #0B192C 100%);
        border: 1.5px solid #38BDF8;
        padding: 1.5rem;
        border-radius: 14px;
        color: #E0F2FE;
        box-shadow: 0 8px 20px rgba(9, 21, 38, 0.2);
    }
    </style>
    """,
    unsafe_allow_html=True
)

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

