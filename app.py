"""Müşteri pasifleşme analizi (Streamlit).

Çalıştırma (repo ana klasöründen):  python -m streamlit run app/app.py

    pasiflesme.py       ana konu: 90 gün pasifleşme
    segmentler.py       ek: müşteri tipleri
    uzun_sessizlik.py   ek: 180 / 270 gün
    ui.py               ortak görünüm (renkler .streamlit/config.toml'daki temaya uyar)

Veri app/data/ içindeki küçük dosyalardan okunur; ham CSV gerekmez.
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # src/ için

import pasiflesme
import segmentler
import uzun_sessizlik
from ui import CSS

TOPICS = {"pasif": "**Ana konu:** Pasifleşme", "segment": "**Ek:** Müşteri tipleri", "churn": "**Ek:** Uzun sessizlik (180 / 270 gün)"}
SECTIONS = {"pasif": pasiflesme, "segment": segmentler, "churn": uzun_sessizlik}

st.set_page_config(page_title="Müşteri pasifleşme analizi", page_icon="📉", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

st.sidebar.title("Müşteri pasifleşme analizi")
topic = st.sidebar.radio("Bölüm", list(TOPICS), format_func=TOPICS.get)
if topic != "pasif":
    st.session_state["sure_gorunur"] = False   # süre kaydırıcısı yalnızca ana konuda
SECTIONS[topic].render()
