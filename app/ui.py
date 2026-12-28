"""Bütün bölümlerin ortak görünümü: tema, başlık bandı, grafik stili."""
from string import Template

import streamlit as st

# ------------------------------------------------------------------ tema
# Renkler .streamlit/config.toml içindeki theme.primaryColor'a göre seçilir (koyu tema: .streamlit/themes/koyu.toml).
PALETTES = {
    "#22d3ee": dict(  # koyu
        hero="linear-gradient(120deg, #0E7490 0%, #1D4ED8 60%, #7C3AED 100%)", hero_sub="#CFFAFE", hero_radius="18px",
        hero_shadow="0 8px 28px rgba(34, 211, 238, .18)", hero_border="none",
        card_bg="#151B2E", card_border="#243049", card_shadow="none",
        heading="#E5E7EB", label="#94A3B8", value="#F8FAFC", side_title="#67E8F9", axis="#CBD5E1", grid="#243049",
        primary="#22D3EE", accent2="#A78BFA", slate="#94A3B8", red="#F87171",
        tiers=["#24506B", "#1F7F99", "#22B4CC", "#A5F3FC"]),
    "#24569c": dict(  # akademik / sade
        hero="#1F3A5F", hero_sub="#D6E0EE", hero_radius="6px", hero_shadow="none", hero_border="none",
        card_bg="#FFFFFF", card_border="#D1D5DB", card_shadow="none",
        heading="#1F2937", label="#4B5563", value="#111827", side_title="#1F3A5F", axis="#374151", grid="#E5E7EB",
        primary="#24569C", accent2="#C2702B", slate="#8A94A3", red="#B91C1C",
        tiers=["#C9D6E8", "#8FAFD6", "#4F7FBD", "#1F3A5F"]),
}
P = PALETTES.get((st.get_option("theme.primaryColor") or "").lower(), PALETTES["#24569c"])

PRIMARY, ACCENT, SLATE, RED = P["primary"], P["accent2"], P["slate"], P["red"]
DARK = P is PALETTES["#22d3ee"]
TINT = "#5B7A99" if DARK else "#AFC3DF"         # ana rengin geri plandaki açık tonu
MUTED = "#475569" if DARK else "#CBD5E1"        # geri planda kalan çizgiler
ON_PRIMARY_FROM = 0.6 if DARK else 0.4          # ısı haritasında yazı renginin değiştiği oran
ON_PRIMARY = "#0B1020" if DARK else "#FFFFFF"   # ana rengin üstündeki yazı
TIER_COLORS = P["tiers"]                        # düşük → çok yüksek risk
CSS = (
    "<style>" + Template("""
.block-container {padding-top: 4.5rem; max-width: 1250px;}
.hero {background: ${hero}; padding: 1.5rem 1.8rem; border-radius: ${hero_radius}; margin-bottom: 1.2rem;
       box-shadow: ${hero_shadow}; border-bottom: ${hero_border};}
.hero h1 {color: #fff; margin: 0; padding: 0; font-size: 1.9rem; line-height: 1.25;}
.hero p {color: ${hero_sub}; margin: .45rem 0 0 0; font-size: 1.02rem;}
[data-testid="stMetric"] {background: ${card_bg}; border: 1px solid ${card_border}; border-radius: 6px; padding: .85rem 1.1rem; box-shadow: ${card_shadow};}
[data-testid="stMetricLabel"] p {color: ${label}; font-weight: 600;}
[data-testid="stMetricValue"] {color: ${value};}
h2, h3 {color: ${heading};}
[data-testid="stDataFrame"] {border: 1px solid ${card_border}; border-radius: 6px; overflow: hidden;}
[data-testid="stAlert"] {border-radius: 6px;}
section[data-testid="stSidebar"] h1 {font-size: 1.35rem; color: ${side_title};}
""").substitute(P) + "</style>"
)


def hero(title: str, subtitle: str = ""):
    sub = f"<p>{subtitle}</p>" if subtitle else ""
    st.markdown(f'<div class="hero"><h1>{title}</h1>{sub}</div>', unsafe_allow_html=True)


def finish(chart, height=340):
    """Tüm grafikler için ortak, temaya uyumlu görünüm."""
    return (chart.properties(height=height)
            .configure_view(strokeWidth=0)
            .configure_axis(gridColor=P["grid"], domainColor=P["grid"], labelColor=P["axis"], titleColor=P["axis"], labelFontSize=12)
            .configure_legend(labelColor=P["axis"], titleColor=P["axis"], orient="bottom", labelFontSize=12,
                              columns=3, symbolLimit=0, labelLimit=320))
