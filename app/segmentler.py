"""Ek bölüm: pasifleşme müşteri tiplerine göre nasıl değişiyor? (08_segment_analizi notebook'u)"""
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from ui import ON_PRIMARY, ON_PRIMARY_FROM, P, PRIMARY, SLATE, ACCENT, finish, hero

DATA = Path(__file__).parent / "data"
Y = "inactive_90d"
PAGES = ["Kim pasifleşiyor?", "Model nerede zayıf?", "Geçiş ve geri dönüş", "Kime önce ulaşmalı?"]
ORDER = ["Sadık", "Hızlanan", "Yavaşlayan", "Seyrek", "Uzaklaşan"]
PROFILE = {"Sadık": ("Çok sık alışveriş, yüksek harcama", "Rahatsız etme; memnuniyeti koru"),
           "Hızlanan": ("Son 90 günde artan alışveriş", "Alışkanlığı pekiştir"),
           "Yavaşlayan": ("Orta sıklık, son 90 günde azalma", "Harcaması yüksek olanlara öncelik ver"),
           "Seyrek": ("6 ayda birkaç alışveriş, düşük harcama", "Düşük maliyetli hatırlatma"),
           "Uzaklaşan": ("Aylardır alışveriş yok", "Düşük maliyetli geri kazanma")}
PCT = st.column_config.NumberColumn(format="%.1f%%")


@st.cache_data
def load(name: str) -> pd.DataFrame:
    return pd.read_parquet(DATA / name) if name.endswith("parquet") else pd.read_csv(DATA / name)


def seg_x():
    return alt.X("segment:N", sort=ORDER, title=None, axis=alt.Axis(labelAngle=0))


def who_page() -> None:
    hero("Kim pasifleşiyor?", "Müşteriler alışveriş davranışına göre 5 tipe ayrıldı. Oranlar ana konuyla aynı: doğrulama dönemi, 90 gün.")
    seg = load("segment_ozet.csv")
    risky, slow = seg[seg.segment.isin(["Seyrek", "Uzaklaşan"])], seg.set_index("segment").loc["Yavaşlayan"]
    a, b, c = st.columns(3)
    a.metric("Seyrek + Uzaklaşan: müşteri payı", f"%{risky.musteri_payi.sum() * 100:.0f}")
    b.metric("Seyrek + Uzaklaşan: pasifleşen payı", f"%{risky.pasif_payi.sum() * 100:.0f}")
    c.metric("Yavaşlayan: riskteki harcama payı", f"%{slow.riskteki_harcama_payi * 100:.0f}",
             help=f"Pasifleşenlerin önceki 180 gündeki harcamasının bu gruptan gelen kısmı. "
                  f"%95 aralık: %{slow.harcama_ci_low * 100:.0f} – %{slow.harcama_ci_high * 100:.0f}")
    bars = alt.Chart(seg).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, color=PRIMARY, size=60).encode(
        x=seg_x(), y=alt.Y("pasif_orani:Q", axis=alt.Axis(format="%"), title="90 gün pasifleşme oranı"),
        tooltip=["segment", alt.Tooltip("pasif_orani:Q", format=".1%", title="pasifleşme"),
                 alt.Tooltip("ci_low:Q", format=".1%", title="%95 alt"), alt.Tooltip("ci_high:Q", format=".1%", title="%95 üst")])
    err = alt.Chart(seg).mark_rule(color=SLATE, strokeWidth=2).encode(x=seg_x(), y="ci_low:Q", y2="ci_high:Q")
    st.altair_chart(finish(alt.layer(bars, err), 300), width="stretch")
    st.caption("İnce çizgi: %95 güven aralığı.")

    st.subheader("Müşteri, pasifleşen ve harcama hangi grupta?")
    shares = {"musteri_payi": "Müşteri payı", "pasif_payi": "Pasifleşen payı", "riskteki_harcama_payi": "Riskteki harcama payı"}
    long = seg.melt(id_vars="segment", value_vars=list(shares), var_name="ölçü", value_name="pay")
    long["ölçü"] = long["ölçü"].map(shares)
    st.altair_chart(finish(alt.Chart(long).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        x=seg_x(), xOffset=alt.XOffset("ölçü:N", sort=list(shares.values())), y=alt.Y("pay:Q", axis=alt.Axis(format="%"), title=None),
        color=alt.Color("ölçü:N", title=None, scale=alt.Scale(domain=list(shares.values()), range=[SLATE, PRIMARY, ACCENT])),
        tooltip=["segment", "ölçü", alt.Tooltip("pay:Q", format=".0%")]), 300), width="stretch")
    st.dataframe(pd.DataFrame({"tip": seg.segment, "davranış": seg.segment.map(lambda s: PROFILE[s][0]), "son alışveriş (gün)": seg.son_alisveris,
                               "son 6 ayda alışveriş günü": seg.alisveris_gunu, "son 6 ay harcama": seg.harcama,
                               "önerilen yaklaşım": seg.segment.map(lambda s: PROFILE[s][1])}),
                 hide_index=True, width="stretch", column_config={"son 6 ay harcama": st.column_config.NumberColumn(format="$%.0f")})
    st.caption("Sayılar medyan değerlerdir. Yaklaşımlar öneridir; etkileri bu veriyle ölçülemez. Tipler son alışveriş ve sıklıktan kurulduğu için "
               "pasifleşmeyle ilişkili olmaları beklenir.")


def model_page() -> None:
    hero("Model nerede zayıf?", "XGBoost'un genel başarısı iyi, ama her müşteri tipinde aynı değil.")
    q = load("segment_model.csv")
    allq, slow = q.iloc[0], q.set_index("segment").loc["Yavaşlayan"]
    a, b = st.columns(2)
    a.metric("Yakalanan pasifleşen, tüm müşteriler", f"%{allq.recall * 100:.0f}")
    b.metric("Yakalanan pasifleşen, Yavaşlayan", f"%{slow.recall * 100:.0f}")
    d = q[q.segment != "Tümü"]
    st.altair_chart(finish(alt.Chart(d).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, color=PRIMARY, size=60).encode(
        x=seg_x(), y=alt.Y("recall:Q", axis=alt.Axis(format="%"), title="Pasifleşenlerden yakalanan", scale=alt.Scale(domain=[0, 1])),
        tooltip=["segment", alt.Tooltip("recall:Q", format=".0%"), "pasif"]), 300), width="stretch")
    st.info("Tek bir genel eşik kullanıldığında model yalnızca Seyrek ve Uzaklaşan müşterileri işaretliyor. "
            "Daha çok harcayan Hızlanan ve Yavaşlayan müşterilerin riskini sıralayabiliyor, ama skorları eşiği geçmiyor.")
    st.dataframe(pd.DataFrame({"tip": q.segment, "pasifleşen": q.pasif, "gerçek oran": q.gercek_oran * 100, "ortalama tahmin": q.ort_tahmin * 100,
                               "ROC-AUC": q.roc_auc, "riskli denen": q.riskli_denen, "precision": q.precision * 100, "recall": q.recall * 100}),
                 hide_index=True, width="stretch", column_config={
                     **{k: PCT for k in ["gerçek oran", "ortalama tahmin", "precision", "recall"]}, "ROC-AUC": st.column_config.NumberColumn(format="%.3f")})
    st.caption("Sadık grupta yalnızca birkaç pasifleşen olduğu için ROC-AUC hesaplanmadı.")

    st.subheader("Seçilen iki modelde de aynı mı?")
    c = load("segment_sampiyon.csv")
    c = c[c.esik_turu == "F1"]
    st.dataframe(pd.DataFrame({"model": c.model,
                               **{k: c[k] * 100 for k in ["Tümü", *ORDER]}}),
                 hide_index=True, width="stretch", column_config={k: PCT for k in ["Tümü", *ORDER]})
    st.caption("Yakalanan pasifleşen oranı. Zayıflık tek bir modele özgü değil: Yavaşlayan müşterilerin çoğu iki modelde de kaçıyor.")

    st.subheader("Olası çözüm: harcamayı da hesaba katmak")
    r = load("segment_siralama.csv")
    st.write(f"Aynı sayıda müşteriye ({int(r.ulasilan[0])}) ulaşıldığında:")
    st.dataframe(pd.DataFrame({"sıralama": r.siralama.str.replace(" x ", " × "), "yakalanan pasifleşen": r.yakalanan_pasif * 100,
                               "yakalanan harcama": r.yakalanan_harcama * 100, "Yavaşlayanlardan yakalanan": r.yavaslayan_yakalanan * 100}),
                 hide_index=True, width="stretch",
                 column_config={k: PCT for k in ["yakalanan pasifleşen", "yakalanan harcama", "Yavaşlayanlardan yakalanan"]})


def flow_page() -> None:
    hero("Geçiş ve geri dönüş", "Müşteriler pasifliğe hangi yoldan kayıyor, pasifleşenler geri geliyor mu?")
    t = load("segment_gecis.csv")
    long = t.melt(id_vars="segment", var_name="sonraki", value_name="oran")
    cols = ORDER + ["Artık aktif değil"]
    base = alt.Chart(long).encode(x=alt.X("sonraki:N", sort=cols, title="3 ay sonra", axis=alt.Axis(labelAngle=0)),
                                  y=alt.Y("segment:N", sort=ORDER, title="Bugün"))
    heat = base.mark_rect().encode(color=alt.Color("oran:Q", legend=None, scale=alt.Scale(range=[P["card_bg"], PRIMARY], domain=[0, .8])),
                                   tooltip=["segment", "sonraki", alt.Tooltip("oran:Q", format=".1%")])
    text = base.mark_text(fontSize=13).encode(text=alt.Text("oran:Q", format=".0%"),
                                              color=alt.condition(f"datum.oran > {ON_PRIMARY_FROM}", alt.value(ON_PRIMARY), alt.value(P["axis"])))
    st.altair_chart(finish(alt.layer(heat, text), 320), width="stretch")
    st.caption("Her satır %100'dür. \"Artık aktif değil\": son 180 günde hiç alışveriş yok. Pencereler üst üste bindiği için "
               "Hızlanan → Yavaşlayan geçişinin bir kısmı beklenen bir sonuçtur.")

    st.subheader("Pasifleşenler geri dönüyor mu?")
    r = load("segment_donus.csv")
    st.altair_chart(finish(alt.Chart(r).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, color=PRIMARY, size=60).encode(
        x=seg_x(), y=alt.Y("donus_orani:Q", axis=alt.Axis(format="%"), title="Sonraki 90 günde dönen", scale=alt.Scale(domain=[0, 1])),
        tooltip=["segment", alt.Tooltip("donus_orani:Q", format=".0%"), "pasif"]), 280), width="stretch")
    st.caption(f"90 gün pasif kalanların, sonraki 90 günde yeniden alışveriş yapma oranı. Sadık grupta yalnızca {int(r.pasif[0])} örnek var.")


def target_page() -> None:
    hero("Kime önce ulaşmalı?", "Pasifleşme olasılığı, müşterinin harcamasıyla birlikte değerlendirilir. Doğrulama dönemi, geriye dönük.")
    d = load("segment_musteriler.parquet")
    a, b = st.columns(2)
    cutoff = a.selectbox("Tahmin tarihi", sorted(d.cutoff.unique(), reverse=True), format_func=lambda x: pd.Timestamp(x).strftime("%d.%m.%Y"))
    chosen = b.multiselect("Müşteri tipleri", ORDER, default=ORDER)
    a, b, c = st.columns(3)
    cost = a.number_input("Müşteri başına maliyet ($)", 0.0, 100.0, 1.0, 0.5)
    success = b.slider("Pasifleşmeyi önleme oranı (%)", 1, 50, 10) / 100
    margin = c.slider("Kâr marjı (%)", 1, 100, 30) / 100
    st.caption("Bu üç değer varsayımdır: veri setinde kampanya bilgisi yok. Gerçek önleme oranı ancak A/B testiyle ölçülür.")
    d = d[(d.cutoff == cutoff) & d.segment.isin(chosen)].copy()
    # Varsayım: müşteri pasifleşmeseydi 90 günde, son 180 gündeki harcamasının yarısını yapardı
    spend = d.monetary_180d / 2
    d["beklenen"] = d.p * spend * success * margin - cost
    d["gerceklesen"] = d[Y] * spend * success * margin - cost
    top = d[d.beklenen > 0].sort_values("beklenen", ascending=False)
    if top.empty:
        st.info("Bu seçimle hiçbir müşteriye ulaşmak kazandırmıyor. Maliyeti düşürmeyi ya da başka müşteri tipleri eklemeyi deneyin.")
        return
    a, b, c = st.columns(3)
    a.metric("Ulaşmaya değer müşteri", f"{len(top):,} / {len(d):,}")
    b.metric("Beklenen net getiri", f"${top.beklenen.sum():,.0f}")
    c.metric("Gerçekleşenle net getiri", f"${top.gerceklesen.sum():,.0f}",
             help="Aynı müşterilerde, sonradan gerçekten pasifleşenlere göre. Önleme oranı ve marj yine varsayımdır.")
    show = pd.DataFrame({"müşteri": top.customer_id, "tip": top.segment, "pasifleşme olasılığı": top.p * 100, "son 6 ay harcama": top.monetary_180d,
                         "beklenen net": top.beklenen, "gerçekte pasifleşti": top[Y].astype(bool)})
    st.dataframe(show, hide_index=True, width="stretch", height=380, column_config={
        "pasifleşme olasılığı": PCT, "son 6 ay harcama": st.column_config.NumberColumn(format="$%.0f"),
        "beklenen net": st.column_config.NumberColumn(format="$%.2f")})
    st.download_button("Listeyi CSV olarak indir", show.to_csv(index=False).encode("utf-8-sig"), "oncelikli_musteriler.csv", "text/csv")


def render() -> None:
    page = st.sidebar.radio("Sayfa", PAGES, key="segment_page")
    if not (DATA / "segment_musteriler.parquet").exists():
        st.info("Bu bölüm için önce `08_segment_analizi` notebook'unu çalıştırın.")
        return
    dict(zip(PAGES, [who_page, model_page, flow_page, target_page]))[page]()
