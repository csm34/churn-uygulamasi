"""Ek bölüm: uzun sessizlik (03_i - 06_i notebook'ları). 90 günlük tanım 180 ve 270 güne uzatılır."""
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from ui import P, PRIMARY, RED, SLATE, ACCENT, TIER_COLORS, finish, hero

DATA = Path(__file__).parent / "data"
HORIZONS = [90, 180, 270]
PAGES = ["Genel bakış", "Model karşılaştırma", "Risk listesi", "Müşteri detayı", "Hakkında ve sınırlılıklar"]
METRICS = {"pr_auc": "PR-AUC", "roc_auc": "ROC-AUC", "lift_top5": "Lift (en riskli %5)", "precision_top5": "Precision (en riskli %5)", "f1": "F1"}
TIERS = ["Düşük (alt %50)", "Orta (%50-80)", "Yüksek (%80-95)", "Çok yüksek (üst %5)"]
MODELS = {"lr": "Lojistik regresyon", "gb": "Gradient boosting"}   # müşteri skorları bu ikisi için kayıtlı
DIFF = "Fark: LR - recency"

# Notebook'lardaki adların ekranda görünen karşılıkları
NAMES = {"Lojistik regresyon (reduced)": "Lojistik regresyon",
         "Gradient boosting (full)": "Gradient boosting (tüm özellikler)",
         "Gradient boosting (reduced)": "Gradient boosting (seçilmiş özellikler)",
         "Gradient boosting (reduced + p_alive)": "Gradient boosting (seçilmiş + BG/NBD)",
         "Skor: recency": "Basit: son alışverişten geçen gün",
         "Skor: düşük son-90 frekans": "Basit: son 90 günde az alışveriş",
         "Skor: 1-p_alive": "Basit: BG/NBD olasılığı",
         "Kural: recency>90": "Kural: 90 günden uzun sessizlik",
         "Kural: recency>180": "Kural: 180 günden uzun sessizlik",
         "Kural: recency>270": "Kural: 270 günden uzun sessizlik"}
ML, BASIC = "Makine öğrenmesi", "Basit yöntem"
KIND_COLOR = alt.Color("tür:N", title=None, scale=alt.Scale(domain=[ML, BASIC], range=[PRIMARY, SLATE]))


@st.cache_data
def load(name: str) -> pd.DataFrame:
    return pd.read_parquet(DATA / name) if name.endswith("parquet") else pd.read_csv(DATA / name)


def days(h: int) -> str:
    return f"{h} gün"


def with_names(t: pd.DataFrame) -> pd.DataFrame:
    return t.assign(model=t.model.map(NAMES), tür=np.where(t.model.str.startswith(("Lojistik", "Gradient")), ML, BASIC))


def percent_bar(values: pd.Series):
    return st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=float(max(values.max(), 1)))


def overview_page() -> None:
    hero("Sessizlik ne zaman kayıp demektir?", "Süre uzadıkça sessiz kalan müşteri azalıyor, ama çoğu yine de geri dönüyor.")
    t = load("churn_label_summary.csv")
    t = t[t["pop"] == "aktif"]
    for col, r in zip(st.columns(len(t)), t.itertuples()):
        col.metric(f"{r.H} gün sessiz kalan", f"%{r.etiket_orani * 100:.1f}")
        col.caption(f"Bunların %{r.geri_donen_payi * 100:.0f}'i sonradan geri dönüyor")
    names = {"etiket_orani": "Sessiz kalan müşteri", "geri_donen_payi": "Sessiz kalıp sonra geri dönen"}
    long = t.assign(süre=t.H.map(days)).melt(id_vars="süre", value_vars=list(names), var_name="ölçü", value_name="oran")
    long["ölçü"] = long["ölçü"].map(names)
    base = alt.Chart(long).encode(x=alt.X("süre:N", title=None, sort=None, axis=alt.Axis(labelAngle=0)), xOffset=alt.XOffset("ölçü:N", sort=list(names.values())),
                                  y=alt.Y("oran:Q", title=None, axis=alt.Axis(format="%", tickCount=5)))
    bars = base.mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        color=alt.Color("ölçü:N", title=None, scale=alt.Scale(domain=list(names.values()), range=[PRIMARY, ACCENT])),
        tooltip=["süre", "ölçü", alt.Tooltip("oran:Q", format=".1%")])
    text = base.mark_text(dy=-8, color=P["axis"]).encode(text=alt.Text("oran:Q", format=".1%"))
    st.altair_chart(finish(alt.layer(bars, text)), width="stretch")
    st.info("Abonelik olmayan alışverişte sessizlik tek başına kayıp kanıtı değildir. Ana konuda bu yüzden \"churn\" yerine \"pasifleşme\" diyoruz.")
    st.caption("Aktif müşteriler: tahmin tarihinden önceki 180 günde alışveriş yapmış olanlar. Geri dönüş, verinin sonuna kadar olan bütün süreye bakar.")


def model_page() -> None:
    hero("Model karşılaştırma", "2022 test dönemi, aktif müşteriler. Makine öğrenmesi basit yöntemlerden daha mı iyi?")
    a, b = st.columns(2)
    H = a.radio("Süre", HORIZONS, index=1, horizontal=True, format_func=days)
    metric = b.selectbox("Ölçüt", list(METRICS), format_func=METRICS.get)
    t = load("churn_tum_sonuclar.csv")
    t = with_names(t[(t.split == "test") & (t["pop"] == "aktif") & (t.H == H)]).sort_values(metric, ascending=False)
    x = alt.X(f"{metric}:Q", title=METRICS[metric], axis=alt.Axis(tickCount=6))
    y = alt.Y("model:N", sort=list(t.model), title=None, axis=alt.Axis(labelLimit=300))
    bars = alt.Chart(t).mark_bar(cornerRadiusTopRight=3, cornerRadiusBottomRight=3).encode(
        x=x, y=y, color=KIND_COLOR, tooltip=["model", alt.Tooltip(f"{metric}:Q", format=".3f")])
    text = alt.Chart(t).mark_text(align="left", dx=5, color=P["axis"]).encode(x=x, y=y, text=alt.Text(f"{metric}:Q", format=".3f"))
    st.altair_chart(finish(alt.layer(bars, text), 340), width="stretch")
    st.caption(f"{H} gün sessiz kalan müşteri oranı: %{t.base_rate.iloc[0] * 100:.1f}. PR-AUC bu oranla birlikte düşer, süreler arasında doğrudan kıyaslanmaz.")

    st.subheader("Fark gerçek mi, şans mı?")
    ci = load("churn_bootstrap_ci.csv")
    ci = ci[ci.H == H]
    c = with_names(ci[ci.model != DIFF])
    y = alt.Y("model:N", title=None, sort="-x", axis=alt.Axis(labelLimit=300))
    lines = alt.Chart(c).mark_rule(strokeWidth=3).encode(y=y, x=alt.X("ci_low:Q", title="PR-AUC (%95 güven aralığı)"), x2="ci_high:Q", color=KIND_COLOR)
    points = alt.Chart(c).mark_point(filled=True, size=110, opacity=1).encode(
        y=y, x="pr_auc:Q", color=KIND_COLOR,
        tooltip=["model", *[alt.Tooltip(f"{v}:Q", format=".3f") for v in ["pr_auc", "ci_low", "ci_high"]]])
    st.altair_chart(finish(alt.layer(lines, points), 220), width="stretch")
    d = ci[ci.model == DIFF].iloc[0]
    message = f"Lojistik regresyon ile en basit yöntem (son alışverişten geçen gün) arasındaki fark: **{d.pr_auc:.3f}** (%95 aralık: {d.ci_low:.3f} – {d.ci_high:.3f}). "
    if d.ci_low > 0:
        st.success(message + "Aralık 0'ı içermiyor: fark istatistiksel olarak ayırt ediliyor.")
    else:
        st.warning(message + f"Aralık 0'ı içeriyor: {int(d.pozitif)} pozitif örnekle fark ayırt edilemiyor.")
    st.caption("Güven aralıkları müşteri bazlı bootstrap ile hesaplandı (200 tekrar).")


def pick(columns) -> tuple[pd.DataFrame, int, str]:
    """Süre ve model seçimi; dönen tabloda `risk` = kalibre olasılık, `sira` = ham skor."""
    H = columns[0].selectbox("Süre", HORIZONS, index=1, format_func=days)
    key = columns[1].selectbox("Model", list(MODELS), format_func=MODELS.get)
    s = load("churn_scores.parquet")
    s = s[s.H == H]
    return s.assign(risk=s[f"p_{key}_cal"], sira=s[f"p_{key}"]), H, key


def list_page() -> None:
    hero("Risk listesi", "2022 için geriye dönük liste: tahmin ve gerçekte ne olduğu yan yana.")
    cols = st.columns(4)
    s, H, _ = pick(cols)
    cuts = sorted(s.cut.unique())
    cut = cols[2].selectbox("Tahmin tarihi", cuts, index=len(cuts) - 1)
    top = cols[3].slider("En riskli yüzde kaç müşteri?", 1, 30, 5, format="%d%%")
    d = s[s.cut == cut].sort_values("sira", ascending=False)
    d["katman"] = pd.cut(d.sira.rank(method="first", pct=True), [0, .5, .8, .95, 1], labels=TIERS).astype(str)
    sel = d.head(max(int(len(d) * top / 100), 1))
    a, b, c, e = st.columns(4)
    a.metric("Listelenen müşteri", f"{len(sel)} / {len(d)}")
    b.metric("Yakalanan", f"{int(sel.y.sum())} / {int(d.y.sum())}", help=f"{H} gün sessiz kalanlardan listede olanlar")
    c.metric("Precision", f"%{sel.y.mean() * 100:.0f}", help=f"Rastgele seçimde beklenen: %{d.y.mean() * 100:.0f}")
    e.metric("Lift", f"{sel.y.mean() / d.y.mean():.1f}×")
    out = pd.DataFrame({"müşteri": sel.cid, "risk": sel.risk * 100, "katman": sel.katman, "gerçekte": np.where(sel.y == 1, "Sessiz kaldı", "Alışveriş yaptı"),
                        "son alışveriş (gün)": sel.recency, "son 90 günde alışveriş günü": sel.freq_l90, "toplam alışveriş günü": sel.n_days})
    st.dataframe(out, width="stretch", hide_index=True, height=420, column_config={"risk": percent_bar(out.risk)})
    st.download_button("Listeyi CSV olarak indir", out.to_csv(index=False).encode("utf-8-sig"), f"risk_listesi_{H}gun_{cut}.csv", "text/csv")

    st.subheader("Risk katmanları gerçeği yansıtıyor mu?")
    t = d.groupby("katman").agg(müşteri=("y", "size"), tahmin=("risk", "mean"), gerçekleşen=("y", "mean")).loc[TIERS].reset_index()
    x = alt.X("katman:N", sort=TIERS, title=None, axis=alt.Axis(labelAngle=0, labelLimit=160))
    bars = alt.Chart(t).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=x, y=alt.Y("gerçekleşen:Q", title="Sessiz kalan oranı", axis=alt.Axis(format="%", tickCount=5)),
        color=alt.Color("katman:N", legend=None, scale=alt.Scale(domain=TIERS, range=TIER_COLORS)),
        tooltip=["katman", "müşteri", alt.Tooltip("gerçekleşen:Q", format=".1%"), alt.Tooltip("tahmin:Q", format=".1%")])
    ticks = alt.Chart(t).mark_tick(color=ACCENT, thickness=3, size=44).encode(x=x, y="tahmin:Q")
    st.altair_chart(finish(alt.layer(bars, ticks), 300), width="stretch")
    st.caption("Mavi çubuk: gerçekleşen oran. Turuncu çizgi: modelin tahmini. İkisi yakınsa olasılıklara güvenilebilir.")


def customer_page() -> None:
    hero("Müşteri detayı", "Bir müşterinin riski aydan aya nasıl değişti?")
    s, H, _ = pick(st.columns(2))
    only_silent = st.checkbox(f"Yalnızca gerçekten {H} gün sessiz kalanlar")
    pool = s[s.cid.isin(s[s.y == 1].cid)] if only_silent else s
    cid = st.selectbox("Müşteri (en riskli 500)", pool.groupby("cid").risk.max().nlargest(500).index)
    c = s[s.cid == cid].sort_values("cut")
    x = alt.X("cut:O", title="Tahmin tarihi", axis=alt.Axis(labelAngle=0))
    y = alt.Y("risk:Q", title=f"{H} gün sessiz kalma olasılığı", axis=alt.Axis(format="%", tickCount=5), scale=alt.Scale(domainMin=0))
    tip = [alt.Tooltip("cut:O", title="tarih"), alt.Tooltip("risk:Q", format=".1%")]
    line = alt.Chart(c).mark_line(point=alt.OverlayMarkDef(size=70, filled=True, color=PRIMARY), color=PRIMARY, strokeWidth=2.5).encode(x=x, y=y, tooltip=tip)
    hits = alt.Chart(c[c.y == 1]).mark_point(shape="cross", size=220, color=RED, filled=True, opacity=1).encode(x=x, y=y, tooltip=tip)
    st.altair_chart(finish(alt.layer(line, hits), 320), width="stretch")
    st.caption(f"Kırmızı artı: müşteri o tarihten sonra gerçekten {H} gün alışveriş yapmadı.")
    out = pd.DataFrame({"tarih": c.cut, "risk": c.risk * 100, "gerçekte": np.where(c.y == 1, "Sessiz kaldı", "Alışveriş yaptı"),
                        "son alışveriş (gün)": c.recency, "son 90 günde alışveriş günü": c.freq_l90, "toplam alışveriş günü": c.n_days})
    st.dataframe(out, width="stretch", hide_index=True, column_config={"risk": percent_bar(out.risk)})


def about_page() -> None:
    hero("Hakkında ve sınırlılıklar", "Tanımlar, yöntem ve sonuçları yorumlarken dikkat edilmesi gerekenler.")
    left, right = st.columns(2)
    left.markdown("""
#### Tanımlar
- **Aktif müşteri:** son 180 günde alışveriş yapmış.
- **Uzun sessizlik:** tahmin tarihinden sonraki 180 ya da 270 gün boyunca hiç alışveriş yok.
- 90 gün, ana konuyla aynı tanımdır; karşılaştırma için burada da var.

#### Yöntem
- Her ay başı için müşteri özellikleri, yalnızca o tarihten önceki alışverişlerden hesaplanır.
- Eğitim, doğrulama ve test zamana göre ayrılır; aralarında etiket süresi kadar boşluk bırakılır.
- Basit yöntemler: son alışverişten geçen gün, son 90 günde az alışveriş, BG/NBD olasılığı.
- Olasılıklar doğrulama verisinde isotonic regresyonla düzeltilir (kalibrasyon).
""")
    right.markdown("""
#### Sınırlılıklar
- Gerçek bir "hesabımı kapattım" bilgisi yok; sessizlik kayıp kanıtı değildir.
- Veri toplamayı bırakan katılımcılar sessiz kalmış gibi görünebilir.
- Tek platform (Amazon) ve yaklaşık 5 bin ABD'li kullanıcı var; sonuçlar genellenemeyebilir.
- 270 günde yalnızca 196 pozitif örnek var. Bu sürede modelin basit yöntemden farkı ayırt edilemiyor.
- Aynı müşteri hem eğitim hem test döneminde yer alır.
- Bu ek bölümde test dönemi geliştirme sırasında birden fazla kez görüldü.
""")
    st.caption("Veri: Open e-commerce 1.0 (Harvard Dataverse), 2018-2022.")


def render() -> None:
    if not (DATA / "churn_scores.parquet").exists():
        st.error("`app/data/` içinde veri bulunamadı. Önce `03_i` - `06_i` notebook'larını sırayla çalıştırın.")
        return
    page = st.sidebar.radio("Sayfa", PAGES)
    dict(zip(PAGES, [overview_page, model_page, list_page, customer_page, about_page]))[page]()
