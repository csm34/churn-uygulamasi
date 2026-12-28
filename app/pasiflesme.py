"""Ana konu: pasifleşme (01-07 ve 09 notebook'ları). Süre (30-180 gün) ve algoritma seçilebilir."""
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

import src.model_utils as mu
import src.predict as pr
from ui import MUTED, P, PRIMARY, SLATE, ACCENT, TINT, finish, hero

DATA = Path(__file__).parent / "data"
MODEL_DIR = mu.FITTED_MODELS_DIR / "sure"
HORIZONS = [30, 60, 90, 180]
PAGES = ["Proje özeti", "Model karşılaştırma", "Final testi (2022)", "Kararı ne belirliyor?", "Süre değişseydi?", "Riskli müşteriler", "Tek müşteri dene",
         "Dosyadan tahmin"]
METRICS = {"pr_auc": "PR-AUC", "roc_auc": "ROC-AUC", "lift_ust10": "Lift (en riskli %10)", "f1": "F1",
           "precision": "Precision", "recall": "Recall"}
RULE = "Basit kural: son alışveriş"
_RATE = "Bu ölçüt pasif oranıyla birlikte düşer; süreleri birbiriyle değil, aynı süredeki algoritmaları karşılaştırın. "
_THRESHOLD = "Her algoritmanın karar eşiği, her süre için ayrı seçildi. "
HORIZON_NOTES = {   # "Süre değişseydi?" sayfasında ölçüte göre açıklama
    "roc_auc": "Süre uzadıkça müşterileri sıralamak genelde kolaylaşıyor, ama pasif müşteri sayısı hızla azalıyor. "
               "Bütün algoritmalar her sürede basit kuralı geçiyor; yani bu sonuç 90 gün seçimine bağlı değil.",
    "lift_ust10": "En riskli %10'daki pasif oranı, genel oranın kaç katı? Bütün algoritmalar her sürede basit kuralı geçiyor.",
    "pr_auc": _RATE + "Bütün algoritmalar her sürede basit kuralı geçiyor.",
    "f1": _RATE + _THRESHOLD + "Bütün algoritmalar her sürede basit kuralı geçiyor.",
    "precision": "Riskli denenlerin ne kadarı gerçekten pasifleşti? " + _RATE + _THRESHOLD + "Bütün algoritmalar her sürede basit kuralı geçiyor.",
    "recall": "Pasifleşenlerin ne kadarı yakalandı? " + _THRESHOLD + "Recall tek başına yeterli değil: herkese riskli diyen bir model de %100 alır. "
              "180 günde basit kuralın recall'ı çoğu algoritmadan yüksek, ama precision'ı çok daha düşük. Precision ve F1 ile birlikte bakın."}


@st.cache_data
def load(name: str) -> pd.DataFrame:
    return pd.read_parquet(DATA / name) if name.endswith("parquet") else pd.read_csv(DATA / name)


@st.cache_resource
def load_model(path: str, modified: float):
    """`modified`: dosya yeniden üretilince önbellek yenilensin."""
    return joblib.load(path)


def customer_form() -> pd.DataFrame | None:
    """Elle müşteri girişi. Tutarsız değer girilirse uyarır ve None döndürür."""
    a, b, c = st.columns(3)
    recency = a.number_input("Son alışverişten bu yana (gün)", 1, 180, 40)
    tenure = a.number_input("Müşterilik süresi (gün)", 1, 1800, 900)
    gap = a.number_input("Ortalama alışveriş aralığı (gün)", 1, 1500, 30)
    f30 = b.number_input("Son 30 günde alışveriş günü", 0, 30, 0)
    f90 = b.number_input("Son 90 günde alışveriş günü", 0, 90, 2)
    f180 = b.number_input("Son 6 ayda alışveriş günü", 1, 180, 6)
    money = c.number_input("Son 6 ayda harcama ($)", 1, 25000, 300)
    categories = c.number_input("Son 6 ayda farklı kategori", 0, 300, 8)
    users = c.number_input("Hesabı kullanan kişi", 1, 4, 1)

    problems = []
    if not f30 <= f90 <= f180:
        problems.append("Alışveriş günü sayıları 30 gün ≤ 90 gün ≤ 6 ay sırasında artmalı.")
    if tenure < recency:
        problems.append("Müşterilik süresi, son alışverişten bu yana geçen günden kısa olamaz.")
    # Son alışverişin günü, hangi pencerelerde alışveriş olması gerektiğini belirler
    for days, count in [(30, f30), (90, f90)]:
        if (recency <= days) != (count > 0):
            problems.append(f"Son alışveriş {recency} gün önce, ama son {days} günde {count} alışveriş günü girildi.")
    if problems:
        st.warning("\n\n".join(problems))
        return None

    row = {
        "recency_days": recency, "tenure_days": tenure,
        "avg_gap_days": float(gap) if tenure > recency else float("nan"),
        "frequency_30d": f30, "frequency_90d": f90, "frequency_180d": f180,
        "monetary_180d": float(money), "category_count_180d": categories,
        "avg_basket": money / f180, "trend_90d": f90 - (f180 - f90),
        # Etkisi çok küçük anket soruları için en yaygın cevaplar
        "age_group": 2, "education": 3.0, "income": 3.0,
        "account_users": users, "household_size": 2, "gender": "Female", "region": "South",
    }
    st.caption("Yaş, eğitim, gelir, cinsiyet, hane ve bölge sabit tutuluyor; model karşılaştırmasında etkileri çok küçük çıktı.")
    return pd.DataFrame([row])[mu.FEATURE_COLS]


def results(H: int) -> pd.DataFrame:
    """Doğrulama sonuçları. 90 günde 07 defterinin kayıtlı değerleri kullanılır (rapordaki sayılarla aynı olsun)."""
    t = load("sure_modeller.csv")
    t = t[t.sure == H].copy()
    if H == 90:
        official = pd.read_csv(mu.TABLES_DIR / "models_valid.csv").replace({"run_id": {"rule_recency": "kural"}}).set_index("run_id")
        for c in ["pr_auc", "roc_auc", "f1", "precision", "recall"]:
            t[c] = t.run_id.map(official[c])
    return t


def algorithms(H: int) -> pd.DataFrame:
    """Dokuz algoritma, en iyiden başlayarak; index = run_id."""
    t = results(H)
    return t[t.model != RULE].sort_values(["pr_auc", "roc_auc"], ascending=False).set_index("run_id")


def get_model(run_id: str, H: int):
    """Eğitilmiş model; dosya yoksa ya da bu bilgisayarda açılamıyorsa None."""
    path = MODEL_DIR / f"{run_id}_{H}.joblib"
    try:
        return load_model(str(path), path.stat().st_mtime)
    except Exception:   # sürüm uyuşmazlığı kütüphaneye göre çok farklı hatalar verebiliyor
        return None


def summary_page() -> None:
    hero("Müşteri pasifleşme tahmini", "Son 6 ayda alışveriş yapmış bir müşteri, önümüzdeki 90 günde hiç alışveriş yapmayacak mı?")
    st.subheader("Veri seti")
    for col, (label, value, note) in zip(st.columns(4), [      # 01_etl ve 03_model_table çıktıları
            ("Müşteri", "5.001", "ABD'li gönüllüler"),
            ("Alışveriş (milyon satır)", "1,71", "Temizlikten sonra"),
            ("Dönem", "2018-2022", "Ocak 2018 - Ekim 2022"),
            ("Özellik", "17", "10 alışveriş davranışı, 7 anket")]):
        col.metric(label, value)
        col.caption(note)
    t = pd.read_csv(mu.TABLES_DIR / "final_test_results.csv")
    top = t[~t.run_id.isin(["rule_recency", "dummy"])].nlargest(3, "pr_auc").model.str.replace(" (Neural Net)", "", regex=False)
    st.subheader("2022 testinde öne çıkan 3 algoritma")
    for i, (col, name) in enumerate(zip(st.columns(3), top), 1):
        col.container(border=True).markdown(f"**{i}. {name}**")
    st.caption("Üçünün başarısı birbirine çok yakın. Ayrıntılı sonuçlar \"Final testi (2022)\" sayfasında.")
    left, right = st.columns(2)
    left.markdown("""
#### Ne yaptık?
1. 1,71 milyon alışveriş satırını müşteri tablosuna çevirdik.
2. Dokuz algoritmayı zamana göre bölünmüş veride karşılaştırdık.
3. Bütün algoritmaları bir kez, 2022 verisinde test ettik.
4. Kararı hangi bilgilerin belirlediğini inceledik.
""")
    right.markdown("""
#### Ne bulduk?
- Makine öğrenmesi basit kuralı açıkça geçiyor.
- Algoritmaların arasındaki fark çok küçük.
- Kararı alışveriş sıklığı ve zamanlaması belirliyor; demografik bilgilerin katkısı çok az.
- Modeller, alışverişi yavaşlayan müşterileri çoğunlukla kaçırıyor.
""")
    st.subheader("Bölümler")
    for col, (title, text) in zip(st.columns(3), [
            ("Ana konu: Pasifleşme", "Model karşılaştırma, 2022 testi, SHAP, süre seçimi ve tahmin araçları."),
            ("Ek: Müşteri tipleri", "Beş müşteri tipi: kim pasifleşiyor, model nerede zayıf, kime önce ulaşmalı?"),
            ("Ek: Uzun sessizlik", "Süre 180 ve 270 güne uzarsa ne değişir, kaç müşteri geri döner?")]):
        with col.container(border=True):
            st.markdown(f"**{title}**")
            st.caption(text)
    st.caption("Veri: Open e-commerce 1.0 (Harvard Dataverse), 2018-2022. Bölümler arasında soldaki menüden geçilir.")


def model_page(H: int) -> None:
    hero(f"Model karşılaştırma: {H} gün", f"Son 6 ayda alışveriş yapmış bir müşteri, önümüzdeki {H} günde hiç alışveriş yapmayacak mı?")
    t = results(H)
    metric = st.selectbox("Ölçüt", list(METRICS), format_func=METRICS.get)
    t = t.sort_values([metric, "roc_auc"], ascending=False)
    best = list(t[t.model != RULE].model[:3])
    st.subheader("En iyi 3 algoritma")
    for i, (col, (_, r)) in enumerate(zip(st.columns(3), t[t.model != RULE].head(3).iterrows()), 1):
        col.metric(f"{i}. {r.model}", f"{r[metric]:.4f}", help=METRICS[metric])
    groups = ["En iyi 3", "Diğer algoritmalar", "Basit kural"]
    t["grup"] = np.select([t.model.isin(best), t.model == RULE], [groups[0], groups[2]], groups[1])
    x = alt.X(f"{metric}:Q", title=METRICS[metric], axis=alt.Axis(tickCount=6))
    y = alt.Y("model:N", sort=list(t.model), title=None, axis=alt.Axis(labelLimit=220))
    bars = alt.Chart(t).mark_bar(cornerRadiusTopRight=3, cornerRadiusBottomRight=3).encode(
        x=x, y=y, color=alt.Color("grup:N", title=None, scale=alt.Scale(domain=groups, range=[PRIMARY, TINT, SLATE])),
        tooltip=["model", alt.Tooltip(f"{metric}:Q", format=".4f")])
    text = alt.Chart(t).mark_text(align="left", dx=5, color=P["axis"]).encode(x=x, y=y, text=alt.Text(f"{metric}:Q", format=".3f"))
    st.altair_chart(finish(alt.layer(bars, text), 380), width="stretch")
    kesim = "2021-07 kesimi" if H == 180 else "2021-07 ve 2021-10 kesimleri"
    st.caption(f"Doğrulama kümesi ({kesim}), pasif oranı %{t.pasif_orani.iloc[0] * 100:.1f}. 90 günün 2022 sonuçları \"Final testi\" sayfasında.")
    chosen = ("İlk sıradaki algoritmalar neredeyse berabere. Bu yüzden final modeli yalnızca PR-AUC'ye göre seçilmedi; olasılıkların güvenilirliği ve "
              "dönemler arası kararlılık da dikkate alındı: ana model MLP, yedek model XGBoost. " if H == 90 else "")
    st.info(chosen + "En iyi model ile lojistik regresyon arasındaki PR-AUC farkı istatistiksel olarak ayırt edilemiyor. "
            "Bütün algoritmalar PR-AUC'de basit kuralı geçiyor.")
    with st.expander("Tüm sonuçlar"):
        st.dataframe(t[["model", *METRICS, "esik"]].rename(columns=METRICS | {"esik": "eşik"}).round(4), hide_index=True, width="stretch")
        st.caption("Basit kural için eşik gün sayısıdır.")


def test_page() -> None:
    hero("Final testi (2022)", "Modeller ve karar eşikleri 2021'de belirlendi, 2022 verisi bir kez açıldı. Süre: 90 gün.")
    t = pd.read_csv(mu.TABLES_DIR / "final_test_results.csv")
    t = t[t.run_id != "dummy"].sort_values("pr_auc", ascending=False)
    rule = t.set_index("run_id").loc["rule_recency"]
    st.subheader("En iyi 3 algoritma")
    for i, (col, (_, r)) in enumerate(zip(st.columns(3), t.head(3).iterrows()), 1):
        col.metric(f"{i}. {r.model}", f"{r.pr_auc:.4f}", f"{r.pr_auc - rule.pr_auc:+.3f} basit kurala göre", help="PR-AUC, 2022 testi")
        col.caption(f"Precision %{r.precision * 100:.0f} · Recall %{r.recall * 100:.0f} · ROC-AUC {r.roc_auc:.3f}")
    long = t.melt(id_vars="model", value_vars=["valid_pr_auc", "pr_auc"], var_name="küme", value_name="PR-AUC")
    names = {"valid_pr_auc": "Doğrulama (2021)", "pr_auc": "Test (2022)"}
    long["küme"] = long["küme"].map(names)
    st.altair_chart(finish(alt.Chart(long).mark_bar(cornerRadiusTopRight=3, cornerRadiusBottomRight=3).encode(
        x=alt.X("PR-AUC:Q", axis=alt.Axis(tickCount=6)), y=alt.Y("model:N", sort=list(t.model), title=None, axis=alt.Axis(labelLimit=220)),
        yOffset=alt.YOffset("küme:N", sort=list(names.values())),
        color=alt.Color("küme:N", title=None, scale=alt.Scale(domain=list(names.values()), range=[TINT, PRIMARY])),
        tooltip=["model", "küme", alt.Tooltip("PR-AUC:Q", format=".4f")]), 440), width="stretch")
    st.info("Test öncesinde seçilen MLP ve XGBoost 2022'de de ilk iki sırada, ama aradaki farklar çok küçük. "
            "Basit kurala üstünlük korunuyor; bütün modeller 2021'e göre biraz düşüyor.")
    st.dataframe(t[["model", "threshold", "pr_auc", "roc_auc", "precision", "recall", "f1", "tp", "fp", "fn"]].rename(columns={
        "threshold": "eşik", "pr_auc": "PR-AUC", "roc_auc": "ROC-AUC", "tp": "doğru alarm", "fp": "yanlış alarm", "fn": "kaçırılan"}),
        hide_index=True, width="stretch")


def group_bars(t: pd.DataFrame, value: str, title: str, fmt: str):
    """İki modelin bilgi gruplarına verdiği önem, yan yana."""
    order = list(t[t.model == "XGBoost"].sort_values(value, ascending=False).grup)
    return finish(alt.Chart(t).mark_bar(cornerRadiusTopRight=3, cornerRadiusBottomRight=3).encode(
        x=alt.X(f"{value}:Q", title=title), y=alt.Y("grup:N", title=None, sort=order, axis=alt.Axis(labelLimit=220)), yOffset="model:N",
        color=alt.Color("model:N", title=None, scale=alt.Scale(domain=["MLP (Neural Net)", "XGBoost"], range=[PRIMARY, ACCENT])),
        tooltip=["model", "grup", alt.Tooltip(f"{value}:Q", format=fmt)]), 320)


def explain_page() -> None:
    hero("Kararı ne belirliyor?", "Seçilen iki modelin (MLP ve XGBoost) hangi bilgilere dayandığı. Doğrulama verisi, 90 gün.")
    st.subheader("SHAP: tahminlere katkı")
    st.write("SHAP, her tahmini parçalara ayırır: hangi bilgi riski ne kadar yükseltti ya da düşürdü? Aşağıda bu katkıların büyüklüğü, "
             "bilgi gruplarına göre toplam içindeki pay olarak veriliyor.")
    s = pd.read_csv(mu.TABLES_DIR / "group_shap_comparison_valid.csv")
    st.altair_chart(group_bars(s[s.olcek == "olasılık"], "pay_%", "Toplam SHAP katkısındaki pay (%)", ".1f"), width="stretch")
    st.subheader("Permütasyon: bu bilgi olmasaydı?")
    st.write("Bir bilgi grubu rastgele karıştırılır ve modelin başarısının ne kadar düştüğüne bakılır.")
    g = pd.read_csv(mu.TABLES_DIR / "group_permutation_importance_valid.csv")
    st.altair_chart(group_bars(g, "pr_auc_dusus_ort", "PR-AUC'deki düşüş", ".3f"), width="stretch")
    st.info("İki yöntem de aynı sonucu veriyor: önce alışveriş sıklığı ve çeşitliliği, sonra alışverişin zamanlaması, sonra müşterilik süresi. "
            "Demografik bilgiler ve harcama model başarısına çok az katkı yapıyor.")
    st.caption("Kaynak: 07_final_evaluation. SHAP 400 doğrulama satırında hesaplandı. Bu grafikler katkının büyüklüğünü gösterir, yönünü ya da neden-sonuç "
               "ilişkisini göstermez.")


def horizon_page() -> None:
    hero("90 gün yerine başka bir süre seçseydik?", "Aynı 9 algoritma, 30 / 60 / 90 / 180 gün için yeniden eğitildi.")
    t = load("sure_modeller.csv")
    a, b = st.columns(2)
    metric = a.selectbox("Ölçüt", ["roc_auc", "pr_auc", "f1", "recall", "precision", "lift_ust10"], format_func=METRICS.get)
    models = [m for m in t.model.unique() if m != RULE]
    chosen = b.selectbox("Vurgulanan algoritma", models, index=models.index("XGBoost"))
    for col, (H, d) in zip(st.columns(t.sure.nunique()), t.groupby("sure")):
        col.metric(f"{H} gün: pasif oranı", f"%{d.pasif_orani.iloc[0] * 100:.1f}")
        col.caption(f"{chosen}, {METRICS[metric]}: {d.set_index('model')[metric][chosen]:.3f}")
    t["seri"] = np.select([t.model == chosen, t.model == RULE], [chosen, RULE], "Diğer algoritmalar")
    color = alt.Color("seri:N", title=None, scale=alt.Scale(domain=["Diğer algoritmalar", RULE, chosen], range=[MUTED, ACCENT, PRIMARY]))
    line = lambda d: alt.Chart(d).mark_line(point=alt.OverlayMarkDef(size=60, filled=True), strokeWidth=2.5).encode(
        x=alt.X("sure:O", title="Süre (gün)", axis=alt.Axis(labelAngle=0)),
        y=alt.Y(f"{metric}:Q", title=METRICS[metric], scale=alt.Scale(zero=False)), detail="model:N",
        color=color,
        order=alt.Order("sure:Q"), tooltip=["model", "sure", alt.Tooltip(f"{metric}:Q", format=".3f")])
    st.altair_chart(finish(alt.layer(line(t[t.model != chosen]), line(t[t.model == chosen])), 380), width="stretch")
    st.info(HORIZON_NOTES[metric])
    st.caption("Doğrulama dönemi (2021); 180 gün tek kesimde ölçüldü. Algoritma ayarları 90 gün için seçilmişti. "
               "270 gün test dönemine taştığı için burada yok; \"Uzun sessizlik\" bölümünde.")
    st.dataframe(t.pivot(index="model", columns="sure", values=metric).sort_values(90, ascending=False).round(3), width="stretch")


def list_page(H: int) -> None:
    hero(f"Riskli müşteriler: {H} gün", "Doğrulama dönemi için geriye dönük liste: tahmin ve gerçekte ne olduğu yan yana.")
    s = load("sure_skorlar.parquet")
    s = s[s.sure == H]
    algo = algorithms(H).model
    a, b, c = st.columns(3)
    run_id = a.selectbox("Algoritma", list(algo.index), index=list(algo.index).index("mlp"), format_func=algo.get)
    cutoff = b.selectbox("Tahmin tarihi", sorted(s.cutoff.unique(), reverse=True), format_func=lambda d: pd.Timestamp(d).strftime("%d.%m.%Y"))
    top = c.slider("En riskli yüzde kaç müşteri?", 1, 30, 10, format="%d%%")
    d = s[s.cutoff == cutoff].merge(load("sure_musteriler.parquet"), on=["customer_id", "cutoff"])
    rank = d[[r for r in algo.index]].rank(ascending=False, method="first")
    k = max(int(len(d) * top / 100), 1)
    d["oy"] = (rank <= k).sum(axis=1)
    sel = d.nlargest(k, run_id)
    a, b, c, e = st.columns(4)
    a.metric("Listelenen müşteri", f"{k} / {len(d)}")
    b.metric("Yakalanan pasifleşen", f"{int(sel.y.sum())} / {int(d.y.sum())}")
    c.metric("Precision", f"%{sel.y.mean() * 100:.0f}", help=f"Rastgele seçimle: %{d.y.mean() * 100:.1f}")
    e.metric("Lift", f"{sel.y.mean() / d.y.mean():.1f}×")
    show = pd.DataFrame({"müşteri": sel.customer_id, "risk skoru": sel[run_id], "kaç algoritma riskli diyor": sel.oy.astype(str) + " / 9",
                         "gerçekte": sel.y.map({1: "Pasifleşti", 0: "Alışveriş yaptı"}), "son alışveriş (gün)": sel.recency_days,
                         "son 6 ayda alışveriş günü": sel.frequency_180d, "son 6 ay harcama": sel.monetary_180d})
    st.dataframe(show, hide_index=True, width="stretch", height=420, column_config={
        "risk skoru": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
        "son 6 ay harcama": st.column_config.NumberColumn(format="$%.0f")})
    st.download_button("Listeyi CSV olarak indir", show.to_csv(index=False).encode("utf-8-sig"), f"riskli_{H}gun_{run_id}.csv", "text/csv")
    st.caption("Risk skoru sıralama içindir; algoritmalar arasında doğrudan kıyaslanmaz.")


def manual_page(H: int) -> None:
    hero(f"Tek müşteri dene: {H} gün", "Bir müşterinin alışveriş davranışını girin, dokuz algoritmanın ne dediğini görün.")
    if not MODEL_DIR.exists():
        st.info("Bu sayfa için eğitilmiş modeller gerekiyor. Önce `09_sure_duyarliligi` notebook'unu çalıştırın.")
        return
    row = customer_form()
    if row is None:
        return
    out = algorithms(H)[["model", "esik"]].copy()
    models = {r: get_model(r, H) for r in out.index}
    broken = [out.model[r] for r, m in models.items() if m is None]
    out = out[[models[r] is not None for r in out.index]]
    if broken:
        st.warning("Bu bilgisayarda açılamayan modeller: " + ", ".join(broken) + ". Kütüphaneleri `requirements-lock.txt` ile kurun.")
    if out.empty:
        return
    out["skor"] = [float(models[r].predict_proba(row)[0, 1]) for r in out.index]
    out["karar"] = np.where(out.skor >= out.esik, "Riskli", "Düşük risk")
    st.subheader("En iyi 3 algoritmanın kararı")
    for i, (col, (_, r)) in enumerate(zip(st.columns(3), out.head(3).iterrows()), 1):
        col.metric(f"{i}. {r.model}", r.karar)
        col.caption(f"Risk skoru {r.skor:.2f} · karar eşiği {r.esik:.2f}")
    votes = int((out.karar == "Riskli").sum())
    if votes > len(out) / 2:
        st.warning(f"{len(out)} algoritmadan {votes} tanesi riskli diyor: müşteri {H} gün alışveriş yapmayabilir.")
    else:
        st.success(f"{len(out)} algoritmadan {votes} tanesi riskli diyor: müşteri büyük ihtimalle {H} gün içinde alışveriş yapar.")
    st.subheader("Bütün algoritmalar")
    st.dataframe(pd.DataFrame({"algoritma": out.model, "risk skoru": out.skor, "eşik": out.esik, "karar": out.karar}), hide_index=True, width="stretch",
                 column_config={"risk skoru": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")})
    st.caption("Her algoritmanın kendi eşiği var; skorlar birbiriyle değil, kendi eşiğiyle karşılaştırılmalı. Sıralama doğrulama PR-AUC'sine göredir.")


RAW = mu.PROJECT_ROOT / "data" / "raw"
SOURCES = {"ornek": "Örnek dosya (150 uydurma müşteri)", "proje": "Projenin tüm veri seti", "yukle": "Kendi dosyamı yükle"}


@st.cache_data(show_spinner="Dosya okunuyor…", max_entries=2)
def read_files(purchases, survey):
    return *pr.read_purchases(purchases), pr.read_survey(survey) if survey is not None else None


def pick_files():
    """Seçilen kaynaktaki (alışveriş, anket) dosyaları; henüz dosya yoksa None."""
    options = [s for s in SOURCES if s != "proje" or (RAW / "amazon-purchases.csv").exists()]
    source = st.radio("Veri kaynağı", options, format_func=SOURCES.get, horizontal=True)
    if source == "ornek":
        return DATA / "ornek_alisveris.csv", DATA / "ornek_anket.csv"
    if source == "proje":
        survey = RAW / "survey.csv"
        return RAW / "amazon-purchases.csv", survey if survey.exists() else None
    a, b = st.columns(2)
    purchases = a.file_uploader("Alışveriş dosyası (amazon-purchases.csv biçiminde)", type="csv")
    survey = b.file_uploader("Anket dosyası (isteğe bağlı, survey.csv biçiminde)", type="csv")
    with st.expander("Dosyada hangi sütunlar olmalı?"):
        st.markdown("**Alışveriş:** " + ", ".join(f"`{c}`" for c in pr.PURCHASE_COLS) + "\n\n**Anket:** " + ", ".join(f"`{c}`" for c in pr.SURVEY_COLS))
        st.caption("Anket olmadan da tahmin yapılır; bu durumda anketsiz veriden en az etkilenen modellerden XGBoost seçilir.")
    return (purchases, survey) if purchases is not None else None


def upload_page(H: int) -> None:
    hero(f"Dosyadan tahmin: {H} gün", "Ham alışveriş dosyasından bütün müşterilerin pasifleşme riskini hesaplar.")
    files = pick_files()
    if files is None:
        return
    try:
        purchases, info, survey = read_files(*files)
    except pr.InputError as e:
        st.error(str(e))
        return
    algo = algorithms(H)
    first, last = purchases.order_date.min(), purchases.order_date.max() + pd.Timedelta(days=1)
    a, b = st.columns(2)
    run_id = a.selectbox("Algoritma", list(algo.index), index=list(algo.index).index("mlp" if survey is not None else "xgboost"),
                         format_func=algo.model.get)
    cutoff = pd.Timestamp(b.date_input("Tahmin tarihi", pr.default_cutoff(purchases), min_value=first + pd.Timedelta(days=1), max_value=last,
                                       format="DD.MM.YYYY", help="Yalnızca bu tarihten önceki alışverişler kullanılır."))
    if survey is None and run_id == "mlp":
        st.warning("MLP anket bilgisi olmadan fazla alarm veriyor: 90 günlük doğrulamada riskli listesi %37 uzadı, isabet %41'den %35'e düştü. "
                   "Anket yoksa XGBoost daha uygun.")
    if info["hatali"] or info["hediye_karti"]:
        st.caption(f"{info['satir']:,} satır okundu; {info['hediye_karti']:,} hediye kartı ve {info['hatali']:,} hatalı satır çıkarıldı.")
    if last - pd.Timedelta(days=1) > pr.DATA_END >= first and cutoff > pr.DATA_END + pd.Timedelta(days=1):
        st.warning("Proje veri setinde Ekim 2022'den sonrası eksik. Bu tarihte riskler olduğundan yüksek çıkabilir.")
    if (cutoff - first).days < 365:
        st.warning("Tahmin tarihinden önce bir yıldan az geçmiş var. Modeller en az bir yıllık geçmişle eğitildi; sonuçlar daha az güvenilir olur.")
    features = pr.build_features(purchases, cutoff, survey)
    if features.empty:
        st.info("Bu tarihten önceki 180 günde alışveriş yapan müşteri yok. Başka bir tarih seçin.")
        return
    model = get_model(run_id, H)
    if model is None:
        st.warning("Bu model açılamadı. Başka bir algoritma seçin ya da kütüphaneleri `requirements-lock.txt` ile kurun.")
        return
    out = pr.score(model, features, algo.esik[run_id])
    st.caption(f"Tahmin **sonraki {H} gün** içindir. Tablodaki \"son 6 ay\" sütunları ise müşterinin geçmişini gösterir; modeller geçmiş 180 güne bakarak karar verir.")
    a, b, c = st.columns(3)
    a.metric("Aktif müşteri", f"{len(out):,}", help="Tahmin tarihinden önceki 180 günde alışveriş yapanlar")
    b.metric("Riskli müşteri", f"{int(out.riskli.sum()):,}", help=f"Risk skoru en az {algo.esik[run_id]:.2f} olanlar")
    c.metric("Risklilerin son 6 ay harcaması", f"${out[out.riskli].monetary_180d.sum():,.0f}")
    show = pd.DataFrame({"müşteri": out.customer_id, "risk skoru": out.risk, "karar": out.riskli.map({True: "Riskli", False: "Düşük risk"}),
                         "son alışveriş (gün)": out.recency_days, "son 6 ayda alışveriş günü": out.frequency_180d, "son 6 ay harcama": out.monetary_180d})
    st.dataframe(show, hide_index=True, width="stretch", height=420, column_config={
        "risk skoru": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
        "son 6 ay harcama": st.column_config.NumberColumn(format="$%.0f")})
    st.download_button("Tahminleri CSV olarak indir", show.to_csv(index=False).encode("utf-8-sig"), f"tahmin_{H}gun_{cutoff:%Y-%m-%d}.csv", "text/csv")
    st.caption("Modeller 2018–2021 ABD Amazon müşterileriyle eğitildi. Başka bir mağazanın verisinde kullanmadan önce yeniden eğitilmeli.")


def render() -> None:
    page = st.sidebar.radio("Sayfa", PAGES, key="pasif_page")
    if not (DATA / "sure_skorlar.parquet").exists():
        st.info("Bu bölüm için önce `09_sure_duyarliligi` notebook'unu çalıştırın.")
        return
    fixed = {"Proje özeti": summary_page, "Süre değişseydi?": horizon_page, "Final testi (2022)": test_page, "Kararı ne belirliyor?": explain_page}
    if page in fixed:
        st.session_state["sure_gorunur"] = False
        fixed[page]()
        return
    # Kaydırıcı bazı sayfalarda gizli: yeniden görünürken son seçimden başlar, görünürken başlangıç değeri değişmez
    if not st.session_state.get("sure_gorunur"):
        st.session_state["sure_baslangic"] = st.session_state.get("sure", 90)
        st.session_state["sure_gorunur"] = True
    H = st.sidebar.select_slider("Pasiflik süresi (gün)", HORIZONS, value=st.session_state["sure_baslangic"],
                                 help="Projenin ana tanımı 90 gündür. Diğerleri karşılaştırma içindir.")
    st.session_state["sure"] = H
    {"Model karşılaştırma": model_page, "Riskli müşteriler": list_page, "Tek müşteri dene": manual_page,
     "Dosyadan tahmin": upload_page}[page](H)
