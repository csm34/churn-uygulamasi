# Müşteri Pasifleşme Analizi

Bilgisayar mühendisliği bitirme projesi. Son 6 ayda alışveriş yapmış bir müşterinin önümüzdeki 90 günde
hiç alışveriş yapmayıp yapmayacağını tahmin eder.

- **Ana konu:** dokuz algoritmanın karşılaştırması, 2022 testi, SHAP, süre seçimi ve tahmin araçları
- **Ek:** müşteri tipleri
- **Ek:** uzun sessizlik (180 / 270 gün)

**Veri:** Open e-commerce 1.0 (Berke ve ark., 2024, *Scientific Data* 11, 491), https://doi.org/10.7910/DVN/YGLYDY

Bu sayfada ham veri yoktur. Müşteri kodları takma kodlarla değiştirilmiştir; "Dosyadan tahmin" sayfasındaki
örnek dosya tamamen uydurmadır.

## Çalıştırma

```
pip install -r requirements.txt
python -m streamlit run app/app.py
```
