# 🕵️ Fake News Detector — Kurulum Kılavuzu

## 📁 Proje Yapısı

```
PROJE/
├── index.html          ← Web arayüzü (tarayıcıda açılır)
├── app.py              ← Flask API sunucusu
├── save_models.py      ← Modelleri eğitip kaydeder
├── requirements.txt    ← Gerekli kütüphaneler
├── models/             ← Eğitilmiş modeller buraya kaydedilir
│   ├── distilbert/
│   ├── mbert/
│   ├── xlmr_base/
│   ├── xlmr_large/
│   └── roberta/
├── turkish_news.csv    ← Veri dosyaları (PROJE klasöründen kopyala)
├── english_news.csv
├── spanish_news.csv
├── Fake.csv
└── True.csv
```

---

## 🚀 Adım Adım Kurulum

### Adım 1 — Bu dosyaları PROJE klasörüne kopyala
`index.html`, `app.py`, `save_models.py`, `requirements.txt` dosyalarını
mevcut PROJE klasörüne (CSV dosyalarının yanına) yapıştır.

### Adım 2 — Gerekli kütüphaneleri yükle
VS Code terminali aç ve çalıştır:
```bash
pip install flask flask-cors
```

### Adım 3 — Modelleri kaydet
Eğer modelleri daha önce eğittiysen bu adımı atla.
Eğitmediysen terminalde çalıştır:
```bash
python save_models.py
```
⚠️ Bu işlem 1-2 saat sürebilir (5 model × ~20 dakika).

### Adım 4 — Flask API'yi başlat
```bash
python app.py
```
Çıktı şöyle görünmeli:
```
==================================================
  Fake News Detector API Başlatılıyor
  Cihaz: cuda
==================================================
  Yükleniyor: DistilBERT ...
  ✅ DistilBERT yüklendi
  ...
  Sunucu başlatılıyor: http://localhost:5000
```

### Adım 5 — Web sayfasını aç
`index.html` dosyasına çift tıkla veya VS Code'da sağ tıkla → "Open with Live Server".

---

## 💡 Nasıl Çalışır?

```
Kullanıcı metin girer
        ↓
index.html → POST /predict → app.py
        ↓
5 model tahmin yapar
        ↓
Çoğunluk oylaması (3/5 FAKE → SAHTE)
        ↓
Sonuç + rapor web sayfasına döner
```

---

## ⚡ Hızlı Test

API çalışıyor mu? Tarayıcıda aç:
```
http://localhost:5000
```

Manuel test:
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Bilim insanları kansere yüzde yüz ilaç buldu!", "lang": "tr"}'
```

---

## ❓ Sık Karşılaşılan Sorunlar

**"API Bağlanamadı" / Demo modu çalışıyor:**
→ `python app.py` çalışmıyor olabilir. Terminalde hata mesajını kontrol et.

**"No module named flask":**
→ `pip install flask flask-cors` çalıştır.

**CUDA out of memory:**
→ `save_models.py` içinde XLM-RoBERTa Large için batch_size=4 yap.

**Model klasörü bulunamıyor:**
→ `save_models.py` çalıştırarak modelleri yeniden eğit/kaydet.
