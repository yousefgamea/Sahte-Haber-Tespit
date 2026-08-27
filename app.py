"""
app.py — Fake News Detector Flask API
Çalıştırmak için: python app.py
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import os
import json
from transformers import AutoTokenizer, AutoModelForSequenceClassification

app = Flask(__name__)
CORS(app)  # Web sayfasının erişimine izin ver

# ── AYARLAR ──────────────────────────────────────────────────────
MODELS_DIR = "./models"   # Eğitilmiş modellerin bulunduğu klasör
MAX_LEN    = 128
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── MODEL LİSTESİ ────────────────────────────────────────────────
MODEL_CONFIGS = [
    {
        "name":     "DistilBERT",
        "model_id": "distilbert-base-multilingual-cased",
        "dir":      os.path.join(MODELS_DIR, "distilbert"),
        "color":    "#1D9E75"
    },
    {
        "name":     "mBERT",
        "model_id": "bert-base-multilingual-cased",
        "dir":      os.path.join(MODELS_DIR, "mbert"),
        "color":    "#185FA5"
    },
    {
        "name":     "XLM-RoBERTa Base",
        "model_id": "xlm-roberta-base",
        "dir":      os.path.join(MODELS_DIR, "xlmr_base"),
        "color":    "#534AB7"
    },
    {
        "name":     "XLM-RoBERTa Large",
        "model_id": "xlm-roberta-large",
        "dir":      os.path.join(MODELS_DIR, "xlmr_large"),
        "color":    "#993C1D"
    },
    {
        "name":     "RoBERTa Base",
        "model_id": "roberta-base",
        "dir":      os.path.join(MODELS_DIR, "roberta"),
        "color":    "#854F0B"
    },
]

# ── MODELLERİ YÜKLE ──────────────────────────────────────────────
print(f"\n{'='*50}")
print(f"  Fake News Detector API Başlatılıyor")
print(f"  Cihaz: {DEVICE}")
print(f"{'='*50}\n")

loaded_models = []

for cfg in MODEL_CONFIGS:
    model_path = cfg["dir"] if os.path.exists(cfg["dir"]) else cfg["model_id"]
    try:
        print(f"  Yükleniyor: {cfg['name']} ({model_path})")
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model     = AutoModelForSequenceClassification.from_pretrained(
                        model_path, num_labels=2)
        model     = model.to(DEVICE)
        model.eval()
        loaded_models.append({
            "name":      cfg["name"],
            "color":     cfg["color"],
            "tokenizer": tokenizer,
            "model":     model
        })
        print(f"  ✅ {cfg['name']} yüklendi")
    except Exception as e:
        print(f"  ❌ {cfg['name']} yüklenemedi: {e}")

print(f"\n  Toplam {len(loaded_models)}/{len(MODEL_CONFIGS)} model yüklendi.")
print(f"{'='*50}\n")


# ── TAHMİN FONKSİYONU ────────────────────────────────────────────
def predict_single(model_cfg, text):
    """Tek bir model ile tahmin yap."""
    tokenizer = model_cfg["tokenizer"]
    model     = model_cfg["model"]

    inputs = tokenizer(
        text,
        max_length=MAX_LEN,
        padding="max_length",
        truncation=True,
        return_tensors="pt"
    )
    input_ids      = inputs["input_ids"].to(DEVICE)
    attention_mask = inputs["attention_mask"].to(DEVICE)

    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        probs   = torch.softmax(outputs.logits, dim=1)
        pred    = torch.argmax(probs, dim=1).item()
        conf    = probs[0][pred].item()

    # 0 = REAL, 1 = FAKE
    return {
        "name":    model_cfg["name"],
        "color":   model_cfg["color"],
        "verdict": "FAKE" if pred == 1 else "REAL",
        "score":   conf,
        "fake_prob": probs[0][1].item(),
        "real_prob": probs[0][0].item()
    }


# ── ROUTES ───────────────────────────────────────────────────────
@app.route("/", methods=["GET"])
def index():
    return jsonify({
        "status":  "ok",
        "message": "Fake News Detector API",
        "models":  [m["name"] for m in loaded_models],
        "device":  str(DEVICE)
    })


@app.route("/predict", methods=["POST"])
def predict():
    """
    POST /predict
    Body: { "text": "...", "lang": "tr" }
    """
    data = request.get_json()
    if not data or "text" not in data:
        return jsonify({"error": "text alanı gerekli"}), 400

    text = data.get("text", "").strip()
    lang = data.get("lang", "tr")

    if not text:
        return jsonify({"error": "Metin boş olamaz"}), 400
    if len(text) > 5000:
        return jsonify({"error": "Metin çok uzun (max 5000 karakter)"}), 400
    if not loaded_models:
        return jsonify({"error": "Hiç model yüklü değil"}), 500

    # ── Tüm modellerle tahmin yap ─────────────────────────────────
    model_scores = []
    fake_votes   = 0

    for m in loaded_models:
        result = predict_single(m, text)
        model_scores.append(result)
        if result["verdict"] == "FAKE":
            fake_votes += 1

    # ── Çoğunluk oylaması ────────────────────────────────────────
    is_fake   = fake_votes > len(loaded_models) / 2
    avg_conf  = sum(
        r["fake_prob"] if is_fake else r["real_prob"]
        for r in model_scores
    ) / len(model_scores)

    return jsonify({
        "isFake":      is_fake,
        "conf":        round(avg_conf, 4),
        "fakeVotes":   fake_votes,
        "totalModels": len(loaded_models),
        "modelScores": [
            {
                "name":    r["name"],
                "color":   r["color"],
                "score":   round(r["fake_prob"] if is_fake else r["real_prob"], 4),
                "verdict": r["verdict"]
            }
            for r in model_scores
        ],
        "lang": lang,
        "text": text[:200] + ("..." if len(text) > 200 else "")
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status":        "healthy",
        "models_loaded": len(loaded_models),
        "device":        str(DEVICE)
    })


# ── ÇALIŞTIR ─────────────────────────────────────────────────────
if __name__ == "__main__":
    print("  Sunucu başlatılıyor: http://localhost:5000")
    print("  Web sayfasını açın:  index.html\n")
    app.run(host="0.0.0.0", port=5000, debug=False)
