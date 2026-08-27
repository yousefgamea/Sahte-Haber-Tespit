"""
save_models.py
Eğitilmiş modelleri 'models/' klasörüne kaydeder.
VS Code'da çalıştır: python save_models.py
"""

import torch
import os
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from sklearn.model_selection import train_test_split
import pandas as pd

DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODELS_DIR = "./models"
MAX_LEN    = 128
os.makedirs(MODELS_DIR, exist_ok=True)

# ── VERİYİ YÜKLE ─────────────────────────────────────────────────
print("Veri yükleniyor...")

tr_df = pd.read_csv("turkish_news.csv", encoding="latin-1")
tr_clean = pd.DataFrame({
    "text":     tr_df.iloc[:, 0].astype(str),
    "label":    tr_df.iloc[:, 4].replace("FAKE (Muhtemel)", "FAKE").map({"FAKE": 1, "REAL": 0}),
    "language": "tr"
})
fake_en = pd.read_csv("Fake.csv")
true_en = pd.read_csv("True.csv")
en_clean = pd.concat([
    pd.DataFrame({"text": fake_en["title"].astype(str), "label": 1, "language": "en"}).sample(1000, random_state=42),
    pd.DataFrame({"text": true_en["title"].astype(str), "label": 0, "language": "en"}).sample(1000, random_state=42)
], ignore_index=True)
es_df = pd.read_csv("spanish_news.csv", encoding="latin-1")
es_clean = pd.DataFrame({
    "text":     es_df["texto"].astype(str),
    "label":    es_df["clase"].map({"fake": 1, "real": 0}),
    "language": "es"
})
df = pd.concat([tr_clean, en_clean, es_clean], ignore_index=True)
df = df.dropna(subset=["text", "label"])
df["label"] = df["label"].astype(int)

train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["label"])
train_df = train_df.reset_index(drop=True)
print(f"Train: {len(train_df)} | Test: {len(test_df)} | Device: {DEVICE}\n")


# ── DATASET ───────────────────────────────────────────────────────
class NewsDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=128):
        self.texts     = texts
        self.labels    = labels
        self.tokenizer = tokenizer
        self.max_len   = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            str(self.texts[idx]),
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(),
            "attention_mask": enc["attention_mask"].squeeze(),
            "label":          torch.tensor(self.labels[idx], dtype=torch.long)
        }


# ── EĞİT VE KAYDET ────────────────────────────────────────────────
def train_and_save(model_id, save_dir, epochs=3, batch_size=16, lr=2e-5):
    print(f"\n{'='*50}")
    print(f"  Model: {model_id}")
    print(f"  Kaydedilecek yer: {save_dir}")
    print(f"{'='*50}")

    tokenizer    = AutoTokenizer.from_pretrained(model_id)
    train_loader = DataLoader(
        NewsDataset(train_df["text"].tolist(), train_df["label"].tolist(), tokenizer),
        batch_size=batch_size, shuffle=True
    )

    model = AutoModelForSequenceClassification.from_pretrained(model_id, num_labels=2)
    model = model.to(DEVICE)
    optimizer = AdamW(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for i, batch in enumerate(train_loader):
            optimizer.zero_grad()
            out = model(
                input_ids=batch["input_ids"].to(DEVICE),
                attention_mask=batch["attention_mask"].to(DEVICE),
                labels=batch["label"].to(DEVICE)
            )
            out.loss.backward()
            optimizer.step()
            total_loss += out.loss.item()
        print(f"  Epoch {epoch+1}/{epochs} | Loss: {total_loss/len(train_loader):.4f}")

    # Kaydet
    os.makedirs(save_dir, exist_ok=True)
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    print(f"  ✅ Kaydedildi: {save_dir}")

    del model
    torch.cuda.empty_cache()


# ── TÜM MODELLERİ EĞİT ────────────────────────────────────────────
models_to_train = [
    ("distilbert-base-multilingual-cased", os.path.join(MODELS_DIR, "distilbert"), 3, 16, 2e-5),
    ("bert-base-multilingual-cased",       os.path.join(MODELS_DIR, "mbert"),      3, 16, 2e-5),
    ("xlm-roberta-base",                   os.path.join(MODELS_DIR, "xlmr_base"),  3, 16, 2e-5),
    ("xlm-roberta-large",                  os.path.join(MODELS_DIR, "xlmr_large"), 3,  8, 1e-5),
    ("roberta-base",                       os.path.join(MODELS_DIR, "roberta"),    3, 16, 2e-5),
]

for model_id, save_dir, epochs, batch, lr in models_to_train:
    if os.path.exists(save_dir):
        print(f"\n⏭️  {model_id} zaten mevcut, atlanıyor: {save_dir}")
        continue
    train_and_save(model_id, save_dir, epochs, batch, lr)

print("\n\n✅ Tüm modeller kaydedildi!")
print(f"   Klasör: {os.path.abspath(MODELS_DIR)}")
print("   Şimdi app.py'yi çalıştırabilirsiniz: python app.py")
