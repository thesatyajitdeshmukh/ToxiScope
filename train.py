import os
import json
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from transformers import RobertaTokenizer, RobertaForSequenceClassification, get_linear_schedule_with_warmup
from torch.optim import AdamW
from sklearn.metrics import f1_score, roc_auc_score, hamming_loss
import warnings
warnings.filterwarnings("ignore")

# CONFIG
LABEL_COLUMNS = [
    "hate_speech", "cyberbullying", "threat",
    "sarcasm_aggression", "racism", "sexism",
    "self_harm_signal", "safe"
]

MODEL_NAME = "distilroberta-base"
MAX_LEN = 96   # ⚡ balanced
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESULTS_FILE = "reports/training_results.txt"


# DATASET
class ToxiDataset(Dataset):
    def __init__(self, df, tokenizer):
        self.texts = df["text"].tolist()
        self.labels = df[LABEL_COLUMNS].values.astype(np.float32)
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            max_length=MAX_LEN,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        return {
            "input_ids": enc["input_ids"].squeeze(),
            "attention_mask": enc["attention_mask"].squeeze(),
            "labels": torch.tensor(self.labels[idx], dtype=torch.float32)
        }


# TRAIN
def train_one_epoch(model, loader, optimizer, scheduler):
    model.train()
    total_loss = 0

    for i, batch in enumerate(loader):
        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        labels = batch["labels"].to(DEVICE)

        optimizer.zero_grad()
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

        loss = outputs.loss
        loss.backward()

        optimizer.step()
        scheduler.step()

        total_loss += loss.item()

        if i % 30 == 0:
            print(f"Batch {i}/{len(loader)} | Loss: {loss.item():.4f}")

    return total_loss / len(loader)


# EVALUATE
def evaluate(model, loader):
    model.eval()
    all_preds, all_labels = [], []
    total_loss = 0

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            total_loss += outputs.loss.item()

            probs = torch.sigmoid(outputs.logits).cpu().numpy()
            all_preds.append(probs)
            all_labels.append(labels.cpu().numpy())

    all_preds = np.vstack(all_preds)
    all_labels = np.vstack(all_labels)

    preds = (all_preds > 0.35).astype(int)  # ⚡ tuned threshold

    macro_f1 = f1_score(all_labels, preds, average="macro", zero_division=0)
    micro_f1 = f1_score(all_labels, preds, average="micro", zero_division=0)
    h_loss = hamming_loss(all_labels, preds)

    try:
        roc_auc = roc_auc_score(all_labels, all_preds, average="macro")
    except:
        roc_auc = 0.0

    return {
        "val_loss": total_loss / len(loader),
        "macro_f1": macro_f1,
        "micro_f1": micro_f1,
        "hamming": h_loss,
        "roc_auc": roc_auc
    }


# TRAIN MODEL
def train_model(train_df, val_df, tokenizer):
    print("\n🚀 Balanced Training Mode...")

    batch_size = 8
    epochs = 2   # ⚡ balanced
    lr = 2e-5

    # ⚡ Medium dataset
    train_df = train_df.sample(min(3000, len(train_df)), random_state=42)
    val_df = val_df.sample(min(800, len(val_df)), random_state=42)

    train_ds = ToxiDataset(train_df, tokenizer)
    val_ds = ToxiDataset(val_df, tokenizer)

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=batch_size)

    model = RobertaForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABEL_COLUMNS),
        problem_type="multi_label_classification"
    ).to(DEVICE)

    optimizer = AdamW(model.parameters(), lr=lr)

    total_steps = len(train_dl) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, 0, total_steps)

    history = []

    for epoch in range(epochs):
        train_loss = train_one_epoch(model, train_dl, optimizer, scheduler)
        metrics = evaluate(model, val_dl)

        metrics["epoch"] = epoch + 1
        metrics["train_loss"] = train_loss
        history.append(metrics)

        print(f"\nEpoch {epoch+1}/{epochs}")
        print(f"Loss: {train_loss:.4f} | Macro F1: {metrics['macro_f1']:.4f}")

    # SAVE MODEL
    os.makedirs("models", exist_ok=True)
    model.save_pretrained("models/toxiscope_balanced")
    tokenizer.save_pretrained("models/toxiscope_balanced")

    print("✅ Model saved!")

    # SAVE LOG
    os.makedirs("reports", exist_ok=True)

    with open(RESULTS_FILE, "w") as f:
        f.write("ToxiScope — Balanced Training Results\n")
        f.write("=" * 40 + "\n")
        for h in history:
            f.write(f"Epoch {h['epoch']} | "
                    f"train_loss={h['train_loss']:.4f}, "
                    f"macro_f1={h['macro_f1']:.4f}, "
                    f"roc_auc={h['roc_auc']:.4f}\n")

    pd.DataFrame(history).to_csv("reports/training_history.csv", index=False)

    print("✅ Logs saved!")

    return model, history


# MAIN
if __name__ == "__main__":
    print("📂 Loading data...")

    train_df = pd.read_csv("data/processed/train_split.csv")
    val_df = pd.read_csv("data/processed/val.csv")

    train_df = train_df.rename(columns={"comment_text": "text"})
    val_df = val_df.rename(columns={"comment_text": "text"})

    def map_labels(df):
        df["hate_speech"] = df.get("identity_hate", 0)
        df["cyberbullying"] = df.get("insult", 0)
        df["threat"] = df.get("threat", 0)
        df["sarcasm_aggression"] = df.get("toxic", 0)
        df["racism"] = df.get("identity_hate", 0)
        df["sexism"] = df.get("obscene", 0)
        df["self_harm_signal"] = 0
        df["safe"] = 1 - df.get("toxic", 0)
        return df

    train_df = map_labels(train_df)
    val_df = map_labels(val_df)

    tokenizer = RobertaTokenizer.from_pretrained(MODEL_NAME)

    model, history = train_model(train_df, val_df, tokenizer)

    print("\n🎉 Balanced Training Complete!")