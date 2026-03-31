"""
ToxiScope — Model Evaluation Script
Generates confusion matrices, ROC curves, F1 reports, and training curves
Ocean Blue & White color theme
"""

import os
import json
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.metrics import (
    f1_score, roc_auc_score, hamming_loss,
    classification_report, multilabel_confusion_matrix,
    roc_curve, auc, average_precision_score
)
from transformers import RobertaTokenizer, RobertaForSequenceClassification
from torch.utils.data import Dataset, DataLoader
import warnings
warnings.filterwarnings("ignore")


# ── Config ─────────────────────────────────────────────────────────────────────
LABEL_COLUMNS = [
    "hate_speech", "cyberbullying", "threat",
    "sarcasm_aggression", "racism", "sexism",
    "self_harm_signal", "safe"
]
LABEL_DISPLAY = [
    "Hate Speech", "Cyberbullying", "Threat",
    "Sarcasm/Aggression", "Racism", "Sexism",
    "Self-Harm Signal", "Safe ✅"
]
MODEL_PATH  = "./models/toxiscope_balanced"
REPORTS_DIR = "reports"
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_LEN     = 128
BATCH_SIZE  = 16

# ── Ocean Blue Palette ─────────────────────────────────────────────────────────
OCEAN = {
    "dark":    "#003F5C",
    "mid":     "#006994",
    "base":    "#0096C7",
    "light":   "#48CAE4",
    "pale":    "#ADE8F4",
    "bg":      "#EAF6FB",
    "white":   "#F0F8FF",
    "danger":  "#C8273C",
    "warning": "#F4A124",
    "safe":    "#00A86B",
}

def set_ocean_style():
    plt.rcParams.update({
        "figure.facecolor":  OCEAN["white"],
        "axes.facecolor":    OCEAN["bg"],
        "axes.edgecolor":    OCEAN["light"],
        "axes.labelcolor":   OCEAN["dark"],
        "axes.titlecolor":   OCEAN["dark"],
        "xtick.color":       OCEAN["mid"],
        "ytick.color":       OCEAN["mid"],
        "text.color":        OCEAN["dark"],
        "grid.color":        OCEAN["pale"],
        "grid.linestyle":    "--",
        "grid.alpha":        0.6,
        "font.family":       "DejaVu Sans",
    })

set_ocean_style()


# ── Dataset ────────────────────────────────────────────────────────────────────
class ToxiDataset(Dataset):
    def __init__(self, df, tokenizer):
        self.texts  = df["text"].tolist()
        self.labels = df[LABEL_COLUMNS].values.astype(np.float32)
        self.tok    = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tok(
            self.texts[idx],
            max_length=MAX_LEN,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(),
            "attention_mask": enc["attention_mask"].squeeze(),
            "labels":         torch.tensor(self.labels[idx])
        }


# ── Get Predictions ────────────────────────────────────────────────────────────
def get_predictions(model, loader, device):
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            ids   = batch["input_ids"].to(device)
            mask  = batch["attention_mask"].to(device)
            lbls  = batch["labels"]
            out   = model(input_ids=ids, attention_mask=mask)
            probs = torch.sigmoid(out.logits).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(lbls.numpy())

    return np.vstack(all_probs), np.vstack(all_labels)


# ── 1. Print Classification Report ────────────────────────────────────────────
def print_classification_report(y_true, y_pred_bin, save_path):
    report = classification_report(
        y_true, y_pred_bin,
        target_names=LABEL_DISPLAY,
        zero_division=0
    )
    print("\n📊 Classification Report:")
    print(report)

    macro_f1 = f1_score(y_true, y_pred_bin, average="macro",  zero_division=0)
    micro_f1 = f1_score(y_true, y_pred_bin, average="micro",  zero_division=0)
    h_loss   = hamming_loss(y_true, y_pred_bin)
    try:
        roc      = roc_auc_score(y_true, y_pred_bin, average="macro")
    except Exception:
        roc = 0.0

    summary = (
        f"ToxiScope — Evaluation Summary\n"
        f"{'='*40}\n"
        f"Macro F1:      {macro_f1:.4f}\n"
        f"Micro F1:      {micro_f1:.4f}\n"
        f"ROC AUC:       {roc:.4f}\n"
        f"Hamming Loss:  {h_loss:.4f}\n\n"
        f"{report}"
    )

    with open(save_path, "w") as f:
        f.write(summary)
    print(f"✅ Report saved → {save_path}")
    return macro_f1, micro_f1, roc, h_loss


# ── 2. Confusion Matrices (one per label) ─────────────────────────────────────
def plot_confusion_matrices(y_true, y_pred_bin, save_path):
    cms   = multilabel_confusion_matrix(y_true, y_pred_bin)
    n     = len(LABEL_DISPLAY)
    ncols = 4
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(ncols * 4, nrows * 3.6))
    fig.suptitle("ToxiScope — Confusion Matrices per Label",
                 fontsize=15, fontweight="bold", color=OCEAN["dark"], y=1.01)

    axes_flat = axes.flatten()

    for i, (cm, label) in enumerate(zip(cms, LABEL_DISPLAY)):
        ax = axes_flat[i]
        sns.heatmap(
            cm, annot=True, fmt="d", ax=ax,
            cmap=sns.light_palette(OCEAN["base"], as_cmap=True),
            linewidths=1, linecolor="white",
            xticklabels=["Pred: No", "Pred: Yes"],
            yticklabels=["True: No", "True: Yes"],
            cbar=False
        )
        tn, fp, fn, tp = cm.ravel()
        prec = tp / (tp + fp + 1e-9)
        rec  = tp / (tp + fn + 1e-9)
        ax.set_title(f"{label}\nP={prec:.2f}  R={rec:.2f}",
                     fontsize=9, color=OCEAN["dark"], fontweight="bold")
        ax.tick_params(labelsize=8)

    # Hide unused axes
    for j in range(i + 1, len(axes_flat)):
        axes_flat[j].set_visible(False)

    plt.tight_layout()
    fig.patch.set_facecolor(OCEAN["white"])
    plt.savefig(save_path, dpi=150, bbox_inches="tight",
                facecolor=OCEAN["white"])
    plt.close()
    print(f"✅ Confusion matrices saved → {save_path}")


# ── 3. ROC Curves ──────────────────────────────────────────────────────────────
def plot_roc_curves(y_true, y_probs, save_path):
    colors = [
        OCEAN["dark"], OCEAN["mid"], OCEAN["base"], OCEAN["light"],
        "#1A6B3C", "#C8273C", "#8B4513", "#7B2D8B"
    ]

    fig, ax = plt.subplots(figsize=(9, 7))

    for i, (label, color) in enumerate(zip(LABEL_DISPLAY, colors)):
        if y_true[:, i].sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(y_true[:, i], y_probs[:, i])
        roc_auc_val = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, lw=2,
                label=f"{label}  (AUC = {roc_auc_val:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Random")
    ax.fill_between([0, 1], [0, 1], alpha=0.04, color=OCEAN["light"])
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ToxiScope — ROC Curves per Label",
                 fontsize=14, fontweight="bold", color=OCEAN["dark"])
    ax.legend(loc="lower right", fontsize=8.5,
              framealpha=0.9, edgecolor=OCEAN["light"])
    ax.grid(True, alpha=0.4)
    fig.patch.set_facecolor(OCEAN["white"])
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight",
                facecolor=OCEAN["white"])
    plt.close()
    print(f"✅ ROC curves saved → {save_path}")


# ── 4. Per-Label F1 Bar Chart ─────────────────────────────────────────────────
def plot_f1_per_label(y_true, y_pred_bin, save_path):
    f1_scores = f1_score(y_true, y_pred_bin, average=None, zero_division=0)

    colors = [OCEAN["danger"] if s < 0.5
              else OCEAN["warning"] if s < 0.7
              else OCEAN["base"]
              for s in f1_scores]

    fig, ax = plt.subplots(figsize=(11, 5))
    bars = ax.bar(LABEL_DISPLAY, f1_scores, color=colors,
                  edgecolor="white", linewidth=1.2, width=0.65)

    for bar, score in zip(bars, f1_scores):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.015,
                f"{score:.3f}", ha="center", va="bottom",
                fontsize=10, fontweight="bold", color=OCEAN["dark"])

    ax.axhline(y=0.7, color=OCEAN["mid"], linestyle="--",
               linewidth=1.2, alpha=0.7, label="Target F1 = 0.70")
    ax.set_ylim(0, 1.12)
    ax.set_title("ToxiScope — F1 Score per Toxicity Dimension",
                 fontsize=14, fontweight="bold", color=OCEAN["dark"])
    ax.set_ylabel("F1 Score", fontsize=12)
    ax.tick_params(axis="x", rotation=30, labelsize=10)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.4)
    fig.patch.set_facecolor(OCEAN["white"])
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight",
                facecolor=OCEAN["white"])
    plt.close()
    print(f"✅ F1 bar chart saved → {save_path}")


# ── 5. Training Curves ─────────────────────────────────────────────────────────
def plot_training_curves(history_path, save_path):
    if not os.path.exists(history_path):
        print(f"⚠️  Training history not found at {history_path}, skipping.")
        return

    history = pd.read_csv(history_path)
    epochs  = history["epoch"].tolist()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    fig.suptitle("ToxiScope — Training History",
                 fontsize=14, fontweight="bold", color=OCEAN["dark"])

    # Loss
    axes[0].plot(epochs, history["train_loss"], color=OCEAN["mid"],
                 marker="o", linewidth=2.2, label="Train Loss")
    axes[0].plot(epochs, history["val_loss"],   color=OCEAN["danger"],
                 marker="s", linewidth=2.2, linestyle="--", label="Val Loss")
    axes[0].set_title("Loss", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    # F1
    axes[1].plot(epochs, history["macro_f1"], color=OCEAN["base"],
                 marker="o", linewidth=2.2, label="Macro F1")
    axes[1].plot(epochs, history["micro_f1"], color=OCEAN["dark"],
                 marker="s", linewidth=2.2, linestyle="--", label="Micro F1")
    axes[1].set_title("F1 Score", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("F1")
    axes[1].legend()
    axes[1].set_ylim(0, 1)

    # ROC AUC & Hamming
    axes[2].plot(epochs, history["roc_auc"], color=OCEAN["safe"],
                 marker="o", linewidth=2.2, label="ROC AUC")
    ax2 = axes[2].twinx()
    ax2.plot(epochs, history["hamming"], color=OCEAN["warning"],
             marker="^", linewidth=2.2, linestyle=":", label="Hamming Loss")
    ax2.set_ylabel("Hamming Loss", color=OCEAN["warning"], fontsize=10)
    ax2.tick_params(axis="y", labelcolor=OCEAN["warning"])
    axes[2].set_title("ROC AUC & Hamming Loss", fontweight="bold")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("ROC AUC", fontsize=10)
    axes[2].set_ylim(0, 1)

    lines1, labels1 = axes[2].get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    axes[2].legend(lines1 + lines2, labels1 + labels2, fontsize=9)

    for ax in axes:
        ax.grid(True, alpha=0.4)
        ax.set_facecolor(OCEAN["bg"])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.patch.set_facecolor(OCEAN["white"])
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight",
                facecolor=OCEAN["white"])
    plt.close()
    print(f"✅ Training curves saved → {save_path}")


# ── 6. Score Distribution per Label ───────────────────────────────────────────
def plot_score_distributions(y_probs, y_true, save_path):
    n     = len(LABEL_DISPLAY)
    ncols = 4
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(ncols * 3.8, nrows * 3.2))
    fig.suptitle("ToxiScope — Predicted Score Distributions per Label",
                 fontsize=13, fontweight="bold", color=OCEAN["dark"])

    axes_flat = axes.flatten()

    for i, label in enumerate(LABEL_DISPLAY):
        ax    = axes_flat[i]
        pos   = y_probs[y_true[:, i] == 1, i]
        neg   = y_probs[y_true[:, i] == 0, i]

        ax.hist(neg, bins=30, alpha=0.65, color=OCEAN["base"],
                label="Not toxic", density=True)
        ax.hist(pos, bins=30, alpha=0.65, color=OCEAN["danger"],
                label="Toxic",     density=True)
        ax.axvline(0.5, color=OCEAN["dark"], linestyle="--",
                   linewidth=1.2, label="Threshold")
        ax.set_title(label, fontsize=9, fontweight="bold")
        ax.legend(fontsize=7)
        ax.set_xlabel("Score", fontsize=8)

    for j in range(i + 1, len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.patch.set_facecolor(OCEAN["white"])
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight",
                facecolor=OCEAN["white"])
    plt.close()
    print(f"✅ Score distributions saved → {save_path}")


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    print(f"🖥️  Device: {DEVICE}")
    os.makedirs(REPORTS_DIR, exist_ok=True)

   
    
    # Load model
    print("🔄 Loading model...")

    tokenizer = RobertaTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True
      )

    model = RobertaForSequenceClassification.from_pretrained(
    MODEL_PATH,
    local_files_only=True
    )

    model.to(DEVICE)
    model.eval()

    print("✅ Model loaded.")


    # Load test data
    print("📂 Loading test data...")
    test_df = pd.read_csv("data/processed/test.csv")
    test_ds = ToxiDataset(test_df, tokenizer)
    test_dl = DataLoader(test_ds, batch_size=BATCH_SIZE,
                         shuffle=False, num_workers=0)

    # Get predictions
    print("🔍 Running inference on test set...")
    y_probs, y_true = get_predictions(model, test_dl, DEVICE)
    y_pred_bin      = (y_probs > 0.5).astype(int)

    print(f"   Test samples: {len(y_true):,}")

    # ── Generate all plots ─────────────────────────────────────────────────────
    print("\n📊 Generating evaluation reports...\n")

    macro_f1, micro_f1, roc, h_loss = print_classification_report(
        y_true, y_pred_bin,
        save_path=f"{REPORTS_DIR}/classification_report.txt"
    )

    plot_confusion_matrices(
        y_true, y_pred_bin,
        save_path=f"{REPORTS_DIR}/confusion_matrices.png"
    )

    plot_roc_curves(
        y_true, y_probs,
        save_path=f"{REPORTS_DIR}/roc_curves.png"
    )

    plot_f1_per_label(
        y_true, y_pred_bin,
        save_path=f"{REPORTS_DIR}/f1_per_label.png"
    )

    plot_training_curves(
        history_path=f"{REPORTS_DIR}/training_history.csv",
        save_path=f"{REPORTS_DIR}/training_curves.png"
    )

    plot_score_distributions(
        y_probs, y_true,
        save_path=f"{REPORTS_DIR}/score_distributions.png"
    )

    # ── Final Summary ──────────────────────────────────────────────────────────
    print("\n" + "=" * 45)
    print("🏆 ToxiScope — Final Evaluation Summary")
    print("=" * 45)
    print(f"  Macro F1:      {macro_f1:.4f}")
    print(f"  Micro F1:      {micro_f1:.4f}")
    print(f"  ROC AUC:       {roc:.4f}")
    print(f"  Hamming Loss:  {h_loss:.4f}")
    print("=" * 45)
    print(f"\n📁 All plots saved in → {REPORTS_DIR}/")
    print("   confusion_matrices.png")
    print("   roc_curves.png")
    print("   f1_per_label.png")
    print("   training_curves.png")
    print("   score_distributions.png")
    print("   classification_report.txt")


if __name__ == "__main__":
    main()
