"""
ToxiScope — Prediction & SHAP Explainability
"""

import torch
import numpy as np
import shap
from transformers import RobertaTokenizer, RobertaForSequenceClassification
import warnings
warnings.filterwarnings("ignore")


# ── Config ─────────────────────────────────────────────────────────────────────
LABEL_COLUMNS = [
    "Hate Speech", "Cyberbullying", "Threat",
    "Sarcasm/Aggression", "Racism", "Sexism",
    "Self-Harm Signal", "Safe ✅"
]

WEIGHTS = {
    "Threat":             1.0,
    "Self-Harm Signal":   1.0,
    "Hate Speech":        0.9,
    "Racism":             0.8,
    "Cyberbullying":      0.7,
    "Sexism":             0.7,
    "Sarcasm/Aggression": 0.4,
    "Safe ✅":            0.0
}

MODEL_PATH = "models/roberta_toxiscope"
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Load Model ─────────────────────────────────────────────────────────────────
_tokenizer = None
_model     = None

def load_model():
    global _tokenizer, _model
    if _tokenizer is None:
        print("🔄 Loading model...")
        _tokenizer = RobertaTokenizer.from_pretrained(MODEL_PATH)
        _model     = RobertaForSequenceClassification.from_pretrained(MODEL_PATH)
        _model.to(DEVICE)
        _model.eval()
        print("✅ Model loaded.")
    return _tokenizer, _model


# ── Predict ────────────────────────────────────────────────────────────────────
def predict(text: str) -> dict:
    tokenizer, model = load_model()
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=128,
        padding=True
    )
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    probs = torch.sigmoid(outputs.logits).squeeze().cpu().tolist()
    if isinstance(probs, float):
        probs = [probs]

    return {LABEL_COLUMNS[i]: round(probs[i], 4) for i in range(len(LABEL_COLUMNS))}


# ── Severity Score ─────────────────────────────────────────────────────────────
def compute_severity(predictions: dict) -> float:
    score = sum(predictions[k] * WEIGHTS.get(k, 0) for k in predictions)
    return round(min(score * 100, 100), 2)


def severity_label(score: float) -> str:
    if score >= 75:
        return f"🔴 HIGH RISK — {score}/100"
    elif score >= 40:
        return f"🟠 MODERATE RISK — {score}/100"
    elif score >= 10:
        return f"🟡 LOW RISK — {score}/100"
    else:
        return f"🟢 SAFE — {score}/100"


# ── SHAP Explainability ────────────────────────────────────────────────────────
def get_shap_html(text: str, top_label_idx: int = 0) -> str:
    """
    Returns an HTML string with SHAP token-level highlights
    for the most toxic predicted label.
    """
    tokenizer, model = load_model()

    def predict_proba(texts):
        enc = tokenizer(
            list(texts),
            return_tensors="pt",
            truncation=True,
            max_length=64,
            padding=True
        )
        enc = {k: v.to(DEVICE) for k, v in enc.items()}
        with torch.no_grad():
            out = model(**enc)
        return torch.sigmoid(out.logits).cpu().numpy()

    # Use SHAP's text masker
    masker    = shap.maskers.Text(tokenizer)
    explainer = shap.Explainer(predict_proba, masker, output_names=LABEL_COLUMNS)

    shap_values = explainer([text], max_evals=100, batch_size=4)

    # Build color-coded HTML manually for reliability
    tokens = tokenizer.tokenize(text)
    values = shap_values.values[0, :len(tokens), top_label_idx]

    html_parts = [
        "<div style='font-family: monospace; font-size: 14px; "
        "line-height: 2; padding: 10px; "
        "background: #F0F8FF; border-radius: 8px; "
        "border: 1px solid #48CAE4;'>"
    ]

    max_abs = max(abs(values)) if len(values) > 0 else 1e-6

    for token, val in zip(tokens, values):
        intensity = min(abs(val) / (max_abs + 1e-9), 1.0)
        word = token.replace("Ġ", " ").replace("▁", " ")
        if val > 0.01:
            r = int(255 * intensity)
            color = f"rgba({r}, 50, 50, {0.2 + intensity * 0.6})"
        elif val < -0.01:
            b = int(200 * intensity)
            color = f"rgba(0, 100, {b}, {0.2 + intensity * 0.6})"
        else:
            color = "transparent"

        html_parts.append(
            f"<span style='background:{color}; padding:2px 4px; "
            f"border-radius:3px; margin:1px;' "
            f"title='SHAP: {val:.4f}'>{word}</span>"
        )

    html_parts.append("</div>")
    html_parts.append(
        f"<p style='font-size:11px; color:#666; margin-top:4px;'>"
        f"🔵 Blue = reduces toxicity &nbsp;|&nbsp; 🔴 Red = increases toxicity</p>"
    )
    return "".join(html_parts)


# ── Quick CLI Test ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    sample = "You are absolutely disgusting and should disappear forever."
    print(f"Input: {sample}\n")
    preds    = predict(sample)
    severity = compute_severity(preds)
    print("Predictions:")
    for k, v in preds.items():
        bar = "█" * int(v * 20)
        print(f"  {k:<22} {bar:<20} {v:.4f}")
    print(f"\nSeverity: {severity_label(severity)}")
