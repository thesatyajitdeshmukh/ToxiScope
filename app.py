"""
ToxiScope — Gradio Application
Ocean Blue & White Theme
No external LLM API required
"""

import gradio as gr
import plotly.graph_objects as go
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import RobertaTokenizer, RobertaForSequenceClassification
import torch

MODEL_PATH = "models/toxiscope_balanced"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LABELS = [
    "hate_speech", "cyberbullying", "threat",
    "sarcasm_aggression", "racism", "sexism",
    "self_harm_signal", "safe"
]

tokenizer = RobertaTokenizer.from_pretrained(MODEL_PATH)
model = RobertaForSequenceClassification.from_pretrained(MODEL_PATH).to(DEVICE)
model.eval()

def predict(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=96).to(DEVICE)

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.sigmoid(outputs.logits).cpu().numpy()[0]

    return {label: float(probs[i]) for i, label in enumerate(LABELS)}

def compute_severity(preds):
    return sum(preds.values()) / len(preds)

def severity_label(score):
    if score > 0.6:
        return "🔴 High Toxicity"
    elif score > 0.3:
        return "🟡 Moderate Toxicity"
    else:
        return "🟢 Low Toxicity"

# ── Ocean Blue Theme ───────────────────────────────────────────────────────────
ocean_theme = gr.themes.Default(
    primary_hue="cyan",
    secondary_hue="blue",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("DM Sans")],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono")],
).set(
    # Buttons
    button_primary_background_fill        = "#006994",
    button_primary_background_fill_hover  = "#0096C7",
    button_primary_text_color             = "#ffffff",
    button_secondary_background_fill      = "#E0F4FF",
    button_secondary_text_color           = "#003F5C",

    # Blocks
    block_title_text_color    = "#003F5C",
    block_label_text_color    = "#006994",
    block_background_fill     = "#FFFFFF",
    block_border_color        = "#ADE8F4",
    block_shadow              = "0 2px 12px rgba(0,105,148,0.10)",

    # Body
    body_background_fill      = "#EAF6FB",

    # Input
    input_background_fill     = "#F7FCFE",
    input_border_color        = "#48CAE4",
    input_border_color_focus  = "#0096C7",

    # Borders
    border_color_primary      = "#48CAE4",

    # Slider/Checkbox
    checkbox_background_color          = "#E0F4FF",
    checkbox_background_color_selected = "#006994",
)


# ── Plotly Bar Chart ───────────────────────────────────────────────────────────
def make_chart(predictions: dict) -> go.Figure:
    labels = list(predictions.keys())
    values = list(predictions.values())

    colors = []
    for v in values:
        if v >= 0.6:
            colors.append("#C8273C")        # danger red
        elif v >= 0.3:
            colors.append("#F4A124")        # warning orange
        else:
            colors.append("#0096C7")        # ocean blue

    fig = go.Figure(go.Bar(
        x=values,
        y=labels,
        orientation="h",
        marker=dict(color=colors, line=dict(color="#FFFFFF", width=0.8)),
        text=[f"{v:.3f}" for v in values],
        textposition="outside",
        textfont=dict(color="#003F5C", size=12, family="DM Sans"),
        hovertemplate="<b>%{y}</b><br>Score: %{x:.4f}<extra></extra>"
    ))

    fig.update_layout(
        title=dict(
            text="Toxicity Dimension Scores",
            font=dict(size=15, color="#003F5C", family="DM Sans"),
            x=0.02
        ),
        paper_bgcolor="#F0F8FF",
        plot_bgcolor="#EAF6FB",
        font=dict(color="#003F5C", size=12, family="DM Sans"),
        xaxis=dict(
            range=[0, 1.1],
            gridcolor="#C8E9F5",
            tickfont=dict(color="#005F80"),
            title="Score",
            zeroline=True,
            zerolinecolor="#48CAE4"
        ),
        yaxis=dict(
            gridcolor="#C8E9F5",
            tickfont=dict(color="#003F5C", size=12)
        ),
        margin=dict(l=10, r=60, t=50, b=30),
        height=360,
        hoverlabel=dict(bgcolor="#003F5C", font_color="white")
    )

    # Add threshold line at 0.5
    fig.add_vline(
        x=0.5,
        line_dash="dash",
        line_color="#006994",
        line_width=1.5,
        annotation_text="Threshold (0.5)",
        annotation_position="top",
        annotation_font=dict(color="#006994", size=10)
    )

    return fig


# ── Main Analysis Function ─────────────────────────────────────────────────────
def analyze(text):
    if not text.strip():
        return {}, "⚪ Enter text", None, None, "<p>No input</p>"

    predictions = predict(text)

    severity_score = compute_severity(predictions)
    severity = severity_label(severity_score)

    chart = make_chart(predictions)

    # PDF disabled
    pdf_path = None
     
     # SHAP (disabled)
    shap_html = """
    <div style='padding:10px; background:#EAF6FB;
    border-radius:8px; color:#555; font-size:12px;'>
    ℹ️ SHAP explanation is disabled in this  version
    </div>
    """ 
   

    return predictions, severity, chart, pdf_path, shap_html 

# ── Example Inputs ─────────────────────────────────────────────────────────────
EXAMPLES = [
    ["I hope you get what you deserve, you worthless piece of trash."],
    ["People from that country are all criminals and should be deported."],
    ["Thanks for your help today! Really appreciate the support. 😊"],
    ["If you post that again I will find you and make you regret it."],
    ["The meeting is at 3pm, don't forget to bring the report."],
]


# ── Gradio UI ──────────────────────────────────────────────────────────────────
CSS = """
#toxiscope-header {
    background: linear-gradient(135deg, #003F5C 0%, #006994 50%, #0096C7 100%);
    padding: 28px 32px 22px 32px;
    border-radius: 14px;
    margin-bottom: 6px;
    box-shadow: 0 4px 24px rgba(0,105,148,0.18);
}
#toxiscope-header h1 {
    color: #FFFFFF !important;
    font-size: 2.1em !important;
    font-weight: 800 !important;
    margin: 0 0 4px 0 !important;
    letter-spacing: -0.5px;
}
#toxiscope-header p {
    color: #ADE8F4 !important;
    font-size: 0.98em !important;
    margin: 0 !important;
}
.severity-box {
    font-size: 1.3em !important;
    font-weight: 700 !important;
    text-align: center !important;
    padding: 12px !important;
    border-radius: 10px !important;
    background: #EAF6FB !important;
    border: 2px solid #48CAE4 !important;
}
.analyze-btn {
    background: linear-gradient(90deg, #006994, #0096C7) !important;
    font-size: 1.05em !important;
    font-weight: 700 !important;
    height: 52px !important;
    border-radius: 10px !important;
}
footer { display: none !important; }
"""

with gr.Blocks(theme=ocean_theme, css=CSS, title="🔬 ToxiScope") as demo:

    # Header
    gr.HTML("""
    <div id="toxiscope-header">
        <h1>🔬 ToxiScope</h1>
        <p>Multi-Dimensional Toxicity Profiling & Severity Scoring Engine &nbsp;|&nbsp;
           Powered by Fine-tuned RoBERTa + SHAP Explainability</p>
    </div>
    """)

    with gr.Row():
        # Left Column — Input
        with gr.Column(scale=5):
            text_input = gr.Textbox(
                label="📝 Input Text",
                placeholder="Paste a tweet, Reddit post, comment, or any social media text here...",
                lines=6,
                max_lines=12,
            )
            with gr.Row():
                analyze_btn = gr.Button(
                    "🔍 Analyze Toxicity",
                    variant="primary",
                    size="lg",
                    elem_classes=["analyze-btn"]
                )
                clear_btn = gr.Button("🗑 Clear", variant="secondary", size="lg")

            gr.Examples(
                examples=EXAMPLES,
                inputs=text_input,
                label="💡 Try these examples",
            )

        # Right Column — Results
        with gr.Column(scale=4):
            severity_output = gr.Textbox(
                label="⚠️ Severity Assessment",
                interactive=False,
                elem_classes=["severity-box"]
            )
            label_output = gr.Label(
                label="📊 Toxicity Dimensions",
                num_top_classes=8
            )

    # Chart Row
    with gr.Row():
        chart_output = gr.Plot(label="📈 Visual Breakdown")

    # SHAP + Download Row
    with gr.Row():
     with gr.Column(scale=3):
        shap_output = gr.HTML(label="🔍 SHAP Word-Level Explanation")
    with gr.Column(scale=1):
        pdf_output = gr.File(
            label="📄 Download Audit Report",
            file_types=[".pdf"]
   )

    # Footer
    gr.HTML("""
    <div style="text-align:center; padding:16px 0 8px 0;
                color:#5a8fa8; font-size:12px; border-top:1px solid #ADE8F4; margin-top:8px;">
        <b>ToxiScope</b> &nbsp;|&nbsp; Built with 🤗 HuggingFace Transformers + Gradio &nbsp;|&nbsp;
        Responsible AI Project &nbsp;|&nbsp; <i>For research & educational use only</i>
    </div>
    """)

    # ── Event Handlers ─────────────────────────────────────────────────────────
    analyze_btn.click(
        fn=analyze,
        inputs=text_input,
        outputs=[label_output, severity_output, chart_output , shap_output]
    )

    clear_btn.click(
        fn=lambda: ("", {}, "", None, None, ""),
        outputs=[text_input, label_output, severity_output,
                 chart_output, pdf_output, shap_output]
    )

    text_input.submit(
        fn=analyze,
        inputs=text_input,
        outputs=[label_output, severity_output, chart_output, pdf_output, shap_output]
    )


if __name__ == "__main__":
    demo.launch(
        share=False,
        server_name="0.0.0.0",
        server_port=7860,
        show_error=True
    )
