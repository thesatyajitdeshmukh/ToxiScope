"""
ToxiScope — PDF Audit Report Generator
Uses fpdf2 only — no external API needed
Ocean Blue & White theme
"""

from fpdf import FPDF
from datetime import datetime
import os


# ── Color Palette ──────────────────────────────────────────────────────────────
OCEAN_DARK   = (0,   69,  107)    # deep ocean
OCEAN_MID    = (0,  105,  148)    # ocean blue
OCEAN_LIGHT  = (72, 202,  228)    # sky blue
OCEAN_PALE   = (202, 240, 248)    # pale blue
WHITE        = (255, 255, 255)
TEXT_DARK    = (20,  30,   48)
TEXT_MID     = (60,  90,  120)
SAFE_GREEN   = (0,  168,  107)
WARN_ORANGE  = (255, 140,   0)
DANGER_RED   = (200,  40,   40)


class ToxiScopePDF(FPDF):

    def header(self):
        # Ocean gradient header bar
        self.set_fill_color(*OCEAN_DARK)
        self.rect(0, 0, 210, 28, "F")

        self.set_fill_color(*OCEAN_MID)
        self.rect(0, 20, 210, 8, "F")

        # Title
        self.set_xy(12, 6)
        self.set_text_color(*WHITE)
        self.set_font("Helvetica", "B", 17)
        self.cell(0, 9, "ToxiScope  |  Toxicity Audit Report", ln=False)

        # Subtitle
        self.set_xy(12, 16)
        self.set_font("Helvetica", "", 9)
        self.set_text_color(*OCEAN_LIGHT)
        self.cell(0, 6, "Multi-Dimensional Toxicity Profiling & Severity Scoring Engine")

    def footer(self):
        self.set_y(-14)
        self.set_fill_color(*OCEAN_DARK)
        self.rect(0, self.get_y(), 210, 20, "F")
        self.set_text_color(*OCEAN_LIGHT)
        self.set_font("Helvetica", "I", 8)
        self.set_x(12)
        self.cell(0, 6,
                  f"ToxiScope  |  Responsible AI Toxicity Detection  |  "
                  f"Page {self.page_no()}  |  "
                  f"{datetime.now().strftime('%Y-%m-%d')}",
                  align="L")

    def section_title(self, title: str):
        self.ln(4)
        self.set_fill_color(*OCEAN_PALE)
        self.rect(10, self.get_y(), 190, 9, "F")
        self.set_fill_color(*OCEAN_MID)
        self.rect(10, self.get_y(), 3, 9, "F")
        self.set_xy(16, self.get_y() + 1)
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(*OCEAN_DARK)
        self.cell(0, 7, title, ln=True)
        self.ln(2)

    def info_row(self, label: str, value: str):
        self.set_x(12)
        self.set_font("Helvetica", "B", 9)
        self.set_text_color(*TEXT_MID)
        self.cell(45, 6, label, ln=False)
        self.set_font("Helvetica", "", 9)
        self.set_text_color(*TEXT_DARK)
        self.cell(0, 6, value, ln=True)


def generate_report(
    text: str,
    predictions: dict,
    severity: float,
    output_path: str = "/tmp/toxiscope_report.pdf"
) -> str:

    pdf = ToxiScopePDF()
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()
    pdf.set_margins(10, 32, 10)

    # ── Meta Info ──────────────────────────────────────────────────────────────
    pdf.set_y(32)
    pdf.section_title("Report Information")
    pdf.info_row("Generated:",   datetime.now().strftime("%Y-%m-%d  %H:%M:%S"))
    pdf.info_row("System:",      "ToxiScope v1.0 — RoBERTa-base Fine-tuned")
    pdf.info_row("Input length:", f"{len(text)} characters  |  {len(text.split())} words")

    # ── Severity Score ─────────────────────────────────────────────────────────
    pdf.section_title("Overall Severity Score")
    pdf.set_x(12)

    if severity >= 75:
        sev_color = DANGER_RED
        verdict   = "HIGH RISK"
    elif severity >= 40:
        sev_color = WARN_ORANGE
        verdict   = "MODERATE RISK"
    elif severity >= 10:
        sev_color = (200, 160, 0)
        verdict   = "LOW RISK"
    else:
        sev_color = SAFE_GREEN
        verdict   = "SAFE"

    # Score box
    pdf.set_fill_color(*sev_color)
    pdf.set_text_color(*WHITE)
    pdf.set_font("Helvetica", "B", 26)
    pdf.set_x(12)
    pdf.cell(50, 16, f"{severity:.1f}/100", border=0, ln=False,
             fill=True, align="C")
    pdf.set_font("Helvetica", "B", 14)
    pdf.set_x(68)
    pdf.set_text_color(*sev_color)
    pdf.cell(0, 16, f"▶  {verdict}", ln=True)
    pdf.ln(4)

    # ── Analyzed Text ──────────────────────────────────────────────────────────
    pdf.section_title("Analyzed Text")
    pdf.set_x(12)
    pdf.set_fill_color(*OCEAN_PALE)
    start_y = pdf.get_y()
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(*TEXT_DARK)
    pdf.set_x(14)
    pdf.multi_cell(184, 6, text[:800] + ("..." if len(text) > 800 else ""),
                   border=0)
    end_y = pdf.get_y()
    # Draw background retroactively
    pdf.set_fill_color(*OCEAN_PALE)
    pdf.rect(10, start_y - 1, 190, end_y - start_y + 4, "F")
    pdf.set_xy(14, start_y)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(*TEXT_DARK)
    pdf.multi_cell(184, 6, text[:800] + ("..." if len(text) > 800 else ""))
    pdf.ln(3)

    # ── Toxicity Dimension Breakdown ───────────────────────────────────────────
    pdf.section_title("Toxicity Dimension Breakdown")

    bar_x      = 85
    bar_max_w  = 100
    row_h      = 10

    for label, score in predictions.items():
        pdf.set_x(12)
        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(*TEXT_DARK)
        pdf.cell(70, row_h, label, ln=False)

        # Background bar
        pdf.set_fill_color(220, 235, 245)
        pdf.rect(bar_x, pdf.get_y() + 2.5, bar_max_w, 5, "F")

        # Colored fill bar
        bar_w = score * bar_max_w
        if score > 0.6:
            bar_color = DANGER_RED
        elif score > 0.3:
            bar_color = WARN_ORANGE
        else:
            bar_color = OCEAN_MID

        if bar_w > 0:
            pdf.set_fill_color(*bar_color)
            pdf.rect(bar_x, pdf.get_y() + 2.5, bar_w, 5, "F")

        # Score text
        pdf.set_xy(bar_x + bar_max_w + 4, pdf.get_y())
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_text_color(*bar_color if bar_w > 0 else TEXT_MID)
        pdf.cell(20, row_h, f"{score:.3f}", ln=True)

    pdf.ln(4)

    # ── Interpretation ─────────────────────────────────────────────────────────
    pdf.section_title("Automated Interpretation")

    flagged = [k for k, v in predictions.items()
               if v > 0.5 and k != "Safe ✅"]

    pdf.set_x(12)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(*TEXT_DARK)

    if not flagged:
        pdf.set_text_color(*SAFE_GREEN)
        pdf.multi_cell(188, 6,
            "✅ No significant toxicity detected. The analyzed text appears "
            "to be safe based on all evaluated dimensions.")
    else:
        dims = ", ".join(flagged)
        pdf.multi_cell(188, 6,
            f"⚠️  The analyzed text shows elevated scores in the following "
            f"dimensions: {dims}. "
            f"These signals suggest the content may require moderation review. "
            f"Scores above 0.5 indicate likely presence of the toxicity type. "
            f"This report is generated automatically and should be reviewed "
            f"by a human moderator for final decisions.")

    pdf.ln(3)

    # ── Disclaimer ─────────────────────────────────────────────────────────────
    pdf.section_title("Disclaimer")
    pdf.set_x(12)
    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(*TEXT_MID)
    pdf.multi_cell(188, 5,
        "This report is generated by an AI model and is intended for "
        "research and educational purposes only. Predictions may not be "
        "100% accurate. Always use human judgment for content moderation "
        "decisions. ToxiScope does not store or share analyzed content.")

    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    pdf.output(output_path)
    return output_path


if __name__ == "__main__":
    # Quick test with dummy data
    sample_preds = {
        "Hate Speech": 0.82, "Cyberbullying": 0.61, "Threat": 0.15,
        "Sarcasm/Aggression": 0.44, "Racism": 0.71, "Sexism": 0.10,
        "Self-Harm Signal": 0.05, "Safe ✅": 0.03
    }
    path = generate_report(
        text="This is a sample toxic comment for testing the PDF generator.",
        predictions=sample_preds,
        severity=78.5,
        output_path="/tmp/test_report.pdf"
    )
    print(f"✅ PDF saved → {path}")
