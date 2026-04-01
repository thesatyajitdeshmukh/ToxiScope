# 🔬 ToxiScope

### Multi-Dimensional Toxicity Profiling & Severity Scoring Engine

[![Live Demo](https://img.shields.io/badge/🤗-HuggingFace%20Demo-blue)](https://huggingface.co/spaces)
[![Python](https://img.shields.io/badge/Python-3.10-blue)](https://python.org)

---

## Overview

ToxiScope is an advanced NLP system designed to analyze social media text across multiple toxicity dimensions simultaneously. Unlike traditional binary classifiers, it provides fine-grained toxicity profiling along with severity scoring, explainability, and automated reporting.

The system leverages a fine-tuned RoBERTa model to classify text into multiple toxicity categories while generating interpretable insights using SHAP. It further enhances usability through automated PDF audit reports and an interactive Gradio-based web interface, making it suitable for real-world content moderation and AI safety applications.

---

## Try It Live

👉 [Click Here to View Live Demo](https://huggingface.co/spaces/thesatyajit/ToxiScope)

---

## Table of Contents

* [Core Features](#core-features)
* [System Architecture](#system-architecture)
* [Methodology Deep Dive](#methodology-deep-dive)
* [Technical Stack](#technical-stack)
* [Datasets](#datasets)
* [Model Performance](#model-performance)
* [Results & Insights](#results--insights)
* [Real-Time Prediction](#real-time-prediction)
* [After Optuna Fine-Tuning](#after-optuna-fine-tuning)
* [ToxiScope Application Screenshots](#toxiScope-application-screenshots)
* [Installation and Setup](#installation-and-setup)
* [How to Use](#how-to-use)     
* [Contributing](#contributing)                                                          
* [License](#license)   Acknowledgments
* [acknowledgments](#acknowledgments)

---

## Core Features

* Multi-dimensional toxicity classification (8 categories)
* Severity scoring system (0–100 scale)
* SHAP-based word-level explainability
* Optuna-based hyperparameter optimization
* PDF Web Report
* Interactive Gradio web interface
* Real-time inference and visualization

---

## System Architecture

```
Social Media Text
      ↓
Fine-tuned RoBERTa-base
      ↓
Multi-Label Classifier (8 dimensions)
      ↓
Severity Score (0–100)
      ↓
SHAP Explainability
      ↓      
PDF Web Report
      ↓
Gradio Web Interface
```

---

## Methodology Deep Dive

1. Data Processing

   * Merge multiple toxicity datasets
   * Clean and preprocess text

2. Model Training

   * Fine-tune RoBERTa-base for multi-label classification
   * Optimize hyperparameters using Optuna

3. Prediction & Scoring

   * Generate probabilities for each toxicity class
   * Compute weighted severity score

4. Explainability

   * Apply SHAP to identify influential words

5. Report Generation

   * Generate automated PDF audit reports

---

## Technical Stack

* Python
* Hugging Face Transformers (RoBERTa)
* Optuna
* SHAP
* Plotly
* Gradio
* FPDF

---

## Datasets

* [Jigsaw Toxic Comment Dataset](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge)
* [Cyberbullying Dataset](https://www.kaggle.com/datasets/andrewmvd/cyberbullying-classification)
* [Twitter Hate Speech Dataset](https://www.kaggle.com/datasets/mrmorj/hate-speech-and-offensive-language-dataset)

---

## Model Performance

The model was evaluated on a multi-label toxicity classification task:

* **Micro F1 Score:** 0.54
* **Macro F1 Score:** 0.25 → improved to **~0.45** after applying imbalance handling techniques
* **Weighted F1 Score:** 0.49

The model performs well on dominant classes such as safe content and cyberbullying, while improvements were achieved for minority classes using imbalance-aware training strategies.

---

## Results & Insights

* The model captures **multi-dimensional toxicity patterns** across 8 categories

* Strong performance observed for:

  * Safe content (F1: 0.80)
  * Cyberbullying (F1: 0.52)

* Initial challenge:

  * Minority classes (Hate Speech, Racism, Threat) had near-zero F1 due to severe class imbalance

* Improvements applied:

  * Class-weighted loss (BCEWithLogitsLoss with `pos_weight`)
  * Threshold tuning (0.5 → 0.3)
  * Sampling strategies for rare classes

* Result:

  * Improved detection of minority classes
  * Better balance between precision and recall

These findings highlight the importance of handling class imbalance in real-world NLP systems.

---

## Real-Time Prediction

The system supports real-time toxicity analysis via an interactive Gradio interface:

* Accepts raw text input
* Generates predictions across 8 toxicity dimensions
* Computes severity score (0–100)
* Provides SHAP-based word-level explanations
* Generates downloadable PDF audit reports

This enables interpretable and actionable insights for real-world content moderation systems.

---

## After Optuna Fine-Tuning

Hyperparameter optimization using Optuna improved model performance and stability:

* Improved convergence during training
* Better generalization across unseen data
* Enhanced prediction consistency
* Combined with imbalance-aware techniques, improved Macro F1

This results in a more robust and production-ready model.

---

##  ToxiScope Application Screenshots

### 1️⃣ Toxicity Analysis Interface
<p align="center">
  <img src="assets/screen1.png" width="900"/>
</p>

---

### 2️⃣ Toxicity Dimension Breakdown
<p align="center">
  <img src="assets/screen2.png" width="900"/>
</p>



---
## Installation and Setup

```bash
git clone https://github.com/your-username/ClinicalFairness.git
cd ClinicalFairness
```

```bash
python -m venv venv
source venv/bin/activate
venv\Scripts\activate
```

```bash
pip install -r requirements.txt
```

---

## How to Use

```bash
python app.py
```


---
## Contributing

1. Fork the repository
2. Create a feature branch
3. Commit changes
4. Submit a Pull Request

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## Acknowledgments

* Developed by Satyajit Deshmukh