# ToxiScope — HuggingFace Spaces Deployment Guide
# ================================================
# Follow these steps EXACTLY to deploy on HuggingFace Spaces for FREE

# ── STEP 1: Create HuggingFace Account ────────────────────────────────────────
# Go to: https://huggingface.co/join
# Sign up with your email

# ── STEP 2: Create a New Space ────────────────────────────────────────────────
# Go to: https://huggingface.co/new-space
# Settings:
#   Space name:  toxiscope
#   License:     MIT
#   SDK:         Gradio        ← IMPORTANT: select Gradio
#   Hardware:    CPU Basic     ← Free tier (enough for inference)
#   Visibility:  Public        ← So recruiters can see it

# ── STEP 3: Upload Your Trained Model ─────────────────────────────────────────
# Option A — HuggingFace Model Hub (recommended):
#
#   pip install huggingface_hub
#
#   from huggingface_hub import HfApi
#   api = HfApi()
#   api.upload_folder(
#       folder_path="models/roberta_toxiscope",
#       repo_id="YOUR_USERNAME/toxiscope-model",
#       repo_type="model"
#   )
#
# Option B — Include model in Space repo (only if model < 1GB):
#   Just copy models/ folder into your Space repo

# ── STEP 4: Space Repository Structure ────────────────────────────────────────
# Your HuggingFace Space repo should look like this:
#
# toxiscope/                   ← Space root
#   ├── app.py                 ← MAIN entry point (rename from app/app.py)
#   ├── src/
#   │   ├── predict.py
#   │   └── report_generator.py
#   ├── requirements.txt
#   └── README.md

# ── STEP 5: Update app.py for HuggingFace ─────────────────────────────────────
# Change model loading in src/predict.py from local path to Hub:
#
# BEFORE:
#   MODEL_PATH = "models/roberta_toxiscope"
#
# AFTER (if uploaded to Hub):
#   MODEL_PATH = "YOUR_USERNAME/toxiscope-model"
#
# The from_pretrained() functions automatically download from Hub!

# ── STEP 6: requirements.txt for Spaces ───────────────────────────────────────
# Use the requirements.txt already in your project (it works for Spaces too)
# HuggingFace Spaces auto-installs from requirements.txt

# ── STEP 7: README.md — Space Card ────────────────────────────────────────────
# HuggingFace uses YAML front-matter in README.md for the Space card
# See the hf_readme.md file included in this deployment package

# ── STEP 8: Deploy via Git ────────────────────────────────────────────────────
#
#   # Clone your Space repo
#   git clone https://huggingface.co/spaces/YOUR_USERNAME/toxiscope
#   cd toxiscope
#
#   # Copy your project files in
#   cp ../ToxiScope/app/app.py ./app.py          # rename to app.py at root
#   cp -r ../ToxiScope/src ./src
#   cp ../ToxiScope/requirements.txt .
#   cp ../ToxiScope/README.md .
#
#   # Add, commit, push
#   git add .
#   git commit -m "🚀 Deploy ToxiScope v1.0"
#   git push
#
#   # HuggingFace auto-builds and deploys in ~3-5 minutes!

# ── STEP 9: Verify Deployment ─────────────────────────────────────────────────
# Your app will be live at:
# https://huggingface.co/spaces/YOUR_USERNAME/toxiscope
#
# Share this link in your:
#   ✅ GitHub README
#   ✅ LinkedIn profile
#   ✅ Resume (under project link)
#   ✅ Master's application portfolio

# ── COMMON ISSUES & FIXES ─────────────────────────────────────────────────────
# Issue: "Module not found: src.predict"
# Fix:   Add this at top of app.py:
#        import sys; sys.path.insert(0, "/home/user/app")

# Issue: "CUDA not available"
# Fix:   This is expected on free CPU tier.
#        Code already handles this: DEVICE = torch.device("cpu")

# Issue: "App takes too long to load"
# Fix:   Model downloads from Hub on first load (~2-3 min).
#        Add a loading message in Gradio or use model caching.

# Issue: "Out of memory"
# Fix:   Reduce MAX_LEN to 64 in predict.py for CPU inference
#        Use batch_size=1 for predictions

# ── OPTIONAL: GitHub Actions Auto-Deploy ──────────────────────────────────────
# See .github/workflows/deploy.yml for automatic sync
# Every git push to GitHub → auto-pushes to HuggingFace Spaces
