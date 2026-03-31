"""
ToxiScope — Data Preprocessing Pipeline
Merges Jigsaw Toxic + Cyberbullying + Twitter Hate Speech datasets
"""

import pandas as pd
import numpy as np
import re
import os
from sklearn.model_selection import train_test_split


# ── Label Columns ──────────────────────────────────────────────────────────────
LABEL_COLUMNS = [
    "hate_speech",
    "cyberbullying",
    "threat",
    "sarcasm_aggression",
    "racism",
    "sexism",
    "self_harm_signal",
    "safe"
]


# ── Text Cleaning ──────────────────────────────────────────────────────────────
def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)          # remove URLs
    text = re.sub(r"@\w+", "@user", text)               # anonymize mentions
    text = re.sub(r"#(\w+)", r"\1", text)               # strip hashtag symbol
    text = re.sub(r"[^\w\s?.!,']", " ", text)           # remove special chars
    text = re.sub(r"\s+", " ", text).strip()            # collapse whitespace
    return text


# ── Load Jigsaw Toxic Comment Dataset ─────────────────────────────────────────
def load_jigsaw(path: str) -> pd.DataFrame:
    """
    Expected columns: id, comment_text, toxic, severe_toxic,
    obscene, threat, insult, identity_hate
    Download: kaggle competitions download -c jigsaw-toxic-comment-classification-challenge
    """
    df = pd.read_csv(path)
    df = df.rename(columns={"comment_text": "text"})
    df["text"] = df["text"].apply(clean_text)

    # Map Jigsaw labels → ToxiScope labels
    result = pd.DataFrame()
    result["text"]             = df["text"]
    result["hate_speech"]      = df["toxic"].clip(0, 1)
    result["cyberbullying"]    = df["insult"].clip(0, 1)
    result["threat"]           = df["threat"].clip(0, 1)
    result["sarcasm_aggression"] = df["severe_toxic"].clip(0, 1)
    result["racism"]           = df["identity_hate"].clip(0, 1)
    result["sexism"]           = df["obscene"].clip(0, 1)
    result["self_harm_signal"] = 0  # not present in Jigsaw
    result["safe"]             = ((df[["toxic","severe_toxic","obscene",
                                       "threat","insult","identity_hate"]]
                                   .sum(axis=1)) == 0).astype(int)
    return result


# ── Load Cyberbullying Dataset ─────────────────────────────────────────────────
def load_cyberbullying(path: str) -> pd.DataFrame:
    """
    Expected columns: tweet_text, cyberbullying_type
    Types: age, ethnicity, gender, religion, other_cyberbullying, not_cyberbullying
    Download: kaggle datasets download -d andrewmvd/cyberbullying-classification
    """
    df = pd.read_csv(path)
    df = df.rename(columns={"tweet_text": "text"})
    df["text"] = df["text"].apply(clean_text)

    cb_type = df["cyberbullying_type"].str.lower()

    result = pd.DataFrame()
    result["text"]               = df["text"]
    result["hate_speech"]        = cb_type.isin(["ethnicity", "religion"]).astype(int)
    result["cyberbullying"]      = (cb_type != "not_cyberbullying").astype(int)
    result["threat"]             = 0
    result["sarcasm_aggression"] = 0
    result["racism"]             = (cb_type == "ethnicity").astype(int)
    result["sexism"]             = (cb_type == "gender").astype(int)
    result["self_harm_signal"]   = 0
    result["safe"]               = (cb_type == "not_cyberbullying").astype(int)
    return result


# ── Load Twitter Hate Speech Dataset ──────────────────────────────────────────
def load_twitter_hate(path: str) -> pd.DataFrame:
    """
    Expected columns: tweet, class
    Classes: 0=hate speech, 1=offensive, 2=neither
    Download: kaggle datasets download -d mrmorj/hate-speech-and-offensive-language-dataset
    """
    df = pd.read_csv(path)
    df = df.rename(columns={"tweet": "text"})
    df["text"] = df["text"].apply(clean_text)

    result = pd.DataFrame()
    result["text"]               = df["text"]
    result["hate_speech"]        = (df["class"] == 0).astype(int)
    result["cyberbullying"]      = (df["class"] == 1).astype(int)
    result["threat"]             = 0
    result["sarcasm_aggression"] = (df["class"] == 1).astype(int)
    result["racism"]             = (df["class"] == 0).astype(int)
    result["sexism"]             = 0
    result["self_harm_signal"]   = 0
    result["safe"]               = (df["class"] == 2).astype(int)
    return result


# ── Merge & Save ───────────────────────────────────────────────────────────────
def build_dataset(
    jigsaw_path: str,
    cyber_path: str,
    twitter_path: str,
    output_dir: str = "data/processed",
    sample_jigsaw: int = 50000   # sub-sample Jigsaw to keep RAM manageable
) -> pd.DataFrame:

    print("📂 Loading datasets...")
    dfs = []

    if os.path.exists(jigsaw_path):
        jigsaw_df = load_jigsaw(jigsaw_path)
        # Sub-sample to keep class balance
        jigsaw_df = jigsaw_df.sample(
            min(sample_jigsaw, len(jigsaw_df)), random_state=42
        )
        dfs.append(jigsaw_df)
        print(f"  ✅ Jigsaw: {len(jigsaw_df):,} rows")
    else:
        print(f"  ⚠️  Jigsaw not found at {jigsaw_path}")

    if os.path.exists(cyber_path):
        cyber_df = load_cyberbullying(cyber_path)
        dfs.append(cyber_df)
        print(f"  ✅ Cyberbullying: {len(cyber_df):,} rows")
    else:
        print(f"  ⚠️  Cyberbullying not found at {cyber_path}")

    if os.path.exists(twitter_path):
        twitter_df = load_twitter_hate(twitter_path)
        dfs.append(twitter_df)
        print(f"  ✅ Twitter Hate Speech: {len(twitter_df):,} rows")
    else:
        print(f"  ⚠️  Twitter Hate Speech not found at {twitter_path}")

    if not dfs:
        raise FileNotFoundError("No datasets found! Check your data/ folder paths.")

    merged = pd.concat(dfs, ignore_index=True)
    merged = merged.dropna(subset=["text"])
    merged = merged[merged["text"].str.len() > 5]
    merged = merged.drop_duplicates(subset=["text"])
    merged[LABEL_COLUMNS] = merged[LABEL_COLUMNS].fillna(0).astype(int)

    print(f"\n📊 Merged dataset: {len(merged):,} rows")
    print(f"   Label distribution:\n{merged[LABEL_COLUMNS].sum()}\n")

    os.makedirs(output_dir, exist_ok=True)

    # Train / Val / Test split
    train, temp = train_test_split(merged, test_size=0.2, random_state=42)
    val, test   = train_test_split(temp,   test_size=0.5, random_state=42)

    train.to_csv(f"{output_dir}/train.csv", index=False)
    val.to_csv(f"{output_dir}/val.csv",   index=False)
    test.to_csv(f"{output_dir}/test.csv", index=False)

    print(f"✅ Saved → train: {len(train):,} | val: {len(val):,} | test: {len(test):,}")
    return merged


if __name__ == "__main__":
    build_dataset(
        jigsaw_path  = "data/train.csv",           # Jigsaw CSV
        cyber_path   = "data/cyberbullying_tweets.csv",
        twitter_path = "data/labeled_data.csv",    # Twitter hate speech
        output_dir   = "data/processed"
    )
