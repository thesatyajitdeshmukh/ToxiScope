import pandas as pd
from sklearn.model_selection import train_test_split
import os

print("📂 Loading dataset...")
df = pd.read_csv("data/train.csv")

print("✂️ Splitting...")
train_df, val_df = train_test_split(df, test_size=0.1, random_state=42)

os.makedirs("data/processed", exist_ok=True)

train_df.to_csv("data/processed/train_split.csv", index=False)
val_df.to_csv("data/processed/val.csv", index=False)

print("✅ Files created successfully!")