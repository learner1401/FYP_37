import pandas as pd
import re
import os

# Define paths
input_file = os.path.join("data", "2018.xlsx")
output_file = os.path.join("data", "cleaned_2019.xlsx")

# Load dataset
df = pd.read_excel(input_file)

# Drop rows with missing values in important columns
df_clean = df.dropna(subset=["title", "selftext"]).copy()

# Cleaning function
def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = re.sub(r"http\S+|www\S+", "", text)        # remove links
    text = re.sub(r"[^A-Za-z0-9\s.,!?']", " ", text)  # remove special characters
    text = re.sub(r"\s+", " ", text).strip()          # normalize spaces
    return text

# Apply cleaning
df_clean["title"] = df_clean["title"].apply(clean_text)
df_clean["selftext"] = df_clean["selftext"].apply(clean_text)

# Take a random sample of 100k rows (if dataset is big)
df_sample = df_clean.sample(n=100000, random_state=42).reset_index(drop=True)

# Reset IDs
df_sample = df_sample.drop(columns=["id"], errors="ignore")
df_sample.insert(0, "id", range(len(df_sample)))

# Save cleaned dataset
df_sample.to_excel(output_file, index=False)

print(f"✅ Cleaned dataset saved as {output_file}")
