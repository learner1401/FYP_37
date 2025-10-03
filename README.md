# Mental Health Condition Detection via Social Media Analysis

![Project Status: In Progress](https://img.shields.io/badge/status-in%20progress-yellow)

## 1. Problem Statement

In an era of increasing digital interaction, social media platforms have become a significant outlet for individuals to express their thoughts and feelings. The goal of this project is to explore the feasibility of using Natural Language Processing (NLP) and machine learning to detect potential mental health concerns from unstructured text data, aiming to identify early warning signs that could be crucial for timely intervention.

## 2. Project Objective

The primary objective is to design, build, and evaluate a machine learning model capable of classifying social media posts into categories indicating the potential presence of a mental health condition (e.g., "depression," "suicide risk") versus a neutral category. This involves a complete pipeline from raw text preprocessing to robust model evaluation.

## 3. Dataset

This project utilizes the **Reddit C-SSRS (Columbia Suicide-Screen)** dataset, a publicly available collection of Reddit submissions designed for suicide risk assessment.

* **Source:** Google Dataset Search
* **Link:** [Reddit C-SSRS Dataset](https://datasetsearch.research.google.com/search?src=0&query=mental%20health%20social%20media%20dataset&docid=L2cvMTF4c2JidncxNA%3D%3D)

This pre-labeled data is crucial for training and evaluating a supervised machine learning model for this sensitive task.

## 4. Methodology

The project follows a structured machine learning workflow:

1.  **Data Cleaning & Preprocessing:** Raw text from the dataset is cleaned to remove noise such as URLs, special characters, and extra whitespace. Missing values are also handled.
2.  **Feature Engineering:** The cleaned text is converted into numerical vectors using the **TF-IDF (Term Frequency-Inverse Document Frequency)** technique. This allows machine learning algorithms to process the text.
3.  **Model Training:** Several classification models will be trained on the data, starting with baseline models like **Logistic Regression** and **Support Vector Machines (SVM)** to establish initial performance.
4.  **Model Evaluation:** The models are evaluated using standard metrics, with a strong focus on **Recall** to minimize false negatives (i.e., not missing at-risk individuals). Other metrics include Precision, F1-Score, and the Confusion Matrix.

## 5. Requirements

* Python 3.8+
* pandas
* openpyxl (for reading/writing Excel files)
* scikit-learn (for future modeling)

You can install all dependencies by running:
`pip install pandas openpyxl scikit-learn`

## 6. How to Run the Cleaning Script

1.  **Clone the repository:**
    ```bash
    git clone <your-repo-url>
    cd <your-repo-directory>
    ```
2.  **Create the data directory:**
    ```bash
    mkdir data
    ```
3.  **Place the dataset** (`2018.xlsx`) inside the newly created `data/` folder.
4.  **Run the script** from the project's root directory:
    ```bash
    python test.py
    ```
5.  The cleaned file, `cleaned_2019.xlsx`, will be saved in the `data/` folder.

## 7. Data Cleaning Script

Below is the Python script used for the initial data cleaning phase (`test.py`).

```python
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
