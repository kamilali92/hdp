"""
download_data.py
----------------
Downloads and saves the UCI Heart Disease (Cleveland) dataset
to the local 'data/heart_cleveland.csv' file.

This dataset is commonly used for heart disease prediction
projects and contains clinical parameters such as:
age, sex, chest pain type, resting blood pressure, cholesterol,
fasting blood sugar, resting ECG results, max heart rate, etc.
"""

import os
import pandas as pd


def download_heart_disease_data():
    """
    Download and save the Heart Disease dataset.
    Returns the path to the saved CSV file.
    """
    os.makedirs("data", exist_ok=True)
    save_path = "data/heart_cleveland.csv"

    # Public version of UCI Heart Disease dataset hosted on GitHub
    url = "https://raw.githubusercontent.com/plotly/datasets/master/heart.csv"

    print("⬇️ Downloading UCI Heart Disease (Cleveland) dataset...")
    try:
        df = pd.read_csv(url)
    except Exception as e:
        raise RuntimeError(f"❌ Failed to download dataset from {url}\nError: {e}")

    # Validate that essential columns exist
    required_columns = [
        'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
        'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target'
    ]

    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"❌ Missing expected columns: {missing}")

    # Clean data (optional but safe)
    df = df.dropna()
    df = df.apply(pd.to_numeric, errors='ignore')

    # Save cleaned dataset
    df.to_csv(save_path, index=False)
    print(f"✅ Dataset successfully saved to: {save_path}")
    print(f"📊 Rows: {df.shape[0]}, Columns: {df.shape[1]}")

    return save_path


# ============================================================
# Script entry point
# ============================================================
if __name__ == "__main__":
    try:
        path = download_heart_disease_data()
        print(f"🎉 Download complete! File ready at: {path}")
    except Exception as err:
        print(f"⚠️ Error: {err}")
