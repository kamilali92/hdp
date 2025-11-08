"""
train_model.py
---------------
This script trains a deep neural network (ANN) model for heart disease prediction
using the UCI Heart Disease (Cleveland) dataset.

It handles:
✅ Data preprocessing
✅ Model training (Keras Sequential ANN)
✅ Model evaluation
✅ Saving trained model & preprocessing pipeline
"""

import os
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib


# ============================================================
# Main Training Function
# ============================================================
def train_and_save():
    """
    Train a Keras ANN model on the Heart Disease dataset and save artifacts.
    """
    DATA_PATH = "data/heart_cleveland.csv"
    MODEL_PATH = "model/heart_model.h5"
    PREP_PATH = "model/preprocess.pkl"

    os.makedirs("model", exist_ok=True)
    os.makedirs("data", exist_ok=True)

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"❌ Dataset not found at {DATA_PATH}. Please run 'src/download_data.py' first.")

    # --------------------------------------------------------
    # Load dataset
    # --------------------------------------------------------
    df = pd.read_csv(DATA_PATH)

    # Clean and preprocess data
    df = df.replace('?', np.nan)
    df = df.dropna()
    df = df.apply(pd.to_numeric, errors='ignore')

    # UCI Heart dataset uses 'num' column: 0 = no disease, 1–4 = disease
    if 'num' in df.columns:
        df['target'] = df['num'].apply(lambda x: 1 if x > 0 else 0)
        df = df.drop(columns=['num'])

    X = df.drop('target', axis=1)
    y = df['target']

    # --------------------------------------------------------
    # Train-test split
    # --------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # --------------------------------------------------------
    # Preprocessing
    # --------------------------------------------------------
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # --------------------------------------------------------
    # Build the ANN Model
    # --------------------------------------------------------
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(64, activation='relu', input_shape=(X_train_scaled.shape[1],)),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])

    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
    )

    # --------------------------------------------------------
    # Train the model
    # --------------------------------------------------------
    history = model.fit(
        X_train_scaled, y_train,
        validation_split=0.2,
        epochs=40,
        batch_size=16,
        verbose=1
    )

    # --------------------------------------------------------
    # Evaluate the model
    # --------------------------------------------------------
    loss, acc, auc = model.evaluate(X_test_scaled, y_test, verbose=0)
    print(f"✅ Model Evaluation:\n   Accuracy: {acc:.4f}\n   AUC: {auc:.4f}")

    # --------------------------------------------------------
    # Save model and preprocessor
    # --------------------------------------------------------
    model.save(MODEL_PATH)
    joblib.dump(scaler, PREP_PATH)

    print(f"💾 Model saved to: {MODEL_PATH}")
    print(f"💾 Preprocessor saved to: {PREP_PATH}")

    return MODEL_PATH, PREP_PATH


# ============================================================
# Script Entry Point
# ============================================================
if __name__ == "__main__":
    print("🚀 Training Heart Disease Prediction Model...")
    train_and_save()
    print("✅ Training complete!")
