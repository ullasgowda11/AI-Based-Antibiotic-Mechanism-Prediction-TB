"""
Training Script for Metabolomics Model

Trains a machine learning model to predict tuberculosis from metabolomics data.
Uses scikit-learn models since TensorFlow is not available for Python 3.14.
"""

import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score
import os
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Metabolite ranges for healthy vs TB patients (approximate values)
HEALTHY_RANGES = {
    'glucose': (4.0, 6.0),      # mmol/L
    'lactate': (0.5, 2.0),      # mmol/L
    'creatinine': (0.6, 1.2),   # mg/dL
    'alanine': (200, 400),      # µmol/L
    'citrate': (100, 200)       # µmol/L
}

TB_RANGES = {
    'glucose': (3.0, 8.0),      # mmol/L (more variable)
    'lactate': (1.5, 4.0),      # mmol/L (elevated)
    'creatinine': (0.8, 1.8),   # mg/dL (elevated)
    'alanine': (150, 500),      # µmol/L (variable)
    'citrate': (50, 150)        # µmol/L (reduced)
}

def generate_synthetic_data(n_samples=1000):
    """
    Generate synthetic metabolomics data for training

    Args:
        n_samples: Number of samples to generate

    Returns:
        X: Feature matrix (n_samples, 5)
        y: Labels (n_samples,) - 0: healthy, 1: TB
    """
    np.random.seed(42)

    X = []
    y = []

    for _ in range(n_samples):
        if np.random.random() < 0.5:  # Healthy
            sample = [
                np.random.uniform(*HEALTHY_RANGES['glucose']),
                np.random.uniform(*HEALTHY_RANGES['lactate']),
                np.random.uniform(*HEALTHY_RANGES['creatinine']),
                np.random.uniform(*HEALTHY_RANGES['alanine']),
                np.random.uniform(*HEALTHY_RANGES['citrate'])
            ]
            X.append(sample)
            y.append(0)
        else:  # TB
            sample = [
                np.random.uniform(*TB_RANGES['glucose']),
                np.random.uniform(*TB_RANGES['lactate']),
                np.random.uniform(*TB_RANGES['creatinine']),
                np.random.uniform(*TB_RANGES['alanine']),
                np.random.uniform(*TB_RANGES['citrate'])
            ]
            X.append(sample)
            y.append(1)

    return np.array(X), np.array(y)

def create_model():
    """
    Create Random Forest classifier for metabolomics prediction

    Returns:
        sklearn model: Trained classifier
    """
    return RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        class_weight='balanced'
    )

def train_metabolomics_model():
    """
    Train the metabolomics model and save it
    """
    logger.info("Generating synthetic training data...")
    X, y = generate_synthetic_data(n_samples=5000)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Normalize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    logger.info(f"Training data shape: {X_train_scaled.shape}")
    logger.info(f"Test data shape: {X_test_scaled.shape}")
    logger.info(f"Positive samples in training: {np.sum(y_train)}/{len(y_train)}")

    # Create model
    model = create_model()

    # Train model
    logger.info("Training model...")
    model.fit(X_train_scaled, y_train)

    # Make predictions on test set
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    y_pred = (y_pred_proba > 0.5).astype(int)

    # Calculate metrics
    test_accuracy = accuracy_score(y_test, y_pred)
    test_auc = roc_auc_score(y_test, y_pred_proba)

    logger.info(".4f")
    logger.info(".4f")

    # Save model
    model_dir = os.path.join(os.path.dirname(__file__), 'models')
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, 'metabolomics_model.pkl')
    joblib.dump(model, model_path)
    logger.info(f"Model saved to {model_path}")

    # Save scaler for preprocessing
    scaler_path = os.path.join(os.path.dirname(__file__), 'utils', 'metabolomics_scaler.pkl')
    joblib.dump(scaler, scaler_path)
    logger.info(f"Scaler saved to {scaler_path}")

    return model

if __name__ == "__main__":
    # Add joblib to requirements if not present
    try:
        import joblib
    except ImportError:
        logger.warning("joblib not found. Installing...")
        os.system("pip install joblib")

    train_metabolomics_model()