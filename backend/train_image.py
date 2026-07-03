"""
Training Script for Image Model

Trains a machine learning model to predict tuberculosis from microscopy images.
Uses scikit-learn with feature extraction since TensorFlow is not available for Python 3.14.
"""

import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score
from PIL import Image, ImageDraw
import io
import os
import logging
from skimage import feature, color, filters
from skimage.transform import resize

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def generate_synthetic_microscopy_image(size=(224, 224), tb_positive=True):
    """
    Generate synthetic microscopy image simulating TB detection

    Args:
        size: tuple (height, width)
        tb_positive: whether to generate TB-like features

    Returns:
        PIL Image object
    """
    # Create base image with tissue-like background
    img = Image.new('RGB', size, color=(200, 180, 160))
    draw = ImageDraw.Draw(img)

    if tb_positive:
        # Add TB-like features: irregular clusters, bacilli-like structures
        num_clusters = np.random.randint(3, 8)
        for _ in range(num_clusters):
            # Random cluster position
            x = np.random.randint(20, size[0]-20)
            y = np.random.randint(20, size[1]-20)

            # Draw irregular cluster
            cluster_size = np.random.randint(10, 30)
            for i in range(cluster_size):
                cx = x + np.random.randint(-15, 15)
                cy = y + np.random.randint(-15, 15)
                if 0 <= cx < size[0] and 0 <= cy < size[1]:
                    # Draw small bacilli-like rods
                    length = np.random.randint(5, 15)
                    angle = np.random.uniform(0, 2*np.pi)
                    end_x = cx + length * np.cos(angle)
                    end_y = cy + length * np.sin(angle)
                    draw.line([(cx, cy), (end_x, end_y)],
                             fill=(100, 80, 60), width=1)

            # Add some staining artifacts
            for _ in range(np.random.randint(5, 15)):
                ax = x + np.random.randint(-20, 20)
                ay = y + np.random.randint(-20, 20)
                if 0 <= ax < size[0] and 0 <= ay < size[1]:
                    draw.ellipse([ax-2, ay-2, ax+2, ay+2], fill=(150, 120, 100))
    else:
        # Healthy tissue: more regular patterns
        # Add some regular cellular structures
        for _ in range(np.random.randint(20, 40)):
            x = np.random.randint(10, size[0]-10)
            y = np.random.randint(10, size[1]-10)
            # Draw regular circular cells
            radius = np.random.randint(3, 8)
            draw.ellipse([x-radius, y-radius, x+radius, y+radius],
                        outline=(180, 160, 140), width=1)

        # Add some background noise
        for _ in range(np.random.randint(50, 100)):
            x = np.random.randint(0, size[0])
            y = np.random.randint(0, size[1])
            draw.point((x, y), fill=(np.random.randint(190, 210),
                                    np.random.randint(170, 190),
                                    np.random.randint(150, 170)))

    return img

def extract_image_features(image):
    """
    Extract features from microscopy image for classification

    Args:
        image: PIL Image object

    Returns:
        numpy array: extracted features
    """
    # Convert to grayscale
    img_gray = color.rgb2gray(np.array(image))

    # Resize for consistent processing
    img_resized = resize(img_gray, (100, 100))

    features = []

    # Statistical features
    features.extend([
        np.mean(img_resized),      # Mean intensity
        np.std(img_resized),       # Standard deviation
        np.min(img_resized),       # Minimum intensity
        np.max(img_resized),       # Maximum intensity
        np.median(img_resized),    # Median intensity
    ])

    # Texture features using GLCM
    glcm = feature.graycomatrix((img_resized * 255).astype(np.uint8),
                               distances=[1], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
                               levels=256, symmetric=True, normed=True)

    features.extend([
        feature.graycoprops(glcm, 'contrast').mean(),
        feature.graycoprops(glcm, 'dissimilarity').mean(),
        feature.graycoprops(glcm, 'homogeneity').mean(),
        feature.graycoprops(glcm, 'energy').mean(),
        feature.graycoprops(glcm, 'correlation').mean(),
    ])

    # Edge features
    edges = filters.sobel(img_resized)
    features.extend([
        np.mean(edges),
        np.std(edges),
        np.sum(edges > 0.1),  # Number of significant edges
    ])

    return np.array(features)

def generate_synthetic_dataset(n_samples=1000, image_size=(224, 224)):
    """
    Generate synthetic dataset of microscopy images

    Args:
        n_samples: Number of samples to generate
        image_size: Size of generated images

    Returns:
        X: Feature matrix
        y: Labels (0: healthy, 1: TB)
    """
    np.random.seed(42)

    X = []
    y = []

    logger.info(f"Generating {n_samples} synthetic microscopy images...")

    for i in range(n_samples):
        if i % 100 == 0:
            logger.info(f"Generated {i}/{n_samples} images")

        # Decide if TB positive (40% of samples)
        tb_positive = np.random.random() < 0.4

        # Generate image
        img = generate_synthetic_microscopy_image(image_size, tb_positive)

        # Extract features
        features = extract_image_features(img)

        X.append(features)
        y.append(1 if tb_positive else 0)

    return np.array(X), np.array(y)

def create_model():
    """
    Create Random Forest classifier for image classification

    Returns:
        sklearn model: Trained classifier
    """
    return RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        random_state=42,
        class_weight='balanced'
    )

def train_image_model():
    """
    Train the image model and save it
    """
    logger.info("Generating synthetic training data...")
    X, y = generate_synthetic_dataset(n_samples=2000)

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

    # Create and train model
    model = create_model()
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
    model_path = os.path.join(model_dir, 'image_model.pkl')
    joblib.dump(model, model_path)
    logger.info(f"Model saved to {model_path}")

    # Save scaler for preprocessing
    scaler_path = os.path.join(os.path.dirname(__file__), 'utils', 'image_scaler.pkl')
    joblib.dump(scaler, scaler_path)
    logger.info(f"Scaler saved to {scaler_path}")

    return model

if __name__ == "__main__":
    # Check if scimage is available
    try:
        import skimage
    except ImportError:
        logger.warning("scikit-image not found. Installing...")
        os.system("pip install scikit-image")

    train_image_model()