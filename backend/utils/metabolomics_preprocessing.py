"""
Metabolomics Data Preprocessing Module for TB Detection

Handles loading, cleaning, and normalizing metabolomics data
from CSV or JSON files for model input.
"""

import pandas as pd
import numpy as np
import json
import io
import logging
from sklearn.preprocessing import StandardScaler
import os
import joblib

logger = logging.getLogger(__name__)

# Expected metabolite columns for legacy simple CSVs
EXPECTED_COLUMNS = ['glucose', 'lactate', 'creatinine', 'alanine', 'citrate']

# Cache scaler at module level (loaded once)
_scaler_cache = None
_scaler_path = os.path.join(os.path.dirname(__file__), 'metabolomics_scaler.pkl')


def _get_scaler():
    """Load and cache the metabolomics scaler."""
    global _scaler_cache
    if _scaler_cache is None and os.path.exists(_scaler_path):
        try:
            _scaler_cache = joblib.load(_scaler_path)
            logger.info("Loaded and cached metabolomics scaler")
        except Exception as e:
            logger.error(f"Error loading scaler: {e}")
    return _scaler_cache


def preprocess_metabolomics(file_obj, expected_columns=EXPECTED_COLUMNS):
    """
    Preprocess metabolomics data from file (legacy 5-column format).

    Args:
        file_obj: File object (CSV or JSON)
        expected_columns: List of expected metabolite names

    Returns:
        numpy array: preprocessed data ready for model input
        shape: (1, num_features)
    """
    try:
        filename = getattr(file_obj, 'filename', 'unknown').lower()

        if filename.endswith('.csv'):
            data = load_csv_data(file_obj)
        elif filename.endswith('.json'):
            data = load_json_data(file_obj)
        else:
            raise ValueError("Unsupported file format")

        # Validate and clean data
        cleaned_data = validate_and_clean_data(data, expected_columns)

        # Normalize data using trained scaler
        normalized_data = normalize_metabolomics_data(cleaned_data)

        # Convert to model input format
        model_input = np.array(
            [normalized_data[col] for col in expected_columns]
        ).reshape(1, -1)

        logger.info(f"Metabolomics data preprocessed: shape {model_input.shape}")
        return model_input

    except Exception as e:
        logger.error(f"Error preprocessing metabolomics data: {str(e)}")
        raise ValueError("Failed to preprocess metabolomics data")


def load_csv_data(file_obj):
    """Load data from CSV file"""
    try:
        file_obj.seek(0)
        content = file_obj.read().decode('utf-8')
        df = pd.read_csv(io.StringIO(content))

        if len(df) == 0:
            raise ValueError("CSV file is empty")

        # Take first row if multiple rows exist
        data = df.iloc[0].to_dict()
        return data

    except Exception as e:
        raise ValueError(f"Failed to parse CSV: {str(e)}")


def load_json_data(file_obj):
    """Load data from JSON file"""
    try:
        file_obj.seek(0)
        content = file_obj.read().decode('utf-8')
        data = json.loads(content)

        if isinstance(data, list) and len(data) > 0:
            data = data[0]
        elif not isinstance(data, dict):
            raise ValueError("JSON must contain an object or array of objects")

        return data

    except Exception as e:
        raise ValueError(f"Failed to parse JSON: {str(e)}")


def validate_and_clean_data(data, expected_columns):
    """
    Validate data contains required columns and clean values.

    Args:
        data: Dictionary of metabolite values
        expected_columns: Required column names

    Returns:
        dict: Cleaned data
    """
    cleaned_data = {}
    data_lower = {k.lower(): v for k, v in data.items()}
    missing_columns = []

    for col in expected_columns:
        if col not in data_lower:
            missing_columns.append(col)
        else:
            value = data_lower[col]
            try:
                numeric_value = float(value)
                if numeric_value < 0:
                    raise ValueError(f"Negative value not allowed for {col}")
                cleaned_data[col] = numeric_value
            except (ValueError, TypeError):
                raise ValueError(f"Invalid numeric value for {col}: {value}")

    if missing_columns:
        raise ValueError(f"Missing required columns: {', '.join(missing_columns)}")

    return cleaned_data


def normalize_metabolomics_data(data):
    """
    Normalize metabolomics data using trained StandardScaler (cached).

    Args:
        data: Dictionary of metabolite values

    Returns:
        dict: Normalized values
    """
    scaler = _get_scaler()

    if scaler is not None:
        values_array = np.array([[data[col] for col in EXPECTED_COLUMNS]])
        scaled_values = scaler.transform(values_array)[0]
        return dict(zip(EXPECTED_COLUMNS, scaled_values))
    else:
        logger.warning("Trained scaler not found, using fallback normalization")
        reference_ranges = {
            'glucose': 5.5,      # mmol/L
            'lactate': 1.8,      # mmol/L
            'creatinine': 1.0,   # mg/dL
            'alanine': 300,      # µmol/L
            'citrate': 50,       # µmol/L
        }
        normalized = {}
        for metabolite, value in data.items():
            ref_value = reference_ranges.get(metabolite, 1.0)
            normalized[metabolite] = value / ref_value
        return normalized