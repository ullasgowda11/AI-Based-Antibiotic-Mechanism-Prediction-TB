"""
Shared Model Class Definitions for TB Detection
=================================================
Single source of truth for TBEnsemble and MetaEnsemble classes.
Both training scripts and app.py MUST import from here to ensure
joblib.load() can reconstruct the exact same class that was serialized.
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

SEED = 42


class TBEnsemble:
    """
    RF + GBM soft-vote ensemble for TB image classification.
    Input:  42-dim ViT patch-attention feature vector
    Output: binary class (0 = No TB, 1 = TB Detected)

    Combines predictions: P = 0.4 * RF + 0.6 * GBM
    """

    def __init__(self):
        self.rf_pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(
                n_estimators=500,
                max_depth=None,
                min_samples_split=4,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=SEED,
                n_jobs=-1,
            )),
        ])
        self.gbm_pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", GradientBoostingClassifier(
                n_estimators=400,
                learning_rate=0.04,
                max_depth=4,
                subsample=0.8,
                min_samples_split=6,
                min_samples_leaf=3,
                random_state=SEED,
            )),
        ])
        self.rf_weight = 0.4
        self.gbm_weight = 0.6
        self.classes_ = np.array([0, 1])

    def fit(self, X, y, sample_weight=None):
        self.rf_pipe.fit(X, y, clf__sample_weight=sample_weight)
        self.gbm_pipe.fit(X, y, clf__sample_weight=sample_weight)
        return self

    def predict_proba(self, X):
        p_rf = self.rf_pipe.predict_proba(X)
        p_gbm = self.gbm_pipe.predict_proba(X)
        return self.rf_weight * p_rf + self.gbm_weight * p_gbm

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    # Required for sklearn compatibility
    def get_params(self, deep=True):
        return {}

    def set_params(self, **params):
        return self


class MetaEnsemble:
    """
    RF + GBM soft-vote ensemble for metabolomics classification.
    Input:  60-dim feature vector (30 pos-ion + 30 neg-ion metabolite cols)
    Output: binary class (0 = No TB, 1 = TB Detected)

    Combines predictions: P = 0.4 * RF + 0.6 * GBM
    """

    def __init__(self, n_features=60):
        self.n_features = n_features
        self.classes_ = np.array([0, 1])
        self.rf_pipe = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", RandomForestClassifier(
                n_estimators=300,
                max_depth=None,
                min_samples_split=2,
                min_samples_leaf=1,
                class_weight="balanced",
                random_state=SEED,
                n_jobs=-1,
            )),
        ])
        self.gbm_pipe = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", GradientBoostingClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=3,
                subsample=0.8,
                random_state=SEED,
            )),
        ])

    def fit(self, X, y, sample_weight=None):
        self.rf_pipe.fit(X, y, clf__sample_weight=sample_weight)
        self.gbm_pipe.fit(X, y, clf__sample_weight=sample_weight)
        return self

    def predict_proba(self, X):
        p_rf = self.rf_pipe.predict_proba(X)
        p_gbm = self.gbm_pipe.predict_proba(X)
        return 0.4 * p_rf + 0.6 * p_gbm

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
