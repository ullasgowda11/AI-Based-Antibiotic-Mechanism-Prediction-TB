"""
Multi-Antibiotic Inference Engine (Phase 2)
===========================================
Production-grade, read-only inference engine integrating the 15 frozen models
(5 antibiotics x 3 tiers: CXR ResNet-18, Genomic XGBoost, Late Fusion)
for independent antibiotic resistance prediction in Mycobacterium tuberculosis.

Antibiotics:
1. RIF — Rifampicin (dst_pheno_rifampicin)
2. INH — Isoniazid (dst_pheno_isoniazid)
3. EMB — Ethambutol (dst_pheno_ethambutol)
4. STR — Streptomycin (dst_pheno_streptomycin)
5. PZA — Pyrazinamide (dst_pheno_pyrazinamide)

Mathematical & Architectural Guarantees:
- Independent binary resistance predictions via Sigmoid activation.
- NO multiclass probability competition or probability normalization.
- Frozen Model C late fusion: z = beta_0 + beta_cxr * logit(p_cxr) + beta_gen * logit(p_gen)
- Numerical probability clipping with epsilon = 1e-6.
- Strict single-initialization model caching (in-memory singleton).
- Zero retraining, zero recalibration, zero file mutation.
- Provisional research threshold = 0.50 (NOT clinically validated).
"""

import os
import io
import json
import logging
from typing import Dict, Any, Union, Optional

import numpy as np
import pandas as pd
from PIL import Image
import joblib
import xgboost as xgb
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms

logger = logging.getLogger("MultiAntibioticEngine")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

# ── Canonical 36 Genomic Predictor Features ───────────────────────────────────
GENOMIC_FEATURES_36 = [
    'lin_Conflicting', 'lin_La1', 'lin_La2', 'lin_lineage2', 'lin_lineage2;lineage4',
    'lin_lineage3', 'lin_lineage4', 'n_genomic_specimens', 'n_sequencing_runs',
    'sex_Female', 'sex_Male', 'age_of_onset', 'mut_gene_katg', 'mut_gene_rpob',
    'mut_gene_embb', 'mut_gene_rpsl', 'mut_gene_pnca', 'mut_gene_fabg1',
    'mut_gene_gyra', 'mut_gene_rrs', 'mut_gene_eis', 'mut_gene_etha',
    'mut_gene_emba', 'mut_gene_gid', 'mut_gene_rpoc', 'mut_gene_inha',
    'mut_gene_alr', 'mut_gene_gyrb', 'mut_gene_folc', 'mut_gene_thyx',
    'mut_gene_tlya', 'mut_gene_thya', 'mut_gene_ahpc', 'mut_gene_ald',
    'mut_gene_ddn', 'mut_gene_rplc'
]

# RIF scaler was fitted on only these 3 continuous numeric columns
RIF_NUM_COLS = ["age_of_onset", "n_genomic_specimens", "n_sequencing_runs"]

# Baseline imputations for missing features
DEFAULT_GENOMIC_VALUES = {
    'age_of_onset': 35.0,
    'n_genomic_specimens': 1.0,
    'n_sequencing_runs': 1.0,
}

# Metadata per antibiotic
ANTIBIOTIC_METADATA = {
    "RIF": {
        "antibiotic_name": "Rifampicin",
        "target_field": "dst_pheno_rifampicin",
    },
    "INH": {
        "antibiotic_name": "Isoniazid",
        "target_field": "dst_pheno_isoniazid",
    },
    "EMB": {
        "antibiotic_name": "Ethambutol",
        "target_field": "dst_pheno_ethambutol",
    },
    "STR": {
        "antibiotic_name": "Streptomycin",
        "target_field": "dst_pheno_streptomycin",
    },
    "PZA": {
        "antibiotic_name": "Pyrazinamide",
        "target_field": "dst_pheno_pyrazinamide",
    },
}

PROVISIONAL_RESEARCH_THRESHOLD = 0.50
THRESHOLD_TYPE_LABEL = "Provisional Research Threshold — Not Clinically Validated"
RESEARCH_DISCLAIMER = (
    "PROVISIONAL RESEARCH PROTOTYPE: For investigational and educational use only. "
    "Not clinically validated for medical diagnosis or treatment decisions. "
    "All predictions reflect independent research model outputs."
)

# ── Base Directories ─────────────────────────────────────────────────────────
_UTILS_DIR = os.path.dirname(os.path.abspath(__file__))
_BACKEND_DIR = os.path.dirname(_UTILS_DIR)
_ROOT_DIR = os.path.dirname(_BACKEND_DIR)

# Exact paths verified in Phase 1 Architecture Report
FROZEN_MODEL_PATHS = {
    "RIF": {
        "cxr": os.path.join(_BACKEND_DIR, "models", "checkpoints", "exp01_resnet18_best.pt"),
        "genomic": os.path.join(_BACKEND_DIR, "models", "checkpoints", "exp02a_xgboost_best.json"),
        "scaler": os.path.join(_BACKEND_DIR, "models", "checkpoints", "exp02a_scaler.joblib"),
        "fusion": os.path.join(_BACKEND_DIR, "models", "checkpoints", "exp03a_late_fusion_meta.joblib"),
    },
    "INH": {
        "cxr": os.path.join(_ROOT_DIR, "datasets", "processed", "model_results", "inh", "checkpoints", "primary_best.pt"),
        "genomic": os.path.join(_BACKEND_DIR, "models", "inh", "inh_xgboost_best.json"),
        "scaler": os.path.join(_BACKEND_DIR, "models", "inh", "inh_xgboost_scaler.joblib"),
        "fusion": os.path.join(_BACKEND_DIR, "models", "inh", "inh_fusion_logistic_regression.json"),
    },
    "EMB": {
        "cxr": os.path.join(_ROOT_DIR, "datasets", "processed", "model_results", "emb", "checkpoints", "primary_best.pt"),
        "genomic": os.path.join(_BACKEND_DIR, "models", "emb", "emb_xgboost_best.json"),
        "scaler": os.path.join(_BACKEND_DIR, "models", "emb", "emb_xgboost_scaler.joblib"),
        "fusion": os.path.join(_BACKEND_DIR, "models", "emb", "emb_fusion_logistic_regression.joblib"),
    },
    "STR": {
        "cxr": os.path.join(_BACKEND_DIR, "models", "str", "str_resnet18_best.pt"),
        "genomic": os.path.join(_BACKEND_DIR, "models", "str", "str_xgboost_best.json"),
        "scaler": os.path.join(_BACKEND_DIR, "models", "str", "str_xgboost_scaler.joblib"),
        "fusion": os.path.join(_BACKEND_DIR, "models", "str", "str_fusion_logistic_regression.joblib"),
    },
    "PZA": {
        "cxr": os.path.join(_BACKEND_DIR, "models", "pza", "pza_resnet18_best.pt"),
        "genomic": os.path.join(_BACKEND_DIR, "models", "pza", "pza_xgboost_best.json"),
        "scaler": os.path.join(_BACKEND_DIR, "models", "pza", "pza_xgboost_scaler.joblib"),
        "fusion": os.path.join(_BACKEND_DIR, "models", "pza", "pza_fusion_logistic_regression.joblib"),
    },
}


def logit(p: float, eps: float = 1e-6) -> float:
    """Computes logit transform with numerical clipping."""
    p_clipped = np.clip(p, eps, 1.0 - eps)
    return float(np.log(p_clipped / (1.0 - p_clipped)))


def sigmoid(z: float) -> float:
    """Computes standard logistic sigmoid function."""
    return float(1.0 / (1.0 + np.exp(-z)))


class MultiAntibioticEngine:
    """
    Singleton inference engine orchestrating all 15 frozen models
    for RIF, INH, EMB, STR, and PZA resistance prediction.
    """

    def __init__(self, device: Optional[str] = None):
        """
        Initializes the engine and loads all 15 model components into memory once.
        Verifies the existence of every frozen artifact before loading.
        """
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        logger.info(f"Initializing MultiAntibioticEngine on device: {self.device}")

        # Standardized CXR transform: 224x224 RGB, ImageNet normalization
        self.cxr_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        # Separate namespaces for each antibiotic
        self.models: Dict[str, Dict[str, Any]] = {
            "RIF": {},
            "INH": {},
            "EMB": {},
            "STR": {},
            "PZA": {},
        }

        self._verify_artifacts()
        self._load_all_models()
        logger.info("MultiAntibioticEngine successfully initialized with all 15 models loaded.")

    def _verify_artifacts(self) -> None:
        """Verifies that all 20 required artifact files exist on disk."""
        missing = []
        for drug, paths in FROZEN_MODEL_PATHS.items():
            for comp, path in paths.items():
                if not os.path.exists(path):
                    missing.append(f"{drug} {comp}: {path}")

        if missing:
            err_msg = f"Fatal: Missing required frozen model artifacts:\n" + "\n".join(missing)
            logger.error(err_msg)
            raise RuntimeError(err_msg)

    def _load_all_models(self) -> None:
        """Loads and caches all Model A, Model B, Scaler, and Model C components."""
        for drug in ["RIF", "INH", "EMB", "STR", "PZA"]:
            paths = FROZEN_MODEL_PATHS[drug]

            # ── 1. Model A (CXR ResNet-18) ───────────────────────────────────
            cxr_path = paths["cxr"]
            state_dict = torch.load(cxr_path, map_location=self.device, weights_only=True)
            model_a = models.resnet18(weights=None)
            if "fc.1.weight" in state_dict:
                # RIF and INH used Dropout + Linear head
                model_a.fc = nn.Sequential(nn.Dropout(p=0.3), nn.Linear(512, 1))
            else:
                # EMB, STR, PZA used direct Linear head
                model_a.fc = nn.Linear(512, 1)

            model_a.load_state_dict(state_dict)
            model_a = model_a.to(self.device)
            model_a.eval()
            self.models[drug]["cxr"] = model_a

            # ── 2. Model B Scaler ────────────────────────────────────────────
            scaler_path = paths["scaler"]
            scaler = joblib.load(scaler_path)
            self.models[drug]["scaler"] = scaler

            # ── 3. Model B (Genomic XGBoost) ─────────────────────────────────
            xgb_path = paths["genomic"]
            booster = xgb.Booster()
            booster.load_model(xgb_path)
            self.models[drug]["genomic"] = booster

            # ── 4. Model C (Late Fusion Parameters) ──────────────────────────
            fusion_path = paths["fusion"]
            fusion_params = self._extract_fusion_params(fusion_path)
            self.models[drug]["fusion"] = fusion_params

            logger.info(f"Loaded {drug} pipeline: Model A (ResNet-18), Model B (XGBoost), Scaler, Model C (Late Fusion)")

    @staticmethod
    def _extract_fusion_params(path: str) -> Dict[str, float]:
        """
        Extracts cxr_coef, genomic_coef, and intercept from the frozen Model C artifact.
        Handles scikit-learn LogisticRegression models, dict pickles, and JSON specifications.
        """
        if path.endswith(".json"):
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        else:
            data = joblib.load(path)

        if hasattr(data, "coef_"):
            cxr_coef = float(data.coef_[0][0])
            gen_coef = float(data.coef_[0][1])
            intercept = float(data.intercept_[0])
        elif isinstance(data, dict):
            intercept = float(data["intercept"])
            w = data["weights"]
            if isinstance(w, (list, tuple)):
                cxr_coef = float(w[0])
                gen_coef = float(w[1])
            elif isinstance(w, dict):
                cxr_coef = float(w.get("cxr_logit_coef", w.get("cxr", 0.0)))
                gen_coef = float(w.get("genomic_logit_coef", w.get("genomic", 0.0)))
            else:
                raise ValueError(f"Unrecognized weights format in {path}: {type(w)}")
        else:
            raise ValueError(f"Unrecognized fusion model object in {path}: {type(data)}")

        return {
            "cxr_coef": cxr_coef,
            "genomic_coef": gen_coef,
            "intercept": intercept,
        }

    def _prepare_image_tensor(self, image_input: Union[Image.Image, bytes, io.BytesIO, str, Any]) -> torch.Tensor:
        """
        Converts input image to standardized RGB tensor of shape [1, 3, 224, 224].
        """
        if isinstance(image_input, Image.Image):
            pil_img = image_input.convert("RGB")
        elif isinstance(image_input, (bytes, bytearray)):
            pil_img = Image.open(io.BytesIO(image_input)).convert("RGB")
        elif isinstance(image_input, io.BytesIO):
            pil_img = Image.open(image_input).convert("RGB")
        elif isinstance(image_input, str):
            if not os.path.exists(image_input):
                raise FileNotFoundError(f"Image path does not exist: {image_input}")
            pil_img = Image.open(image_input).convert("RGB")
        elif hasattr(image_input, "read"):
            # Supports Flask FileStorage or file-like objects
            image_input.seek(0)
            pil_img = Image.open(io.BytesIO(image_input.read())).convert("RGB")
        else:
            raise ValueError(f"Unsupported image input type: {type(image_input)}")

        tensor = self.cxr_transform(pil_img)  # shape: [3, 224, 224]
        return tensor.unsqueeze(0).to(self.device)  # shape: [1, 3, 224, 224]

    def _prepare_genomic_dataframe(self, genomic_input: Union[Dict[str, Any], pd.DataFrame, pd.Series, str, io.StringIO, Any]) -> pd.DataFrame:
        """
        Validates, imputes, and orders input genomic data strictly into the canonical 36 features.
        """
        if isinstance(genomic_input, dict):
            row_dict = genomic_input.copy()
        elif isinstance(genomic_input, pd.DataFrame):
            if len(genomic_input) == 0:
                raise ValueError("Empty DataFrame provided for genomic input.")
            row_dict = genomic_input.iloc[0].to_dict()
        elif isinstance(genomic_input, pd.Series):
            row_dict = genomic_input.to_dict()
        elif isinstance(genomic_input, str):
            # Check if JSON string
            text = genomic_input.strip()
            if text.startswith("{") and text.endswith("}"):
                row_dict = json.loads(text)
            elif os.path.exists(text):
                df = pd.read_csv(text)
                row_dict = df.iloc[0].to_dict()
            else:
                # Attempt CSV string parse
                df = pd.read_csv(io.StringIO(text))
                row_dict = df.iloc[0].to_dict()
        elif hasattr(genomic_input, "read"):
            genomic_input.seek(0)
            content = genomic_input.read()
            if isinstance(content, bytes):
                content = content.decode("utf-8", errors="replace")
            content = content.strip()
            if content.startswith("{") and content.endswith("}"):
                row_dict = json.loads(content)
            else:
                df = pd.read_csv(io.StringIO(content))
                row_dict = df.iloc[0].to_dict()
        else:
            raise ValueError(f"Unsupported genomic input type: {type(genomic_input)}")

        # Construct row with canonical 36 columns and explicit imputations
        processed_row = {}
        for feature in GENOMIC_FEATURES_36:
            if feature in row_dict and row_dict[feature] is not None and not pd.isna(row_dict[feature]):
                try:
                    processed_row[feature] = float(row_dict[feature])
                except (ValueError, TypeError):
                    processed_row[feature] = DEFAULT_GENOMIC_VALUES.get(feature, 0.0)
            else:
                # Apply standard baseline imputation
                processed_row[feature] = DEFAULT_GENOMIC_VALUES.get(feature, 0.0)

        # Explicitly return 1-row DataFrame strictly ordered by GENOMIC_FEATURES_36
        df_out = pd.DataFrame([processed_row], columns=GENOMIC_FEATURES_36)
        return df_out

    def predict(
        self,
        image: Union[Image.Image, bytes, io.BytesIO, str, Any],
        genomic_data: Union[Dict[str, Any], pd.DataFrame, pd.Series, str, Any],
        patient_id: Optional[str] = None,
        condition_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Executes end-to-end multimodal inference across all 5 independent antibiotic pipelines.

        Args:
            image: Chest X-ray image (PIL Image, bytes, file path, or FileStorage).
            genomic_data: 36-feature genomic vector (dict, DataFrame, Series, CSV/JSON string).
            patient_id: Optional tracking identifier.
            condition_id: Optional tracking identifier.

        Returns:
            Structured dictionary adhering to the Phase 1 Unified Response Schema.
        """
        img_tensor = self._prepare_image_tensor(image)
        genomic_df = self._prepare_genomic_dataframe(genomic_data)

        predictions_dict = {}
        highest_antibiotic = None
        highest_prob = -1.0

        for drug in ["RIF", "INH", "EMB", "STR", "PZA"]:
            meta = ANTIBIOTIC_METADATA[drug]
            pipeline = self.models[drug]

            # ── 1. Model A Inference (CXR) ───────────────────────────────────
            with torch.no_grad():
                cxr_logit_out = pipeline["cxr"](img_tensor).squeeze(-1)
                p_cxr = torch.sigmoid(cxr_logit_out).item()
                p_cxr = float(np.clip(p_cxr, 0.0, 1.0))

            # ── 2. Model B Preprocessing & Inference (Genomics) ──────────────
            scaler = pipeline["scaler"]
            if drug == "RIF":
                # RIF scaler was fitted on only the 3 continuous features
                scaled_df = genomic_df.copy()
                scaled_df[RIF_NUM_COLS] = scaler.transform(scaled_df[RIF_NUM_COLS])
            else:
                # INH, EMB, STR, PZA scalers were fitted on all 36 features
                scaled_arr = scaler.transform(genomic_df[GENOMIC_FEATURES_36])
                scaled_df = pd.DataFrame(scaled_arr, columns=GENOMIC_FEATURES_36)

            dmatrix = xgb.DMatrix(scaled_df)
            p_genomic = float(pipeline["genomic"].predict(dmatrix)[0])
            p_genomic = float(np.clip(p_genomic, 0.0, 1.0))

            # ── 3. Model C Late Fusion (Logistic Regression) ─────────────────
            l_cxr = logit(p_cxr, eps=1e-6)
            l_gen = logit(p_genomic, eps=1e-6)

            fusion_params = pipeline["fusion"]
            z = (
                fusion_params["intercept"]
                + fusion_params["cxr_coef"] * l_cxr
                + fusion_params["genomic_coef"] * l_gen
            )
            p_fusion = sigmoid(z)
            p_fusion = float(np.clip(p_fusion, 0.0, 1.0))

            # Research classification (provisional 0.50 cutoff)
            prediction_label = "Resistant" if p_fusion >= PROVISIONAL_RESEARCH_THRESHOLD else "Sensitive"
            pct = round(p_fusion * 100.0, 2)

            predictions_dict[drug] = {
                "antibiotic_name": meta["antibiotic_name"],
                "target_field": meta["target_field"],
                "probability": round(p_fusion, 4),
                "percentage": pct,
                "prediction": prediction_label,
                "model_breakdown": {
                    "cxr_probability": round(p_cxr, 4),
                    "genomic_probability": round(p_genomic, 4),
                    "fusion_probability": round(p_fusion, 4),
                },
            }

            # Numerical maximum tracking (strictly for ranking display)
            if p_fusion > highest_prob:
                highest_prob = p_fusion
                highest_antibiotic = drug

        response = {
            "status": "success",
            "patient_id": patient_id or "PT-ANON-0001",
            "condition_id": condition_id or "COND-ANON-0001",
            "threshold": PROVISIONAL_RESEARCH_THRESHOLD,
            "threshold_type": THRESHOLD_TYPE_LABEL,
            "disclaimer": RESEARCH_DISCLAIMER,
            "predictions": predictions_dict,
            "highest_predicted_resistance": {
                "antibiotic": highest_antibiotic,
                "antibiotic_name": ANTIBIOTIC_METADATA[highest_antibiotic]["antibiotic_name"],
                "probability": round(highest_prob, 4),
                "percentage": round(highest_prob * 100.0, 2),
            },
        }

        return response


# ── Global Singleton Accessor ────────────────────────────────────────────────
_ENGINE_INSTANCE: Optional[MultiAntibioticEngine] = None


def get_multi_antibiotic_engine(device: Optional[str] = None) -> MultiAntibioticEngine:
    """Returns the process-wide cached singleton instance of MultiAntibioticEngine."""
    global _ENGINE_INSTANCE
    if _ENGINE_INSTANCE is None:
        _ENGINE_INSTANCE = MultiAntibioticEngine(device=device)
    return _ENGINE_INSTANCE
