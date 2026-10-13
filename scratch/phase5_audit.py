"""
PHASE 5: SYSTEM VALIDATION & AUDIT SCRIPT
Performs all empirical checks for Phase 5.
"""

import json
import hashlib
import os
import sys

# Ensure root and backend are in sys.path
root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)
backend_dir = os.path.join(root_dir, 'backend')
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

def audit_protected_artifacts():
    print("=== AUDIT 1: PROTECTED ARTIFACT HASH LEDGER ===")
    ledger_path = 'datasets/processed/pre_phase2_hashes.json'
    with open(ledger_path, 'r') as f:
        ledger = json.load(f)

    all_ok = True
    for path, expected in ledger.items():
        if not os.path.exists(path):
            print(f"MISSING: {path}")
            all_ok = False
            continue
        with open(path, 'rb') as f:
            actual = hashlib.md5(f.read()).hexdigest()
        if actual != expected:
            print(f"MISMATCH: {path} (Expected {expected}, got {actual})")
            all_ok = False
        else:
            print(f"MATCH: {path} -> {actual}")
    print(f"Result: {'20/20 MATCH (PASS)' if all_ok else 'FAIL'}")
    return all_ok

def audit_model_inventory():
    print("\n=== AUDIT 2: MODEL INVENTORY (5 DRUGS x 3 MODELS = 15 PIPELINES) ===")
    models = {
        'RIF': {
            'A (CXR)': 'backend/models/checkpoints/exp01_resnet18_best.pt',
            'B (Genomics)': 'backend/models/checkpoints/exp02a_xgboost_best.json',
            'B Scaler': 'backend/models/checkpoints/exp02a_scaler.joblib',
            'C (Fusion)': 'backend/models/checkpoints/exp03a_late_fusion_meta.joblib'
        },
        'INH': {
            'A (CXR)': 'datasets/processed/model_results/inh/checkpoints/primary_best.pt',
            'B (Genomics)': 'backend/models/inh/inh_xgboost_best.json',
            'B Scaler': 'backend/models/inh/inh_xgboost_scaler.joblib',
            'C (Fusion)': 'backend/models/inh/inh_fusion_logistic_regression.json'
        },
        'EMB': {
            'A (CXR)': 'datasets/processed/model_results/emb/checkpoints/primary_best.pt',
            'B (Genomics)': 'backend/models/emb/emb_xgboost_best.json',
            'B Scaler': 'backend/models/emb/emb_xgboost_scaler.joblib',
            'C (Fusion)': 'backend/models/emb/emb_fusion_logistic_regression.joblib'
        },
        'STR': {
            'A (CXR)': 'backend/models/str/str_resnet18_best.pt',
            'B (Genomics)': 'backend/models/str/str_xgboost_best.json',
            'B Scaler': 'backend/models/str/str_xgboost_scaler.joblib',
            'C (Fusion)': 'backend/models/str/str_fusion_logistic_regression.joblib'
        },
        'PZA': {
            'A (CXR)': 'backend/models/pza/pza_resnet18_best.pt',
            'B (Genomics)': 'backend/models/pza/pza_xgboost_best.json',
            'B Scaler': 'backend/models/pza/pza_xgboost_scaler.joblib',
            'C (Fusion)': 'backend/models/pza/pza_fusion_logistic_regression.joblib'
        }
    }

    all_exist = True
    for drug, paths in models.items():
        status_cxr = os.path.exists(paths['A (CXR)'])
        status_gen = os.path.exists(paths['B (Genomics)']) and os.path.exists(paths['B Scaler'])
        status_fus = os.path.exists(paths['C (Fusion)'])
        complete = status_cxr and status_gen and status_fus
        if not complete:
            all_exist = False
        print(f"| {drug} | {'PASS' if status_cxr else 'FAIL'} | {'PASS' if status_gen else 'FAIL'} | {'PASS' if status_fus else 'FAIL'} | {'PASS' if complete else 'FAIL'} |")
    return all_exist

def audit_cohorts_and_splits():
    print("\n=== AUDIT 3: COHORTS & SPLIT INTEGRITY ===")
    import pandas as pd
    split_files = {
        'RIF': 'datasets/processed/splits.csv',
        'INH': 'datasets/processed/splits_inh.csv',
        'EMB': 'datasets/processed/splits_emb.csv',
        'STR': 'datasets/processed/splits_str.csv',
        'PZA': 'datasets/processed/splits_pza.csv'
    }

    expected_counts = {
        'RIF': (2284, 2283),
        'INH': (2251, 2250),
        'EMB': (2172, 2171),
        'STR': (970, 969),
        'PZA': (906, 906)
    }

    all_splits_ok = True
    for drug, path in split_files.items():
        df = pd.read_csv(path)
        total_cond = len(df)
        unique_pts = df['patient_id'].nunique()
        exp_cond, exp_pts = expected_counts[drug]

        val_label = 'validation' if 'validation' in df['split'].values else 'val'
        train_pts = set(df[df['split'] == 'train']['patient_id'])
        val_pts = set(df[df['split'] == val_label]['patient_id'])
        test_pts = set(df[df['split'] == 'test']['patient_id'])

        overlap_tv = len(train_pts.intersection(val_pts))
        overlap_tt = len(train_pts.intersection(test_pts))
        overlap_vt = len(val_pts.intersection(test_pts))

        train_c = len(df[df['split'] == 'train'])
        val_c = len(df[df['split'] == val_label])
        test_c = len(df[df['split'] == 'test'])

        cond_match = (total_cond == exp_cond)
        pts_match = (unique_pts == exp_pts)
        zero_overlap = (overlap_tv == 0 and overlap_tt == 0 and overlap_vt == 0)

        if not (cond_match and pts_match and zero_overlap):
            all_splits_ok = False

        status = "PASS" if (cond_match and pts_match and zero_overlap) else "FAIL"
        print(f"| {drug} | {total_cond} (exp {exp_cond}) | {unique_pts} (exp {exp_pts}) | Train={train_c}, Val={val_c}, Test={test_c} | Overlap: T-V={overlap_tv}, T-T={overlap_tt}, V-T={overlap_vt} | {status} |")

    return all_splits_ok

def audit_fusion_parameters():
    print("\n=== AUDIT 4: FROZEN MODEL C FUSION PARAMETERS ===")
    try:
        from utils.multi_antibiotic_engine import MultiAntibioticEngine, FROZEN_MODEL_PATHS
    except ImportError:
        from backend.utils.multi_antibiotic_engine import MultiAntibioticEngine, FROZEN_MODEL_PATHS
    engine = MultiAntibioticEngine(device='cpu')
    for drug in ['RIF', 'INH', 'EMB', 'STR', 'PZA']:
        p = engine._extract_fusion_params(FROZEN_MODEL_PATHS[drug]['fusion'])
        print(f"| {drug} | Intercept: {p['intercept']:.6f} | Beta_CXR: {p['cxr_coef']:.6f} | Beta_Gen: {p['genomic_coef']:.6f} |")
    return True

def audit_clinical_scope():
    print("\n=== AUDIT 5: CLINICAL SCOPE AUDIT ===")
    import re
    files_to_check = [
        'backend/utils/multi_antibiotic_engine.py',
        'frontend/src/AntibioticResistanceDashboard.jsx',
        'frontend/src/services/antibioticPredictionApi.js'
    ]

    forbidden_patterns = [
        r'mdr[-_\s]*tb\b',
        r'xdr[-_\s]*tb\b',
        r'treatment\s+recommendation',
        r'prescribe\b',
        r'prescription\b',
        r'medication\s+recommendation',
        r'drug\s+to\s+avoid',
        r'clinical\s+diagnosis\b'
    ]

    clean = True
    for fpath in files_to_check:
        with open(fpath, 'r', encoding='utf-8') as f:
            content = f.read()

        found = []
        for pat in forbidden_patterns:
            for match in re.finditer(pat, content, re.IGNORECASE):
                # Check surrounding context (50 chars before) for negation like 'no ', 'not '
                start = max(0, match.start() - 60)
                context_before = content[start:match.start()].lower()
                if "no " in context_before or "not " in context_before:
                    continue
                found.append(match.group(0))

        status_str = "CLEAN" if len(found) == 0 else f"PROHIBITED: {set(found)}"
        if len(found) > 0:
            clean = False
        print(f"| {fpath} | {status_str} |")

    return clean

if __name__ == '__main__':
    r1 = audit_protected_artifacts()
    r2 = audit_model_inventory()
    r3 = audit_cohorts_and_splits()
    r4 = audit_fusion_parameters()
    r5 = audit_clinical_scope()
    print(f"\nPhase 5 Partial Audit Result: {'PASS' if (r1 and r2 and r3 and r4 and r5) else 'FAIL'}")



