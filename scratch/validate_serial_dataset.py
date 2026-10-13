"""
Script: validate_serial_dataset.py
Purpose: Rigorous automated verification of the serial-numbered demo dataset.
Validates:
1. Every file exists on disk
2. Every pairing matches condition_id and patient_id
3. Schema of all 457 genomic CSVs (exactly 36 canonical features, 1 data row, no NaNs, no DST target leakage)
4. Checks duplicates (0 duplicate serials, 0 duplicate CXRs, 0 duplicate genomics)
5. Calls live backend API (POST /api/antibiotics/predict) on multiple sample pairs
6. Verifies HTTP 200 and all 5 antibiotic predictions returned
"""

import os
import requests
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "datasets", "processed")
SERIAL_DIR = os.path.join(PROCESSED_DIR, "serial_demo_dataset")
CXR_DIR = os.path.join(SERIAL_DIR, "cxr")
GEN_DIR = os.path.join(SERIAL_DIR, "genomics")
MANIFEST_PATH = os.path.join(SERIAL_DIR, "manifest.csv")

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

print("=== STARTING RIGOROUS DATASET VALIDATION ===")

assert os.path.exists(MANIFEST_PATH), f"Manifest missing: {MANIFEST_PATH}"
df_manifest = pd.read_csv(MANIFEST_PATH)
print(f"Loaded manifest with {len(df_manifest)} records.")

# 1. Check Manifest schema
required_cols = ['serial_number', 'cxr_filename', 'genomic_filename', 'condition_id', 'patient_id', 'split', 'match_verified']
for col in required_cols:
    assert col in df_manifest.columns, f"Manifest missing column: {col}"
print("[PASS] Manifest column schema verified.")

# 2. Check duplicates
assert df_manifest['serial_number'].nunique() == len(df_manifest), "Duplicate serial numbers found!"
assert df_manifest['cxr_filename'].nunique() == len(df_manifest), "Duplicate CXR filenames found!"
assert df_manifest['genomic_filename'].nunique() == len(df_manifest), "Duplicate genomic filenames found!"
assert df_manifest['condition_id'].nunique() == len(df_manifest), "Duplicate condition_ids found!"
print("[PASS] Zero duplicate serials, CXRs, genomics, or condition_ids.")

# 3. Reference source data checks
df_splits = pd.read_csv(os.path.join(PROCESSED_DIR, "splits.csv"))
df_cxr_manifest = pd.read_csv(os.path.join(PROCESSED_DIR, "cxr_manifest.csv"))
df_genomic = pd.read_csv(os.path.join(PROCESSED_DIR, "genomic_features.csv"))

cxr_p_map = dict(zip(df_cxr_manifest['condition_id'], df_cxr_manifest['patient_id']))
gen_p_map = dict(zip(df_genomic['condition_id'], df_genomic['patient_id']))
split_map = dict(zip(df_splits['condition_id'], df_splits['split']))
split_p_map = dict(zip(df_splits['condition_id'], df_splits['patient_id']))

cxr_missing = 0
gen_missing = 0
schema_errors = 0
leakage_errors = 0
patient_mismatches = 0
split_mismatches = 0

for idx, row in df_manifest.iterrows():
    s_num = str(row['serial_number']).zfill(5)
    cxr_file = os.path.join(CXR_DIR, row['cxr_filename'])
    gen_file = os.path.join(GEN_DIR, row['genomic_filename'])
    cid = row['condition_id']
    pid = row['patient_id']
    split = row['split']

    # File existence
    if not os.path.exists(cxr_file):
        cxr_missing += 1
    if not os.path.exists(gen_file):
        gen_missing += 1

    # Patient ID match
    if cxr_p_map.get(cid) != pid or gen_p_map.get(cid) != pid or split_p_map.get(cid) != pid:
        patient_mismatches += 1

    # Split check
    if split_map.get(cid) != split or split != 'test':
        split_mismatches += 1

    # Genomic CSV Schema check
    df_g = pd.read_csv(gen_file)
    if list(df_g.columns) != GENOMIC_FEATURES_36:
        schema_errors += 1
    if len(df_g) != 1:
        schema_errors += 1
    if df_g.isnull().sum().sum() > 0:
        schema_errors += 1

    # Leakage check: ensure no DST labels or target columns
    for bad_col in ['dst_pheno_rifampicin', 'dst_pheno_isoniazid', 'dst_pheno_ethambutol',
                    'dst_pheno_streptomycin', 'dst_pheno_pyrazinamide', 'target_rifampicin',
                    'condition_id', 'patient_id', 'split']:
        if bad_col in df_g.columns:
            leakage_errors += 1

print(f"Checked all {len(df_manifest)} pairs:")
print(f" - CXR missing: {cxr_missing}")
print(f" - Genomic missing: {gen_missing}")
print(f" - Patient mismatches: {patient_mismatches}")
print(f" - Split mismatches: {split_mismatches}")
print(f" - Schema errors: {schema_errors}")
print(f" - Target leakage errors: {leakage_errors}")

assert cxr_missing == 0
assert gen_missing == 0
assert patient_mismatches == 0
assert split_mismatches == 0
assert schema_errors == 0
assert leakage_errors == 0

print("[PASS] All 457 pairs passed comprehensive forensic integrity check.")

# 4. Live API Compatibility Tests on 5 pairs
print("\n=== RUNNING LIVE API COMPATIBILITY TESTS ===")
api_url = "http://127.0.0.1:5000/api/antibiotics/predict"
test_serials = ["00001", "00002", "00003", "00004", "00005"]
api_test_results = []

for s_num in test_serials:
    row = df_manifest[df_manifest['serial_number'] == int(s_num)].iloc[0]
    cxr_path = os.path.join(CXR_DIR, row['cxr_filename'])
    gen_path = os.path.join(GEN_DIR, row['genomic_filename'])

    with open(cxr_path, 'rb') as f_img, open(gen_path, 'rb') as f_gen:
        files = {
            'image': (row['cxr_filename'], f_img, 'image/png'),
            'genomics': (row['genomic_filename'], f_gen, 'text/csv')
        }
        data = {
            'patient_id': row['patient_id'],
            'condition_id': row['condition_id']
        }
        resp = requests.post(api_url, files=files, data=data, timeout=30)

    assert resp.status_code == 200, f"API failed with {resp.status_code}: {resp.text}"
    res_json = resp.json()
    assert res_json.get('status') == 'success'
    predictions = res_json.get('predictions', {})
    for drug in ['RIF', 'INH', 'EMB', 'STR', 'PZA']:
        assert drug in predictions, f"Missing prediction for {drug}"
        assert 'probability' in predictions[drug]
        assert 'prediction' in predictions[drug]

    highest = res_json.get('highest_predicted_resistance', {})
    print(f"Sample {s_num} API Response: HTTP 200 SUCCESS")
    print(f"  Highest: {highest.get('antibiotic_name')} ({highest.get('percentage'):.2f}%)")
    for drug in ['RIF', 'INH', 'EMB', 'STR', 'PZA']:
        p_item = predictions[drug]
        print(f"  - {drug}: {p_item['percentage']:.2f}% -> {p_item['prediction']}")

    api_test_results.append({
        'serial': s_num,
        'status': resp.status_code,
        'highest': f"{highest.get('antibiotic_name')} ({highest.get('percentage'):.2f}%)"
    })

print(f"\n[PASS] All {len(test_serials)} live API tests succeeded with HTTP 200 and all 5 antibiotic predictions.")
