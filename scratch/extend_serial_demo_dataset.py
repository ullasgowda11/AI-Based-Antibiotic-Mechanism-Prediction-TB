"""
Script: extend_serial_demo_dataset.py
Purpose: Extend serial demo dataset from 457 to exactly 500 verified pairs.
Adds 43 new verified pairs (CXR_00458.png -> CXR_00500.png, GENOMIC_00458.csv -> GENOMIC_00500.csv).
Preserves existing 457 pairs untouched.
"""

import os
import shutil
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "datasets", "processed")
SERIAL_DIR = os.path.join(PROCESSED_DIR, "serial_demo_dataset")
CXR_DIR = os.path.join(SERIAL_DIR, "cxr")
GEN_DIR = os.path.join(SERIAL_DIR, "genomics")
MANIFEST_PATH = os.path.join(SERIAL_DIR, "manifest.csv")
LOOKUP_PATH = os.path.join(SERIAL_DIR, "PAIR_LOOKUP.txt")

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

print("1. Reading existing manifest to verify 457 records...")
df_manifest_old = pd.read_csv(MANIFEST_PATH)
assert len(df_manifest_old) == 457, f"Expected 457, found {len(df_manifest_old)}"
existing_cids = set(df_manifest_old['condition_id'])

# Check existing files
for i in range(1, 458):
    s_str = f"{i:05d}"
    assert os.path.exists(os.path.join(CXR_DIR, f"CXR_{s_str}.png")), f"Missing CXR_{s_str}.png"
    assert os.path.exists(os.path.join(GEN_DIR, f"GENOMIC_{s_str}.csv")), f"Missing GENOMIC_{s_str}.csv"
print("[PASS] Existing 457 pairs verified intact.")

print("2. Selecting exactly 43 candidate pairs from remaining verified cohort...")
splits = pd.read_csv(os.path.join(PROCESSED_DIR, "splits.csv"))
gen = pd.read_csv(os.path.join(PROCESSED_DIR, "genomic_features.csv"))
cxr_man = pd.read_csv(os.path.join(PROCESSED_DIR, "cxr_manifest.csv"))
source_cxr_dir = os.path.join(PROCESSED_DIR, "cxr")

# Validation candidates sorted deterministically by condition_id
val_candidates = splits[(splits['split'] == 'validation') & (~splits['condition_id'].isin(existing_cids))].sort_values('condition_id').reset_index(drop=True)
selected_43 = val_candidates.head(43)
assert len(selected_43) == 43, f"Expected 43 candidates, got {len(selected_43)}"

cxr_p_map = dict(zip(cxr_man['condition_id'], cxr_man['patient_id']))
gen_p_map = dict(zip(gen['condition_id'], gen['patient_id']))
gen_row_map = gen.set_index('condition_id')

new_manifest_rows = []
new_lookup_lines = []

for idx, row in selected_43.iterrows():
    serial_int = 457 + idx + 1  # 458 to 500
    serial_str = f"{serial_int:05d}"
    cid = row['condition_id']
    pid_split = row['patient_id']
    split_name = row['split']

    assert cid not in existing_cids, f"Candidate {cid} already exists!"

    # Verify CXR file exists in source
    cxr_src = os.path.join(source_cxr_dir, f"{cid}.png")
    assert os.path.exists(cxr_src), f"Source CXR missing: {cxr_src}"

    # Verify Genomic row exists in source
    assert cid in gen_row_map.index, f"Source genomic missing: {cid}"
    gen_series = gen_row_map.loc[cid]

    # Verify Patient ID consistency
    pid_cxr = cxr_p_map.get(cid)
    pid_gen = gen_p_map.get(cid)
    assert pid_split == pid_cxr == pid_gen, f"Patient mismatch for {cid}"

    # Extract 36 genomic features
    gen_features_dict = {}
    for feat in GENOMIC_FEATURES_36:
        val = gen_series[feat]
        assert not pd.isna(val), f"NaN in feature {feat} for {cid}"
        if feat == 'age_of_onset':
            gen_features_dict[feat] = float(val)
        else:
            gen_features_dict[feat] = int(val) if float(val).is_integer() else float(val)

    # Destination filenames
    cxr_dst_name = f"CXR_{serial_str}.png"
    gen_dst_name = f"GENOMIC_{serial_str}.csv"
    cxr_dst_path = os.path.join(CXR_DIR, cxr_dst_name)
    gen_dst_path = os.path.join(GEN_DIR, gen_dst_name)

    # Copy CXR
    shutil.copy2(cxr_src, cxr_dst_path)

    # Write single-row genomic CSV (36 features strictly)
    df_single = pd.DataFrame([gen_features_dict], columns=GENOMIC_FEATURES_36)
    df_single.to_csv(gen_dst_path, index=False)

    new_manifest_rows.append({
        'serial_number': serial_str,
        'cxr_filename': cxr_dst_name,
        'genomic_filename': gen_dst_name,
        'condition_id': cid,
        'patient_id': pid_split,
        'split': split_name,
        'match_verified': 'TRUE'
    })

    new_lookup_lines.append(
        f"SAMPLE {serial_str}\n"
        f"CXR: {cxr_dst_name}\n"
        f"GENOMICS: {gen_dst_name}\n"
        f"CONDITION ID: {cid}\n"
        f"PATIENT ID: {pid_split}\n"
        f"SPLIT: {split_name.upper()}\n"
        f"VERIFIED: YES\n"
    )

print(f"[PASS] Successfully copied and generated {len(new_manifest_rows)} new pairs.")

print("3. Appending new records to manifest.csv...")
df_manifest_new = pd.DataFrame(new_manifest_rows)
# Combine: existing 457 records are preserved in original order, followed by 43 new records
df_manifest_full = pd.concat([df_manifest_old, df_manifest_new], ignore_index=True)
# Ensure serial_number is 5-digit formatted
df_manifest_full['serial_number'] = df_manifest_full['serial_number'].apply(lambda x: f"{int(x):05d}")
df_manifest_full.to_csv(MANIFEST_PATH, index=False)
print(f"[PASS] manifest.csv now has {len(df_manifest_full)} rows (00001 to 00500).")

print("4. Appending new records to PAIR_LOOKUP.txt...")
with open(LOOKUP_PATH, "a", encoding="utf-8") as f:
    f.write("\n" + "\n".join(new_lookup_lines))
print("[PASS] PAIR_LOOKUP.txt updated.")
