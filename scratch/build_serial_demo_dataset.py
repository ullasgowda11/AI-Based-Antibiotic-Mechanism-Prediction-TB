"""
Script: build_serial_demo_dataset.py
Purpose: Construct the verified serial-numbered CXR <-> Genomic demo dataset (Phase 5).
Strictly non-destructive: Copies original assets, modifies zero training/split data.
"""

import os
import shutil
import pandas as pd

# Canonical directories
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "datasets", "processed")
OUTPUT_DIR = os.path.join(PROCESSED_DIR, "serial_demo_dataset")
OUTPUT_CXR_DIR = os.path.join(OUTPUT_DIR, "cxr")
OUTPUT_GEN_DIR = os.path.join(OUTPUT_DIR, "genomics")

os.makedirs(OUTPUT_CXR_DIR, exist_ok=True)
os.makedirs(OUTPUT_GEN_DIR, exist_ok=True)

# 36 canonical genomic features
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

print("1. Loading source datasets...")
df_splits = pd.read_csv(os.path.join(PROCESSED_DIR, "splits.csv"))
df_cxr_manifest = pd.read_csv(os.path.join(PROCESSED_DIR, "cxr_manifest.csv"))
df_genomic = pd.read_csv(os.path.join(PROCESSED_DIR, "genomic_features.csv"))

# Build index lookups
cxr_dir = os.path.join(PROCESSED_DIR, "cxr")
cxr_p_map = dict(zip(df_cxr_manifest['condition_id'], df_cxr_manifest['patient_id']))
gen_p_map = dict(zip(df_genomic['condition_id'], df_genomic['patient_id']))
gen_row_map = df_genomic.set_index('condition_id')

# Filter for TEST split conditions, sorted deterministically by condition_id
df_test = df_splits[df_splits['split'] == 'test'].sort_values('condition_id').reset_index(drop=True)
print(f"Total TEST split candidates: {len(df_test)}")

manifest_rows = []
lookup_lines = []

unmatched_cxr_count = 0
unmatched_gen_count = 0
condition_mismatch_count = 0
patient_mismatch_count = 0
duplicate_mapping_count = 0
genomic_schema_failures = 0

seen_conditions = set()
seen_serials = set()

for idx, row in df_test.iterrows():
    serial_int = idx + 1
    serial_str = f"{serial_int:05d}"
    cid = row['condition_id']
    pid_split = row['patient_id']
    split_name = row['split']

    if serial_str in seen_serials or cid in seen_conditions:
        duplicate_mapping_count += 1
        continue
    seen_serials.add(serial_str)
    seen_conditions.add(cid)

    # 1. Verify CXR file
    cxr_src = os.path.join(cxr_dir, f"{cid}.png")
    if not os.path.exists(cxr_src):
        unmatched_cxr_count += 1
        print(f"ERROR: CXR missing for {cid}")
        continue

    # 2. Verify Genomic row
    if cid not in gen_row_map.index:
        unmatched_gen_count += 1
        print(f"ERROR: Genomic row missing for {cid}")
        continue
    gen_series = gen_row_map.loc[cid]

    # 3. Verify Patient ID consistency
    pid_cxr = cxr_p_map.get(cid)
    pid_gen = gen_p_map.get(cid)

    if pid_split != pid_cxr or pid_split != pid_gen:
        patient_mismatch_count += 1
        print(f"ERROR: Patient mismatch for {cid}: split={pid_split}, cxr={pid_cxr}, gen={pid_gen}")
        continue

    # 4. Extract 36 genomic features
    gen_features_dict = {}
    schema_ok = True
    for feat in GENOMIC_FEATURES_36:
        if feat not in gen_series or pd.isna(gen_series[feat]):
            schema_ok = False
            break
        val = gen_series[feat]
        # Keep numeric format: int if integer, float if float (e.g. age_of_onset)
        if feat in ['age_of_onset']:
            gen_features_dict[feat] = float(val)
        else:
            gen_features_dict[feat] = int(val) if float(val).is_integer() else float(val)

    if not schema_ok:
        genomic_schema_failures += 1
        print(f"ERROR: Genomic schema failure for {cid}")
        continue

    # File names
    cxr_dst_name = f"CXR_{serial_str}.png"
    gen_dst_name = f"GENOMIC_{serial_str}.csv"
    cxr_dst_path = os.path.join(OUTPUT_CXR_DIR, cxr_dst_name)
    gen_dst_path = os.path.join(OUTPUT_GEN_DIR, gen_dst_name)

    # Copy CXR
    shutil.copy2(cxr_src, cxr_dst_path)

    # Write single-row genomic CSV (strictly 36 features, no target or ID columns)
    df_single = pd.DataFrame([gen_features_dict], columns=GENOMIC_FEATURES_36)
    df_single.to_csv(gen_dst_path, index=False)

    manifest_rows.append({
        'serial_number': serial_str,
        'cxr_filename': cxr_dst_name,
        'genomic_filename': gen_dst_name,
        'condition_id': cid,
        'patient_id': pid_split,
        'split': split_name,
        'match_verified': 'TRUE'
    })

    lookup_lines.append(
        f"SAMPLE {serial_str}\n"
        f"CXR: {cxr_dst_name}\n"
        f"GENOMICS: {gen_dst_name}\n"
        f"CONDITION ID: {cid}\n"
        f"PATIENT ID: {pid_split}\n"
        f"SPLIT: {split_name.upper()}\n"
        f"VERIFIED: YES\n"
    )

# Save manifest.csv
df_manifest = pd.DataFrame(manifest_rows)
manifest_path = os.path.join(OUTPUT_DIR, "manifest.csv")
df_manifest.to_csv(manifest_path, index=False)
print(f"Manifest written: {manifest_path} with {len(df_manifest)} entries.")

# Save PAIR_LOOKUP.txt
lookup_path = os.path.join(OUTPUT_DIR, "PAIR_LOOKUP.txt")
with open(lookup_path, "w", encoding="utf-8") as f:
    f.write("TB-OS V2.0 SERIAL DEMONSTRATION DATASET — QUICK PAIR LOOKUP\n")
    f.write("=" * 65 + "\n\n")
    f.write("\n".join(lookup_lines))
print(f"Quick lookup written: {lookup_path}")

print(f"\n--- Construction Summary ---")
print(f"Total verified pairs created: {len(df_manifest)}")
print(f"Unmatched CXRs: {unmatched_cxr_count}")
print(f"Unmatched Genomics: {unmatched_gen_count}")
print(f"Condition mismatches: {condition_mismatch_count}")
print(f"Patient mismatches: {patient_mismatch_count}")
print(f"Duplicate mappings: {duplicate_mapping_count}")
print(f"Genomic schema failures: {genomic_schema_failures}")
