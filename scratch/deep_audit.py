import os
import pandas as pd

processed_dir = os.path.join("datasets", "processed")
mc_path = os.path.join(processed_dir, "master_cohort.csv")
cxr_m_path = os.path.join(processed_dir, "cxr_manifest.csv")
gen_path = os.path.join(processed_dir, "genomic_features.csv")
splits_path = os.path.join(processed_dir, "splits.csv")
cxr_dir = os.path.join(processed_dir, "cxr")

df_cxr = pd.read_csv(cxr_m_path)
df_gen = pd.read_csv(gen_path)
df_splits = pd.read_csv(splits_path)

print(f"df_cxr len: {len(df_cxr)}, unique condition_id: {df_cxr['condition_id'].nunique()}")
print(f"df_gen len: {len(df_gen)}, unique condition_id: {df_gen['condition_id'].nunique()}")
print(f"df_splits len: {len(df_splits)}, unique condition_id: {df_splits['condition_id'].nunique()}")

# Check set overlap
s_cxr = set(df_cxr['condition_id'])
s_gen = set(df_gen['condition_id'])
s_splits = set(df_splits['condition_id'])

print(f"CXR == Genomic condition_ids? {s_cxr == s_gen}")
print(f"Genomic == Splits condition_ids? {s_gen == s_splits}")

# Check files on disk
disk_files = set(os.listdir(cxr_dir))
expected_files = {f"{cid}.png" for cid in s_cxr}
print(f"All expected CXR files on disk? {expected_files.issubset(disk_files)}")
print(f"Disk files == expected files? {disk_files == expected_files}")

# Check patient_id consistency
gen_p_map = dict(zip(df_gen['condition_id'], df_gen['patient_id']))
cxr_p_map = dict(zip(df_cxr['condition_id'], df_cxr['patient_id']))
split_p_map = dict(zip(df_splits['condition_id'], df_splits['patient_id']))

patient_mismatches = []
for cid in s_cxr:
    gp = gen_p_map.get(cid)
    cp = cxr_p_map.get(cid)
    sp = split_p_map.get(cid)
    if gp != cp or gp != sp:
        patient_mismatches.append((cid, gp, cp, sp))

print(f"Patient ID mismatches across datasets: {len(patient_mismatches)}")

# Inspect genomic columns
print("\nGenomic features columns:")
print(df_gen.columns.tolist())

# Check splits breakdown
print("\nSplits breakdown:")
print(df_splits['split'].value_counts())

# Check extracted_image_path in cxr_manifest
print("\nSample extracted_image_path from cxr_manifest:")
print(df_cxr[['condition_id', 'extracted_image_path', 'original_relative_path']].head(5))
