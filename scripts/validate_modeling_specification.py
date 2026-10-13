import os
import sys
import datetime
import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit

PROJECT_ROOT = r"C:\Users\Ullas gowda\OneDrive\Desktop\Major Project"
MASTER_CSV   = os.path.join(PROJECT_ROOT, "datasets", "processed", "master_cohort.csv")
IMG_SRC      = r"C:\Users\Ullas gowda\Downloads\March2025\TB_Portals_Published_CXR_Data_March_2025\TB_Portals_Published_Imaging_Data_March_2025\TB_Portals_CXRs_March_2025.csv"

OUTPUT_DIR   = os.path.join(PROJECT_ROOT, "datasets", "processed")

def log(msg):
    line = f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line)

log("Loading master cohort...")
df = pd.read_csv(MASTER_CSV, low_memory=False)
log(f"Master cohort: {len(df):,} rows x {len(df.columns)} columns")

# Filter linked cohort
linked = df[
    df["imaging_available"].astype(bool) &
    df["genomic_available"].astype(bool) &
    df["dst_available"].astype(bool)
].copy().reset_index(drop=True)
log(f"3-Way Linked conditions: {len(linked):,}")

# Filter normal CXR conditions
img_raw = pd.read_csv(IMG_SRC, low_memory=False, dtype=str)
for c in img_raw.columns:
    img_raw[c] = img_raw[c].str.strip()

linked_ids = set(linked["condition_id"])
img_linked = img_raw[img_raw["condition_id"].isin(linked_ids)].copy()
normal_img = img_linked[img_linked["cxr_outlier"].str.lower() == "normal"]
usable_cxr_conds = set(normal_img["condition_id"])
log(f"Conditions with >=1 normal CXR series: {len(usable_cxr_conds):,}")

linked["has_normal_cxr"] = linked["condition_id"].isin(usable_cxr_conds)

# Primary target: dst_pheno_rifampicin
linked["rif_pheno_valid"] = linked["dst_pheno_rifampicin"].isin(["R", "S"])

eligible = linked[linked["has_normal_cxr"] & linked["rif_pheno_valid"]].copy().reset_index(drop=True)
log(f"Eligible Multimodal Cohort for Rifampicin DST Model: {len(eligible):,} conditions")

target_dist = eligible["dst_pheno_rifampicin"].value_counts()
log(f"Target distribution (dst_pheno_rifampicin): R={target_dist.get('R',0)}, S={target_dist.get('S',0)} ({100*target_dist.get('R',0)/len(eligible):.1f}% R)")

# Patient grouping check
n_unique_patients = eligible["patient_id"].nunique()
log(f"Unique patient_ids in eligible cohort: {n_unique_patients:,}")

# Patient-grouped 70/10/20 train/val/test split
gss_outer = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
train_val_idx, test_idx = next(gss_outer.split(eligible, eligible["dst_pheno_rifampicin"], groups=eligible["patient_id"]))

train_val_df = eligible.iloc[train_val_idx].reset_index(drop=True)
test_df      = eligible.iloc[test_idx].reset_index(drop=True)

# 10% of total is ~ 1/8th (12.5%) of train_val
gss_inner = GroupShuffleSplit(n_splits=1, test_size=0.125, random_state=42)
train_idx, val_idx = next(gss_inner.split(train_val_df, train_val_df["dst_pheno_rifampicin"], groups=train_val_df["patient_id"]))

train_df = train_val_df.iloc[train_idx].reset_index(drop=True)
val_df   = train_val_df.iloc[val_idx].reset_index(drop=True)

log(f"Patient-Grouped Split Sizes:")
log(f"  Train : {len(train_df):,} conditions ({100*len(train_df)/len(eligible):.1f}%) | R: {(train_df['dst_pheno_rifampicin']=='R').sum()}, S: {(train_df['dst_pheno_rifampicin']=='S').sum()}")
log(f"  Val   : {len(val_df):,} conditions ({100*len(val_df)/len(eligible):.1f}%)   | R: {(val_df['dst_pheno_rifampicin']=='R').sum()}, S: {(val_df['dst_pheno_rifampicin']=='S').sum()}")
log(f"  Test  : {len(test_df):,} conditions ({100*len(test_df)/len(eligible):.1f}%)  | R: {(test_df['dst_pheno_rifampicin']=='R').sum()}, S: {(test_df['dst_pheno_rifampicin']=='S').sum()}")

# Leakage check across splits
train_patients = set(train_df["patient_id"])
val_patients   = set(val_df["patient_id"])
test_patients  = set(test_df["patient_id"])

overlap_tv = train_patients & val_patients
overlap_tt = train_patients & test_patients
overlap_vt = val_patients & test_patients

log(f"Patient Overlap Check:")
log(f"  Train <-> Val overlap : {len(overlap_tv)} patients")
log(f"  Train <-> Test overlap: {len(overlap_tt)} patients")
log(f"  Val   <-> Test overlap: {len(overlap_vt)} patients")

assert len(overlap_tv) == 0 and len(overlap_tt) == 0 and len(overlap_vt) == 0, "ERROR: Patient leakage detected!"
log("SUCCESS: 0 patient overlap across splits. Split is 100% leakage-free.")

# Feature leakage classification
excluded_cols = [
    "dst_pheno_rifampicin", "genomic_drug_resistance_type", "type_of_resistance", "outcome"
] + [c for c in df.columns if c.startswith("dst_pheno_")]

log(f"Explicitly Excluded Columns for Target Leakage ({len(set(excluded_cols))} columns):")
for col in sorted(list(set(excluded_cols))):
    log(f"  - {col}")

log("Validation of Modeling Specification complete!")
