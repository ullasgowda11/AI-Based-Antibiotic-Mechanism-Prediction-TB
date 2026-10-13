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
SPLITS_PATH  = os.path.join(OUTPUT_DIR, "splits.csv")

def log(msg):
    print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {msg}")

log("Loading master cohort and imaging metadata...")
df      = pd.read_csv(MASTER_CSV, low_memory=False)
img_raw = pd.read_csv(IMG_SRC, low_memory=False, dtype=str)
for c in img_raw.columns:
    img_raw[c] = img_raw[c].str.strip()

# Filter linked cohort
linked = df[
    df["imaging_available"].astype(bool) &
    df["genomic_available"].astype(bool) &
    df["dst_available"].astype(bool)
].copy().reset_index(drop=True)

# Select normal CXR conditions
normal_img = img_raw[
    (img_raw["cxr_outlier"].str.lower() == "normal") &
    (img_raw["series_modality_cd"].isin(["XC", "CR", "DX", "XA", "RG"]))
].copy()

mod_prio = {"XC": 1, "CR": 2, "DX": 3, "XA": 4, "RG": 5}
normal_img["mod_prio"] = normal_img["series_modality_cd"].map(lambda x: mod_prio.get(x, 99))

normal_img.sort_values(
    by=["condition_id", "mod_prio", "imaging_date", "imagingstudy_id"],
    ascending=[True, True, True, True],
    inplace=True
)

selected_img = normal_img.groupby("condition_id").first().reset_index()
usable_cxr_conds = set(selected_img["condition_id"])
linked["has_normal_cxr"] = linked["condition_id"].isin(usable_cxr_conds)

# Filter valid Rifampicin DST (R or S)
eligible = linked[
    linked["has_normal_cxr"] &
    linked["dst_pheno_rifampicin"].isin(["R", "S"])
].copy().reset_index(drop=True)

log(f"Eligible Multimodal Cohort: {len(eligible):,} conditions across {eligible['patient_id'].nunique():,} unique patients.")

# Patient-grouped 70/10/20 train/val/test split
gss_outer = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
train_val_idx, test_idx = next(gss_outer.split(eligible, eligible["dst_pheno_rifampicin"], groups=eligible["patient_id"]))

train_val_df = eligible.iloc[train_val_idx].reset_index(drop=True)
test_df      = eligible.iloc[test_idx].reset_index(drop=True)

# 10% of total is 12.5% of 80% train_val
gss_inner = GroupShuffleSplit(n_splits=1, test_size=0.125, random_state=42)
train_idx, val_idx = next(gss_inner.split(train_val_df, train_val_df["dst_pheno_rifampicin"], groups=train_val_df["patient_id"]))

train_df = train_val_df.iloc[train_idx].reset_index(drop=True)
val_df   = train_val_df.iloc[val_idx].reset_index(drop=True)

train_df["split"] = "train"
val_df["split"]   = "validation"
test_df["split"]  = "test"

splits_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
splits_output = splits_df[["condition_id", "patient_id", "split", "dst_pheno_rifampicin"]].copy()

# Zero patient overlap check
p_train = set(train_df["patient_id"])
p_val   = set(val_df["patient_id"])
p_test  = set(test_df["patient_id"])

assert len(p_train & p_val) == 0, "Patient leakage between Train and Val!"
assert len(p_train & p_test) == 0, "Patient leakage between Train and Test!"
assert len(p_val & p_test) == 0, "Patient leakage between Val and Test!"

os.makedirs(OUTPUT_DIR, exist_ok=True)
splits_output.to_csv(SPLITS_PATH, index=False, encoding="utf-8")
log(f"Saved {SPLITS_PATH}: {len(splits_output):,} rows")
log(f"  Train : {len(train_df):,} conditions ({len(p_train):,} patients) | R: {(train_df['dst_pheno_rifampicin']=='R').sum()}, S: {(train_df['dst_pheno_rifampicin']=='S').sum()}")
log(f"  Val   : {len(val_df):,} conditions ({len(p_val):,} patients)   | R: {(val_df['dst_pheno_rifampicin']=='R').sum()}, S: {(val_df['dst_pheno_rifampicin']=='S').sum()}")
log(f"  Test  : {len(test_df):,} conditions ({len(p_test):,} patients)  | R: {(test_df['dst_pheno_rifampicin']=='R').sum()}, S: {(test_df['dst_pheno_rifampicin']=='S').sum()}")
log("Patient-level split created with ZERO overlap successfully!")
