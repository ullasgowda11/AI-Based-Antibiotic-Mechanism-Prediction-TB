import os
import pandas as pd

processed_dir = os.path.join("datasets", "processed")

print("--- Inspecting master_cohort.csv ---")
mc_path = os.path.join(processed_dir, "master_cohort.csv")
if os.path.exists(mc_path):
    df_mc = pd.read_csv(mc_path, nrows=5)
    print("Columns:", df_mc.columns.tolist()[:25], "... total:", len(df_mc.columns))
    # Full count
    df_mc_full = pd.read_csv(mc_path, usecols=['condition_id', 'patient_id'] if 'condition_id' in pd.read_csv(mc_path, nrows=1).columns else None)
    print("Total rows:", len(df_mc_full))
    print("Unique condition_ids:", df_mc_full['condition_id'].nunique() if 'condition_id' in df_mc_full.columns else "N/A")
    print("Unique patient_ids:", df_mc_full['patient_id'].nunique() if 'patient_id' in df_mc_full.columns else "N/A")
else:
    print("Not found:", mc_path)

print("\n--- Inspecting cxr_manifest.csv ---")
cxr_m_path = os.path.join(processed_dir, "cxr_manifest.csv")
if os.path.exists(cxr_m_path):
    df_cxr = pd.read_csv(cxr_m_path)
    print("Columns:", df_cxr.columns.tolist())
    print("Total rows:", len(df_cxr))
    print("Sample:\n", df_cxr.head(3))
else:
    print("Not found:", cxr_m_path)

print("\n--- Inspecting genomic_features.csv ---")
gen_path = os.path.join(processed_dir, "genomic_features.csv")
if os.path.exists(gen_path):
    df_gen = pd.read_csv(gen_path)
    print("Columns:", df_gen.columns.tolist()[:15], "... total:", len(df_gen.columns))
    print("Total rows:", len(df_gen))
    print("Sample id columns:\n", df_gen[['condition_id', 'patient_id']].head(3) if 'condition_id' in df_gen.columns and 'patient_id' in df_gen.columns else "No id columns")
else:
    print("Not found:", gen_path)

print("\n--- Inspecting splits.csv ---")
splits_path = os.path.join(processed_dir, "splits.csv")
if os.path.exists(splits_path):
    df_splits = pd.read_csv(splits_path)
    print("Columns:", df_splits.columns.tolist())
    print("Total rows:", len(df_splits))
    print("Split counts:\n", df_splits['split'].value_counts() if 'split' in df_splits.columns else "No split col")
    print("Sample:\n", df_splits.head(3))
else:
    print("Not found:", splits_path)

print("\n--- Checking CXR images directory ---")
cxr_dir = os.path.join(processed_dir, "cxr")
if os.path.exists(cxr_dir):
    cxr_files = [f for f in os.listdir(cxr_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    print(f"Total image files in {cxr_dir}: {len(cxr_files)}")
    print("Sample image files:", cxr_files[:5])
else:
    print("Not found:", cxr_dir)
