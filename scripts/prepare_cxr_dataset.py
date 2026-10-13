import os
import sys
import glob
import zipfile
import datetime
import io
import pandas as pd
import numpy as np
from PIL import Image
import pydicom

PROJECT_ROOT = r"C:\Users\Ullas gowda\OneDrive\Desktop\Major Project"
BASE_DL      = r"C:\Users\Ullas gowda\Downloads"
MASTER_CSV   = os.path.join(PROJECT_ROOT, "datasets", "processed", "master_cohort.csv")
SPLITS_CSV   = os.path.join(PROJECT_ROOT, "datasets", "processed", "splits.csv")
IMG_SRC      = os.path.join(BASE_DL, "March2025", "TB_Portals_Published_CXR_Data_March_2025",
                            "TB_Portals_Published_Imaging_Data_March_2025",
                            "TB_Portals_CXRs_March_2025.csv")
ZIP_DIR      = os.path.join(BASE_DL, "March2025", "TB_Portals_CXRs_March_2025")

OUTPUT_DIR   = os.path.join(PROJECT_ROOT, "datasets", "processed")
CXR_OUT_DIR  = os.path.join(OUTPUT_DIR, "cxr")
MANIFEST_CSV = os.path.join(OUTPUT_DIR, "cxr_manifest.csv")

def log(msg):
    print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

log("Starting CXR Dataset Extraction & Validation...")
os.makedirs(CXR_OUT_DIR, exist_ok=True)

splits = pd.read_csv(SPLITS_CSV, low_memory=False)
img_raw = pd.read_csv(IMG_SRC, low_memory=False, dtype=str)
for c in img_raw.columns:
    img_raw[c] = img_raw[c].str.strip()

eligible_ids = set(splits["condition_id"])
img_eligible = img_raw[img_raw["condition_id"].isin(eligible_ids)].copy()

normal_img = img_eligible[
    (img_eligible["cxr_outlier"].str.lower() == "normal") &
    (img_eligible["series_modality_cd"].isin(["XC", "CR", "DX", "XA", "RG"]))
].copy()

mod_prio = {"XC": 1, "CR": 2, "DX": 3, "XA": 4, "RG": 5}
normal_img["mod_prio"] = normal_img["series_modality_cd"].map(lambda x: mod_prio.get(x, 99))

normal_img.sort_values(
    by=["condition_id", "mod_prio", "imaging_date", "imagingstudy_id"],
    ascending=[True, True, True, True],
    inplace=True
)

selected_img = normal_img.groupby("condition_id").first().reset_index()

merged = splits.merge(
    selected_img,
    on="condition_id",
    how="inner",
    suffixes=("", "_img")
)

log(f"Selected 1 CXR image reference for each of {len(merged):,} eligible conditions.")

# Clean relative paths
merged["clean_url"] = merged["series_instance_content_url"].str.replace("\\", "/").str.strip()

# Build Zip index
zips = sorted(glob.glob(os.path.join(ZIP_DIR, "*.zip")))
log(f"Indexing {len(zips)} DICOM zip archives...")

req_paths = set(merged["clean_url"])
path_to_zip = {}

for z_path in zips:
    with zipfile.ZipFile(z_path, "r") as z:
        for name in z.namelist():
            norm_name = name.replace("\\", "/").strip()
            if norm_name in req_paths:
                path_to_zip[norm_name] = (z_path, name)
            else:
                for r in req_paths:
                    if norm_name.endswith(r):
                        path_to_zip[r] = (z_path, name)
                        break

log(f"Indexed {len(path_to_zip):,} / {len(req_paths):,} required DICOM paths in zip archives.")

# Group required files by zip file to minimize zip reopening
zip_to_items = {}
for idx, row in merged.iterrows():
    rel_path = row["clean_url"]
    if rel_path in path_to_zip:
        z_file, z_name = path_to_zip[rel_path]
        if z_file not in zip_to_items:
            zip_to_items[z_file] = []
        zip_to_items[z_file].append((row, z_name))
    else:
        log(f"WARNING: DICOM path not found in any zip: {rel_path} (condition {row['condition_id']})")

manifest_rows = []
n_success = 0
n_failed = 0

log("Extracting, validating, and preprocessing CXR DICOMs to 224x224 RGB PNGs...")

for z_file, items in zip_to_items.items():
    with zipfile.ZipFile(z_file, "r") as z:
        for row, z_name in items:
            cid = row["condition_id"]
            pid = row["patient_id"]
            dst = row["dst_pheno_rifampicin"]
            mod = row["series_modality_cd"]
            outlier_val = row["cxr_outlier"]
            img_date = row["imaging_date"]
            out_png_name = f"{cid}.png"
            out_png_path = os.path.join(CXR_OUT_DIR, out_png_name)
            rel_png_path  = os.path.join("datasets", "processed", "cxr", out_png_name)

            if os.path.exists(out_png_path) and os.path.getsize(out_png_path) > 0:
                manifest_rows.append({
                    "condition_id": cid,
                    "patient_id": pid,
                    "study_instance_uid": str(row.get("imagingstudy_id", "")),
                    "series_instance_uid": "",
                    "sop_instance_uid": "",
                    "original_relative_path": z_name,
                    "extracted_image_path": rel_png_path,
                    "study_date": img_date,
                    "modality": mod,
                    "cxr_outlier": outlier_val,
                    "target_rifampicin": dst,
                    "rows": 224,
                    "columns": 224,
                    "photometric_interpretation": "RGB",
                    "validation_status": "SUCCESS"
                })
                n_success += 1
                continue

            try:
                data = z.read(z_name)
                ds = pydicom.dcmread(io.BytesIO(data))
                
                rows_val = int(ds.get("Rows", 0))
                cols_val = int(ds.get("Columns", 0))
                photo_interp = str(ds.get("PhotometricInterpretation", "UNKNOWN"))
                sop_uid = str(ds.get("SOPInstanceUID", ""))
                study_uid = str(ds.get("StudyInstanceUID", row.get("imagingstudy_id", "")))
                series_uid = str(ds.get("SeriesInstanceUID", ""))

                # Extract pixel array
                arr = ds.pixel_array.astype(float)
                
                # Invert MONOCHROME1 if applicable
                if "MONOCHROME1" in photo_interp.upper():
                    arr = arr.max() - arr

                # Rescale slope / intercept
                slope = ds.get("RescaleSlope", 1.0)
                if slope is None: slope = 1.0
                else: slope = float(slope)
                
                intercept = ds.get("RescaleIntercept", 0.0)
                if intercept is None: intercept = 0.0
                else: intercept = float(intercept)
                
                arr = arr * slope + intercept

                # Min-Max Normalization to [0, 255]
                min_v, max_v = arr.min(), arr.max()
                if max_v > min_v:
                    arr_norm = ((arr - min_v) / (max_v - min_v) * 255.0).astype(np.uint8)
                else:
                    arr_norm = np.zeros_like(arr, dtype=np.uint8)

                # Convert to 3-channel RGB PIL Image
                img_pil = Image.fromarray(arr_norm).convert("RGB")
                img_resized = img_pil.resize((224, 224), Image.Resampling.BILINEAR)
                img_resized.save(out_png_path, "PNG")

                manifest_rows.append({
                    "condition_id": cid,
                    "patient_id": pid,
                    "study_instance_uid": study_uid,
                    "series_instance_uid": series_uid,
                    "sop_instance_uid": sop_uid,
                    "original_relative_path": z_name,
                    "extracted_image_path": rel_png_path,
                    "study_date": img_date,
                    "modality": mod,
                    "cxr_outlier": outlier_val,
                    "target_rifampicin": dst,
                    "rows": rows_val,
                    "columns": cols_val,
                    "photometric_interpretation": photo_interp,
                    "validation_status": "SUCCESS"
                })
                n_success += 1

            except Exception as e:
                manifest_rows.append({
                    "condition_id": cid,
                    "patient_id": pid,
                    "study_instance_uid": "",
                    "series_instance_uid": "",
                    "sop_instance_uid": "",
                    "original_relative_path": z_name,
                    "extracted_image_path": "",
                    "study_date": img_date,
                    "modality": mod,
                    "cxr_outlier": outlier_val,
                    "target_rifampicin": dst,
                    "rows": 0,
                    "columns": 0,
                    "photometric_interpretation": "",
                    "validation_status": f"FAILED: {str(e)}"
                })
                n_failed += 1

manifest_df = pd.DataFrame(manifest_rows)
manifest_df.to_csv(MANIFEST_CSV, index=False, encoding="utf-8")

log(f"CXR Preparation Complete:")
log(f"  Successfully extracted & preprocessed: {n_success:,} PNGs")
log(f"  Failed / Unreadable: {n_failed:,}")
log(f"  Manifest written to: {MANIFEST_CSV}")
