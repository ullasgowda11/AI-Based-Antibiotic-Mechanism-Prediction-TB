#!/usr/bin/env python3
"""
create_master_cohort.py
=======================
TB Portals March 2025 -- Master Cohort Construction Script

PURPOSE
-------
Build a condition-level master index (master_cohort.csv) from three
TB Portals March 2025 datasets:
  1. Imaging metadata   (CTO_TBPORTALS_ImagingData)
  2. Genomics metadata  (CTO_TBPORTALS_GenomicData)
  3. Sequenced DST data

DESIGN PRINCIPLES
-----------------
* Raw source files are opened READ-ONLY. No file is modified.
* Duplicate condition_id rows are NEVER silently discarded.
  Every one-to-many relationship is explicitly represented as
  counts, aggregated IDs, or flags.
* The master cohort is a CONDITION-LEVEL INDEX (one row per condition_id).
* Fully reproducible: same source files always produce same output.
* No model training, no DICOM extraction, no synthetic data.

OUTPUTS
-------
  datasets/processed/master_cohort.csv
  datasets/processed/master_cohort_report.txt
"""

import os, sys, hashlib, datetime, textwrap
import pandas as pd
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

# ---------------------------------------------------------------------------
# 0. CONFIGURATION
# ---------------------------------------------------------------------------

_BASE = r"C:\Users\Ullas gowda\Downloads"

SOURCE_FILES = {
    "imaging": os.path.join(
        _BASE, "March2025",
        "TB_Portals_Published_CXR_Data_March_2025",
        "TB_Portals_Published_Imaging_Data_March_2025",
        "TB_Portals_CXRs_March_2025.csv",
    ),
    "genomics": os.path.join(
        _BASE, "TB_Portals_Published_Genomics_Data_March_2025",
        "TB_Portals_Published_Genomics_Data_March_2025",
        "TB_Portals_Genomics_March_2025.csv",
    ),
    "dst": os.path.join(
        _BASE, "TB_Portals_Published_Genomics_Data_March_2025",
        "TB_Portals_Published_Genomics_Data_March_2025",
        "TB_Portals_Sequenced_DST_March_2025.csv",
    ),
}

_SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT= os.path.dirname(_SCRIPT_DIR)
OUTPUT_DIR   = os.path.join(_PROJECT_ROOT, "datasets", "processed")
OUTPUT_COHORT= os.path.join(OUTPUT_DIR, "master_cohort.csv")
OUTPUT_REPORT= os.path.join(OUTPUT_DIR, "master_cohort_report.txt")

# ---------------------------------------------------------------------------
# 1. HELPERS
# ---------------------------------------------------------------------------

def log(msg):
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)

def file_md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def record_state(paths):
    state = {}
    for key, path in paths.items():
        stat = os.stat(path)
        state[key] = {
            "path": path,
            "size_bytes": stat.st_size,
            "mtime": stat.st_mtime,
            "md5": file_md5(path),
        }
    return state

def verify_state(before, paths):
    violations = []
    for key, path in paths.items():
        stat = os.stat(path)
        md5_now = file_md5(path)
        if stat.st_size  != before[key]["size_bytes"]:
            violations.append(f"{key}: SIZE changed")
        if stat.st_mtime != before[key]["mtime"]:
            violations.append(f"{key}: MTIME changed")
        if md5_now       != before[key]["md5"]:
            violations.append(f"{key}: MD5 changed")
    return violations

def mode_or_conflict(series):
    counts = series.dropna().value_counts()
    if counts.empty:
        return "Unknown"
    if len(counts) > 1 and counts.iloc[0] == counts.iloc[1]:
        return "Conflicting"
    return str(counts.index[0])

def most_severe_resistance(series):
    order = ["XDR-TB","Pre-XDR-TB","MDR-TB","Poly-resistant","Mono-resistant","Sensitive"]
    vals  = series.dropna().unique().tolist()
    for lvl in order:
        if lvl in vals:
            return lvl
    return "Unknown" if not vals else str(vals[0])

def most_severe_drug_call(series):
    vals = series.dropna().str.strip().unique().tolist()
    if "R" in vals: return "R"
    if "S" in vals: return "S"
    if "-" in vals: return "-"
    return "unknown"

# ---------------------------------------------------------------------------
# 2. LOAD (read-only, dtype=str to avoid silent type coercion)
# ---------------------------------------------------------------------------

def load_sources():
    log("Loading source files (read-only, dtype=str) ...")
    for key, path in SOURCE_FILES.items():
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Missing source file for '{key}': {path}")

    img_raw = pd.read_csv(SOURCE_FILES["imaging"],  low_memory=False, dtype=str)
    gen_raw = pd.read_csv(SOURCE_FILES["genomics"], low_memory=False, dtype=str)
    dst_raw = pd.read_csv(SOURCE_FILES["dst"],      low_memory=False, dtype=str)

    for name, df in [("Imaging", img_raw), ("Genomics", gen_raw), ("DST", dst_raw)]:
        log(f"  {name}: {len(df):,} rows x {len(df.columns)} cols")

    # Strip leading/trailing whitespace from all string columns
    for df in [img_raw, gen_raw, dst_raw]:
        for col in df.select_dtypes("object").columns:
            df[col] = df[col].str.strip()

    return img_raw, gen_raw, dst_raw

# ---------------------------------------------------------------------------
# 3. SCHEMA AUDIT
# ---------------------------------------------------------------------------

def audit(name, df):
    has_cid = "condition_id" in df.columns
    return {
        "name": name,
        "rows": len(df),
        "cols": len(df.columns),
        "has_condition_id": has_cid,
        "unique_condition_ids": df["condition_id"].nunique() if has_cid else 0,
        "missing_condition_ids": int(df["condition_id"].isna().sum()) if has_cid else 0,
        "duplicate_rows_by_condition_id": int(df.duplicated(subset=["condition_id"]).sum()) if has_cid else 0,
    }

# ---------------------------------------------------------------------------
# 4. AGGREGATE IMAGING -> condition level
# ---------------------------------------------------------------------------

def aggregate_imaging(img_raw):
    log("Aggregating imaging to condition level ...")

    stable = [
        "patient_id","age_of_onset","sex","education","employment",
        "number_of_children","number_of_daily_contacts",
        "case_definition","diagnosis_code","type_of_resistance",
        "comorbidity","country","bmi","outcome",
    ]

    # Stable columns: first occurrence per condition (identical across rows)
    base = img_raw.groupby("condition_id")[stable].first().reset_index()

    # Number of unique CXR studies per condition
    base = base.merge(
        img_raw.groupby("condition_id")["imagingstudy_id"].nunique()
               .rename("n_imaging_studies").reset_index(),
        on="condition_id", how="left"
    )

    # Total DICOM series rows per condition
    base = base.merge(
        img_raw.groupby("condition_id")["imagingstudy_id"].count()
               .rename("n_dicom_series").reset_index(),
        on="condition_id", how="left"
    )

    # Has at least one non-outlier CXR?
    img_raw["_normal"] = img_raw["cxr_outlier"].str.lower().eq("normal")
    base = base.merge(
        img_raw.groupby("condition_id")["_normal"].any()
               .rename("has_non_outlier_cxr").reset_index(),
        on="condition_id", how="left"
    )

    # Pipe-separated unique imagingstudy_ids
    base = base.merge(
        img_raw.groupby("condition_id")["imagingstudy_id"]
               .apply(lambda x: "|".join(x.dropna().unique()))
               .rename("imagingstudy_ids").reset_index(),
        on="condition_id", how="left"
    )

    # Earliest and latest imaging date (numeric offset)
    _dates = pd.to_numeric(img_raw["imaging_date"], errors="coerce")
    img_raw["_date_num"] = _dates
    base = base.merge(
        img_raw.groupby("condition_id")["_date_num"].min()
               .rename("imaging_date_earliest").reset_index(),
        on="condition_id", how="left"
    )
    base = base.merge(
        img_raw.groupby("condition_id")["_date_num"].max()
               .rename("imaging_date_latest").reset_index(),
        on="condition_id", how="left"
    )

    # Modalities present
    base = base.merge(
        img_raw.groupby("condition_id")["series_modality_cd"]
               .apply(lambda x: "|".join(sorted(x.dropna().unique())))
               .rename("imaging_modalities").reset_index(),
        on="condition_id", how="left"
    )

    assert base["condition_id"].nunique() == len(base), "BUG: imaging agg has duplicates"
    log(f"  Imaging: {len(img_raw):,} rows -> {len(base):,} unique conditions")
    return base

# ---------------------------------------------------------------------------
# 5. AGGREGATE GENOMICS -> condition level
# ---------------------------------------------------------------------------

def aggregate_genomics(gen_raw):
    log("Aggregating genomics to condition level ...")

    drug_cols = [
        "ethambutol","isoniazid","rifampicin","streptomycin","pyrazinamide",
        "amikacin","capreomycin","cycloserine","fluoroquinolones","kanamycin",
        "bedaquiline","clofazimine","delamanid","ethionamide","levofloxacin",
        "linezolid","moxifloxacin","ofloxacin","para_aminosalicylic_acid",
        "aminoglycosides",
    ]

    base = (
        gen_raw.groupby("condition_id")["specimen_id"].nunique()
               .rename("n_genomic_specimens").reset_index()
    )
    base = base.merge(
        gen_raw.groupby("condition_id")["sra_id"].count()
               .rename("n_sequencing_runs").reset_index(),
        on="condition_id", how="left"
    )
    base = base.merge(
        gen_raw.groupby("condition_id")["sra_id"]
               .apply(lambda x: "|".join(x.dropna().unique()))
               .rename("sra_ids").reset_index(),
        on="condition_id", how="left"
    )
    base = base.merge(
        gen_raw.groupby("condition_id")["main_lineage"].apply(mode_or_conflict)
               .rename("genomic_main_lineage").reset_index(),
        on="condition_id", how="left"
    )
    base = base.merge(
        gen_raw.groupby("condition_id")["sub_lineage"].apply(mode_or_conflict)
               .rename("genomic_sub_lineage").reset_index(),
        on="condition_id", how="left"
    )
    base = base.merge(
        gen_raw.groupby("condition_id")["drug_resistance_type"].apply(most_severe_resistance)
               .rename("genomic_drug_resistance_type").reset_index(),
        on="condition_id", how="left"
    )

    # Per-drug WGS resistance (most severe call across all specimens/runs)
    drug_agg = {}
    for drug in drug_cols:
        if drug in gen_raw.columns:
            drug_agg[f"wgs_{drug}"] = (
                gen_raw.groupby("condition_id")[drug].apply(most_severe_drug_call)
            )
    if drug_agg:
        drug_df = pd.DataFrame(drug_agg).reset_index()
        base = base.merge(drug_df, on="condition_id", how="left")

    assert base["condition_id"].nunique() == len(base), "BUG: genomics agg has duplicates"
    log(f"  Genomics: {len(gen_raw):,} rows -> {len(base):,} unique conditions")
    return base

# ---------------------------------------------------------------------------
# 6. AGGREGATE DST -> condition level
# ---------------------------------------------------------------------------

def aggregate_dst(dst_raw):
    log("Aggregating DST to condition level ...")

    test_methods = ["bactec","le","lpaother","hain","genexpert","truenat"]
    all_drugs_dst = [
        "isoniazid","rifampicin","streptomycin","ethambutol","ofloxacin",
        "capreomycin","amikacin","kanamycin","pyrazinamide","levofloxacin",
        "moxifloxacin","moxifloxacin_0_25","moxifloxacin_1_0",
        "p_aminosalicylic_acid","prothionamide","cycloserine",
        "amoxicillin_clavulanate","mycobutin","delamanid","bedaquiline",
        "imipenem_cilastatin","linezolid","clofazimine","clarithromycin",
        "fluoroquinolones","aminoglycosides_injectible_agents","ethionamide",
    ]

    base = (
        dst_raw.groupby("condition_id")["observation_id"].count()
               .rename("n_dst_observations").reset_index()
    )
    base = base.merge(
        dst_raw.groupby("condition_id")["specimen_id"].nunique()
               .rename("n_dst_specimens").reset_index(),
        on="condition_id", how="left"
    )

    # Which test methods were used per condition?
    def methods_used(grp):
        used = []
        for m in test_methods:
            res_col  = m + "results"
            drug_cols_m = [c for c in grp.columns if c.startswith(m + "_")]
            has_res  = (res_col in grp.columns and grp[res_col].notna().any())
            has_drug = any(grp[c].notna().any() for c in drug_cols_m)
            if has_res or has_drug:
                used.append(m)
        return "|".join(used) if used else "none"

    base = base.merge(
        dst_raw.groupby("condition_id").apply(methods_used)
               .rename("dst_methods_used").reset_index(),
        on="condition_id", how="left"
    )

    # Per-drug phenotypic resistance flag (R / S / I / not_tested)
    def drug_flag(grp, drug):
        cols = [c for c in grp.columns if c.endswith("_" + drug)]
        if not cols:
            return "not_tested"
        all_vals = []
        for c in cols:
            all_vals.extend(grp[c].dropna().str.strip().tolist())
        if not all_vals:
            return "not_tested"
        r = sum(1 for v in all_vals if v.upper() == "R")
        s = sum(1 for v in all_vals if v.upper() == "S")
        if r > 0: return "R"
        if s > 0: return "S"
        return "I"

    pheno = {f"dst_pheno_{d}": {} for d in all_drugs_dst}
    for cid, grp in dst_raw.groupby("condition_id"):
        for drug in all_drugs_dst:
            pheno[f"dst_pheno_{drug}"][cid] = drug_flag(grp, drug)

    pheno_df = pd.DataFrame(pheno).reset_index().rename(columns={"index":"condition_id"})
    base = base.merge(pheno_df, on="condition_id", how="left")

    assert base["condition_id"].nunique() == len(base), "BUG: DST agg has duplicates"
    log(f"  DST: {len(dst_raw):,} rows -> {len(base):,} unique conditions")
    return base

# ---------------------------------------------------------------------------
# 7. THREE-WAY OUTER JOIN
# ---------------------------------------------------------------------------

def build_master(img_agg, gen_agg, dst_agg):
    log("Building master cohort (three-way outer join) ...")

    img_agg = img_agg.copy(); img_agg["imaging_available"]  = True
    gen_agg = gen_agg.copy(); gen_agg["genomic_available"]  = True
    dst_agg = dst_agg.copy(); dst_agg["dst_available"]      = True

    master = (img_agg
              .merge(gen_agg, on="condition_id", how="outer")
              .merge(dst_agg, on="condition_id", how="outer"))

    master["imaging_available"]  = master["imaging_available"].fillna(False)
    master["genomic_available"]  = master["genomic_available"].fillna(False)
    master["dst_available"]      = master["dst_available"].fillna(False)

    assert master["condition_id"].nunique() == len(master), \
        f"BUG: master has {len(master) - master['condition_id'].nunique()} duplicate condition_ids!"

    log(f"  Master cohort: {len(master):,} unique condition_ids, {len(master.columns)} columns")
    return master

# ---------------------------------------------------------------------------
# 8. INTERSECTION STATS
# ---------------------------------------------------------------------------

def intersections(master):
    i = set(master.loc[master["imaging_available"],  "condition_id"])
    g = set(master.loc[master["genomic_available"],  "condition_id"])
    d = set(master.loc[master["dst_available"],      "condition_id"])
    return {
        "A_imaging_unique":             len(i),
        "B_genomic_unique":             len(g),
        "C_dst_unique":                 len(d),
        "D_imaging_genomics":           len(i & g),
        "E_imaging_dst":                len(i & d),
        "F_genomics_dst":               len(g & d),
        "G_all_three":                  len(i & g & d),
        "imaging_only":                 len(i - g - d),
        "genomics_only":                len(g - i - d),
        "dst_only":                     len(d - i - g),
        "imaging_and_genomics_only":    len((i & g) - d),
        "imaging_and_dst_only":         len((i & d) - g),
        "genomics_and_dst_only":        len((g & d) - i),
    }

# ---------------------------------------------------------------------------
# 9. VALIDATION
# ---------------------------------------------------------------------------

def validate(master, img_raw, gen_raw, dst_raw, ints):
    log("Running validation ...")
    errors = []

    # 1. condition_id unique
    if master["condition_id"].duplicated().any():
        errors.append("condition_id is NOT unique in master_cohort.csv")
    else:
        log("  [PASS] condition_id is unique.")

    # 2. Three-way IDs exist in all three sources
    img_ids = set(img_raw["condition_id"].dropna())
    gen_ids = set(gen_raw["condition_id"].dropna())
    dst_ids = set(dst_raw["condition_id"].dropna())
    three = set(master.loc[
        master["imaging_available"] & master["genomic_available"] & master["dst_available"],
        "condition_id"])
    miss_i = three - img_ids
    miss_g = three - gen_ids
    miss_d = three - dst_ids
    if miss_i or miss_g or miss_d:
        errors.append(f"Three-way IDs missing: img={len(miss_i)} gen={len(miss_g)} dst={len(miss_d)}")
    else:
        log(f"  [PASS] All {ints['G_all_three']:,} three-way condition_ids verified in all sources.")

    # 3. Master row count = union
    union_n = len(img_ids | gen_ids | dst_ids)
    if len(master) != union_n:
        errors.append(f"Master rows ({len(master)}) != union ({union_n})")
    else:
        log(f"  [PASS] Master row count ({len(master):,}) == union of sources ({union_n:,}).")

    # 4. Venn partition consistency
    expected = sum([
        ints["G_all_three"], ints["imaging_and_genomics_only"],
        ints["imaging_and_dst_only"], ints["genomics_and_dst_only"],
        ints["imaging_only"], ints["genomics_only"], ints["dst_only"],
    ])
    if expected != len(master):
        errors.append(f"Venn partition sum ({expected}) != master rows ({len(master)})")
    else:
        log("  [PASS] Venn partition is internally consistent.")

    # 5. Sample three-way IDs
    log("  Sample three-way condition_ids:")
    sample = master[master["imaging_available"] & master["genomic_available"] & master["dst_available"]].head(5)
    for _, row in sample.iterrows():
        log(f"    {row['condition_id']}  img={row['imaging_available']}  "
            f"gen={row['genomic_available']}  dst={row['dst_available']}  "
            f"n_studies={row.get('n_imaging_studies','?')}  "
            f"n_gen_spec={row.get('n_genomic_specimens','?')}  "
            f"n_dst_obs={row.get('n_dst_observations','?')}")

    if errors:
        for e in errors: log(f"  [ERROR] {e}")
        raise RuntimeError(f"Validation failed: {len(errors)} error(s)")
    log("  [PASS] All validation checks passed.")

# ---------------------------------------------------------------------------
# 10. REPORT
# ---------------------------------------------------------------------------

def write_report(master, img_a, gen_a, dst_a, ints, pre_state, violations, ts):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    lines = [
        "=" * 72,
        "TB PORTALS MARCH 2025 -- MASTER COHORT DATA QUALITY REPORT",
        f"Generated : {ts}",
        f"Script    : {os.path.abspath(__file__)}",
        "=" * 72, "",
        "-- SOURCE FILES -------------------------------------------------------",
    ]
    for key, s in pre_state.items():
        lines += [
            f"  [{key}]",
            f"    Path : {s['path']}",
            f"    Size : {s['size_bytes']:,} bytes",
            f"    MD5  : {s['md5']}",
        ]

    lines += [
        "", "-- RAW DATASET STATISTICS --------------------------------------------", "",
        f"  IMAGING  ({img_a['name']})",
        f"    Total rows                  : {img_a['rows']:,}",
        f"    Unique condition_ids        : {img_a['unique_condition_ids']:,}",
        f"    Missing condition_ids       : {img_a['missing_condition_ids']}",
        f"    Duplicate rows (cond_id)    : {img_a['duplicate_rows_by_condition_id']:,}",
        f"    Reason: Multiple CXR studies/series per condition (expected TB Portals design)",
        "",
        f"  GENOMICS ({gen_a['name']})",
        f"    Total rows                  : {gen_a['rows']:,}",
        f"    Unique condition_ids        : {gen_a['unique_condition_ids']:,}",
        f"    Missing condition_ids       : {gen_a['missing_condition_ids']}",
        f"    Duplicate rows (cond_id)    : {gen_a['duplicate_rows_by_condition_id']:,}",
        f"    Reason: Multiple specimens + multiple SRA runs per condition",
        "",
        f"  SEQUENCED DST ({dst_a['name']})",
        f"    Total rows                  : {dst_a['rows']:,}",
        f"    Unique condition_ids        : {dst_a['unique_condition_ids']:,}",
        f"    Missing condition_ids       : {dst_a['missing_condition_ids']}",
        f"    Duplicate rows (cond_id)    : {dst_a['duplicate_rows_by_condition_id']:,}",
        f"    Reason: Multiple specimens x test methods x observations per condition",
        "",
        "-- INTERSECTION ANALYSIS ---------------------------------------------", "",
        f"  A. Unique Imaging     condition_ids : {ints['A_imaging_unique']:>6,}",
        f"  B. Unique Genomics    condition_ids : {ints['B_genomic_unique']:>6,}",
        f"  C. Unique DST         condition_ids : {ints['C_dst_unique']:>6,}",
        "",
        f"  D. Imaging ^ Genomics              : {ints['D_imaging_genomics']:>6,}",
        f"  E. Imaging ^ DST                   : {ints['E_imaging_dst']:>6,}",
        f"  F. Genomics ^ DST                  : {ints['F_genomics_dst']:>6,}",
        f"  G. Imaging ^ Genomics ^ DST (ALL3) : {ints['G_all_three']:>6,}",
        "",
        "-- VENN PARTITION -----------------------------------------------------", "",
        f"  Imaging only                       : {ints['imaging_only']:>6,}",
        f"  Genomics only                      : {ints['genomics_only']:>6,}",
        f"  DST only                           : {ints['dst_only']:>6,}",
        f"  Imaging + Genomics (no DST)        : {ints['imaging_and_genomics_only']:>6,}",
        f"  Imaging + DST (no Genomics)        : {ints['imaging_and_dst_only']:>6,}",
        f"  Genomics + DST (no Imaging)        : {ints['genomics_and_dst_only']:>6,}",
        f"  ALL THREE (CXR + Genomics + DST)   : {ints['G_all_three']:>6,}",
        "",
        f"  Total unique conditions (union)    : {len(master):>6,}",
        "",
        "-- MASTER COHORT SUMMARY ---------------------------------------------", "",
        f"  master_cohort.csv rows             : {len(master):,}",
        f"  master_cohort.csv columns          : {len(master.columns)}",
        f"  Output                             : {OUTPUT_COHORT}",
        "",
        f"  Cases with CXR + Genomics + DST    : {ints['G_all_three']:,}",
        f"  Cases with CXR + Genomics (no DST) : {ints['imaging_and_genomics_only']:,}",
        f"  Cases with CXR only                : {ints['imaging_only']:,}",
        "",
        "-- DUPLICATE HANDLING STRATEGY ---------------------------------------", "",
        textwrap.fill(
            "Imaging: Each condition can have multiple CXR studies (serial imaging) and"
            " multiple DICOM series per study. Preserved as: n_imaging_studies (unique"
            " imagingstudy_id count), n_dicom_series (total rows), has_non_outlier_cxr,"
            " imagingstudy_ids (pipe-joined), imaging_date_earliest/latest, imaging_modalities.",
            width=70, initial_indent="  ", subsequent_indent="  "),
        "",
        textwrap.fill(
            "Genomics: Each condition can have multiple sequenced specimens (different"
            " time points) each with potentially multiple SRA runs. Preserved as:"
            " n_genomic_specimens, n_sequencing_runs, sra_ids (pipe-joined),"
            " genomic_main_lineage (mode or 'Conflicting'), genomic_sub_lineage (mode or"
            " 'Conflicting'), genomic_drug_resistance_type (most severe across specimens),"
            " and per-drug WGS call (most severe: R > S > -).",
            width=70, initial_indent="  ", subsequent_indent="  "),
        "",
        textwrap.fill(
            "DST: Each condition can have many observations across multiple specimens and"
            " test methods (BACTEC, culture, HAIN, GeneXpert, LPA, Truenat). Preserved"
            " as: n_dst_observations, n_dst_specimens, dst_methods_used (pipe-joined),"
            " and per-drug phenotypic resistance flags (R/S/I/not_tested) across all"
            " methods and observations (most severe: R > S > I > not_tested).",
            width=70, initial_indent="  ", subsequent_indent="  "),
        "",
        "-- DATA QUALITY NOTES ------------------------------------------------", "",
        "  1. imaging_date is an integer offset (native TB Portals encoding).",
        "     Reference epoch requires the TB Portals data dictionary.",
        "  2. Some genomic specimens have conflicting lineage calls across SRA",
        "     runs -> flagged as 'Conflicting' in genomic_main/sub_lineage.",
        "  3. DST data is extremely wide (~200 drug x method columns). Only",
        "     per-drug phenotypic flags are extracted here.",
        "  4. CXR DICOM zip archives NOT extracted at this stage.",
        "  5. Incomplete download at Downloads\\TB_Portals_CXRs_March_2025\\",
        "     (files 07-18 are .partial) was IGNORED entirely.",
        "",
        "-- FILES USED --------------------------------------------------------", "",
        f"  USED:",
        f"    {SOURCE_FILES['imaging']}",
        f"    {SOURCE_FILES['genomics']}",
        f"    {SOURCE_FILES['dst']}",
        "",
        "  NOT USED (reason):",
        "    TB_Portals_CXR_Manual_Annotations_March_2025.csv - reserved for modeling stage",
        "    TB_Portals_CXR_Qure_Annotations_March_2025.csv  - reserved for modeling stage",
        "    TB_Portals_CXR_Sift_Annotations_March_2025.csv  - reserved for modeling stage",
        "    TB_Portals_CXRs_March_2025_manifest.csv         - zip-file map, not needed for cohort index",
        "    DICOM zip archives (01-18)                       - not extracted at this stage",
        "    Downloads\\TB_Portals_CXRs_March_2025\\ (top)     - incomplete download, ignored",
        "",
        "-- RAW FILE INTEGRITY ------------------------------------------------", "",
    ]

    if violations:
        lines.append("  [FAIL] Source files were MODIFIED during processing:")
        for v in violations:
            lines.append(f"    {v}")
    else:
        lines.append("  [PASS] All source files verified UNCHANGED after processing.")
        lines.append("         (MD5, size, and mtime match pre-processing snapshot)")

    lines += ["", "=" * 72, "END OF REPORT", "=" * 72]
    with open(OUTPUT_REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    log(f"  Report written: {OUTPUT_REPORT}")

# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():
    ts = datetime.datetime.now().isoformat(timespec="seconds")
    log("=" * 60)
    log("TB Portals Master Cohort Construction -- Starting")
    log(f"Timestamp: {ts}")
    log("=" * 60)

    log("Recording source file integrity (MD5) ...")
    pre_state = record_state(SOURCE_FILES)
    for key, s in pre_state.items():
        log(f"  {key}: {s['md5']} ({s['size_bytes']:,} bytes)")

    img_raw, gen_raw, dst_raw = load_sources()

    img_a = audit("TB_Portals_CXRs_March_2025.csv",         img_raw)
    gen_a = audit("TB_Portals_Genomics_March_2025.csv",      gen_raw)
    dst_a = audit("TB_Portals_Sequenced_DST_March_2025.csv", dst_raw)

    img_agg = aggregate_imaging(img_raw)
    gen_agg = aggregate_genomics(gen_raw)
    dst_agg = aggregate_dst(dst_raw)

    master  = build_master(img_agg, gen_agg, dst_agg)
    ints    = intersections(master)

    log("\nIntersection counts:")
    for k, v in ints.items():
        log(f"  {k}: {v:,}")

    log("\nWriting master_cohort.csv ...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    master.to_csv(OUTPUT_COHORT, index=False, encoding="utf-8")
    log(f"  Written: {OUTPUT_COHORT} ({os.path.getsize(OUTPUT_COHORT):,} bytes)")

    validate(master, img_raw, gen_raw, dst_raw, ints)

    log("\nVerifying source file integrity (post-processing) ...")
    violations = verify_state(pre_state, SOURCE_FILES)
    if violations:
        for v in violations: log(f"  [WARNING] {v}")
    else:
        log("  [PASS] All source files unchanged.")

    write_report(master, img_a, gen_a, dst_a, ints, pre_state, violations, ts)

    log("\n" + "=" * 60)
    log("MASTER COHORT CONSTRUCTION COMPLETE")
    log("=" * 60)
    log(f"  master_cohort.csv : {OUTPUT_COHORT}")
    log(f"  Columns           : {len(master.columns)}")
    log(f"  Total conditions  : {len(master):,}")
    log(f"  CXR+Genomics+DST  : {ints['G_all_three']:,}")
    log(f"  CXR+Genomics only : {ints['imaging_and_genomics_only']:,}")
    log(f"  CXR only          : {ints['imaging_only']:,}")
    log(f"  Report            : {OUTPUT_REPORT}")

if __name__ == "__main__":
    main()
