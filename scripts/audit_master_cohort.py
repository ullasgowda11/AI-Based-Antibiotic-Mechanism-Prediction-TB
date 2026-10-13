import os, sys, datetime, textwrap, warnings
import pandas as pd
import numpy as np
warnings.filterwarnings("ignore")

PROJECT_ROOT = r"C:\Users\Ullas gowda\OneDrive\Desktop\Major Project"
BASE_DL      = r"C:\Users\Ullas gowda\Downloads"

MASTER_CSV   = os.path.join(PROJECT_ROOT, "datasets", "processed", "master_cohort.csv")
IMG_SRC      = os.path.join(BASE_DL, "March2025", "TB_Portals_Published_CXR_Data_March_2025",
                            "TB_Portals_Published_Imaging_Data_March_2025",
                            "TB_Portals_CXRs_March_2025.csv")
GEN_SRC      = os.path.join(BASE_DL, "TB_Portals_Published_Genomics_Data_March_2025",
                            "TB_Portals_Published_Genomics_Data_March_2025",
                            "TB_Portals_Genomics_March_2025.csv")
DST_SRC      = os.path.join(BASE_DL, "TB_Portals_Published_Genomics_Data_March_2025",
                            "TB_Portals_Published_Genomics_Data_March_2025",
                            "TB_Portals_Sequenced_DST_March_2025.csv")
OUTPUT_DIR   = os.path.join(PROJECT_ROOT, "datasets", "processed")
REPORT_PATH  = os.path.join(OUTPUT_DIR, "cohort_audit_report.txt")
SUMMARY_PATH = os.path.join(OUTPUT_DIR, "cohort_audit_summary.csv")

LOG_FILE     = os.path.join(OUTPUT_DIR, "cohort_audit_run.log")
_lf = open(LOG_FILE, "w", encoding="utf-8")

def log(m):
    line = f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {m}"
    print(line, flush=True)
    _lf.write(line + "\n")
    _lf.flush()

def pct(n, d):
    return f"{100*n/d:.1f}%" if d > 0 else "N/A"

def W70(text, indent="  "):
    return textwrap.fill(text, width=70, initial_indent=indent, subsequent_indent=indent)

def hdr(title="", w=70):
    if title:
        return "\n" + "== " + title + " " + "="*max(0, w-len(title)-4)
    return "="*w

def sub_hdr(title="", w=70):
    return "\n-- " + title + " " + "-"*max(0, w-len(title)-4)

# LOAD
log("Loading master_cohort.csv ...")
master = pd.read_csv(MASTER_CSV, low_memory=False)
log(f"  {len(master):,} rows x {len(master.columns)} columns")

linked = master[
    master["imaging_available"].astype(bool) &
    master["genomic_available"].astype(bool) &
    master["dst_available"].astype(bool)
].copy().reset_index(drop=True)
log(f"  Three-way linked: {len(linked):,}")

log("Loading source files ...")
img_raw = pd.read_csv(IMG_SRC, low_memory=False, dtype=str)
gen_raw = pd.read_csv(GEN_SRC, low_memory=False, dtype=str)
dst_raw = pd.read_csv(DST_SRC, low_memory=False, dtype=str)
for df in [img_raw, gen_raw, dst_raw]:
    for col in df.select_dtypes("object").columns:
        df[col] = df[col].str.strip()

linked_ids = set(linked["condition_id"])
img_linked = img_raw[img_raw["condition_id"].isin(linked_ids)].copy()
gen_linked = gen_raw[gen_raw["condition_id"].isin(linked_ids)].copy()
dst_linked = dst_raw[dst_raw["condition_id"].isin(linked_ids)].copy()
log(f"  img={len(img_linked):,}  gen={len(gen_linked):,}  dst={len(dst_linked):,}")

# S1: IMAGING
log("Section 1: Imaging ...")
img_per_cond = img_linked.groupby("condition_id").agg(
    n_series   = ("imagingstudy_id","count"),
    n_studies  = ("imagingstudy_id","nunique"),
    has_normal = ("cxr_outlier", lambda x:(x.str.lower()=="normal").any()),
    modalities = ("series_modality_cd", lambda x:"|".join(sorted(x.dropna().unique()))),
).reset_index()
img_per_cond["has_normal"] = img_per_cond["has_normal"].astype(bool)
usable_cxr_ids = set(img_per_cond.loc[img_per_cond["has_normal"],"condition_id"])

all_mods = []
for m in img_linked["series_modality_cd"].dropna():
    all_mods.extend(str(m).split("|"))
mod_counts = pd.Series(all_mods).value_counts()

torc = img_linked.groupby("condition_id")["type_of_resistance"].first().value_counts(dropna=False)
outc = img_linked.groupby("condition_id")["outcome"].first().value_counts(dropna=False)
cxr_outlier_dist = img_linked["cxr_outlier"].value_counts(dropna=False)
img_missing = img_linked.isna().sum(); img_missing = img_missing[img_missing>0].sort_values(ascending=False)

# S2: GENOMICS
log("Section 2: Genomics ...")
wgs_cols = [c for c in linked.columns if c.startswith("wgs_")]
lineage_vals = linked["genomic_main_lineage"].value_counts(dropna=False)
gdr_vals     = linked["genomic_drug_resistance_type"].value_counts(dropna=False)
conflict_lin = (linked["genomic_main_lineage"]=="Conflicting").sum()
unknown_lin  = (linked["genomic_main_lineage"]=="Unknown").sum()
has_sra      = linked["sra_ids"].notna().sum()
has_snp      = gen_linked["gene_snp_mutations"].notna().sum()
spec_stats   = linked["n_genomic_specimens"].describe()
gen_usable_mask = linked["sra_ids"].notna() & ~linked["genomic_main_lineage"].isin(["Unknown","Conflicting"])
gen_usable_ids  = set(linked.loc[gen_usable_mask,"condition_id"])

wgs_summary = {}
for col in wgs_cols:
    drug = col.replace("wgs_","")
    vc   = linked[col].value_counts(dropna=False)
    wgs_summary[drug] = {
        "R":int(vc.get("R",0)),"S":int(vc.get("S",0)),
        "dash":int(vc.get("-",0)),"unknown":int(vc.get("unknown",0)),
        "NaN":int(linked[col].isna().sum()),
        "total_RS":int(vc.get("R",0))+int(vc.get("S",0)),
    }

# S3: DST
log("Section 3: DST ...")
dst_pheno_cols = [c for c in linked.columns if c.startswith("dst_pheno_")]
dst_drugs      = [c.replace("dst_pheno_","") for c in dst_pheno_cols]
obs_stats      = linked["n_dst_observations"].describe()
methods_dist   = linked["dst_methods_used"].value_counts(dropna=False).head(15)
result_method_cols = {"culture":"cultureresults","bactec":"bactecresults","le":"leresults",
                      "lpaother":"lpaotherresults","hain":"hainresults","genexpert":"genexpertresults"}
method_row_counts  = {m:int(dst_linked[col].notna().sum()) for m,col in result_method_cols.items() if col in dst_linked.columns}

any_rs_mask    = linked[dst_pheno_cols].isin(["R","S"]).any(axis=1)
dst_usable_ids = set(linked.loc[any_rs_mask,"condition_id"])

dst_drug_stats = {}
for col in dst_pheno_cols:
    drug = col.replace("dst_pheno_","")
    vc   = linked[col].value_counts(dropna=False)
    r_n=int(vc.get("R",0)); s_n=int(vc.get("S",0)); i_n=int(vc.get("I",0))
    nt=int(vc.get("not_tested",0)); na=int(linked[col].isna().sum())
    usable=r_n+s_n
    dst_drug_stats[drug] = {
        "R":r_n,"S":s_n,"I":i_n,"not_tested":nt,"NaN":na,"usable_RS":usable,
        "pct_R":round(100*r_n/usable,1) if usable>0 else 0.0,
        "pct_S":round(100*s_n/usable,1) if usable>0 else 0.0,
        "min_class":min(r_n,s_n) if usable>0 else 0,
    }

dst_df_summary = pd.DataFrame(dst_drug_stats).T; dst_df_summary.index.name="drug"
viable  = dst_df_summary[(dst_df_summary["min_class"]>=50)&(dst_df_summary["usable_RS"]>=100)]
viable["imbalance_ok"] = viable.apply(lambda rw: min(rw["pct_R"],rw["pct_S"])>=10, axis=1)
strong_drugs = viable[viable["imbalance_ok"]].sort_values("min_class",ascending=False)
partial_drugs = dst_df_summary[(dst_df_summary["min_class"]>=10)&(dst_df_summary["min_class"]<50)].sort_values("min_class",ascending=False)
insuff_drugs  = dst_df_summary[dst_df_summary["min_class"]<10].sort_values("min_class",ascending=False)

# S4: PATIENT STRUCTURE
log("Section 4: Patient structure ...")
has_pid        = int(linked["patient_id"].notna().sum())
unique_patients= int(linked["patient_id"].nunique())
cond_per_pt    = linked.groupby("patient_id")["condition_id"].nunique()
multi_cond     = int((cond_per_pt>1).sum())
max_cond       = int(cond_per_pt.max())
cond_dist      = cond_per_pt.value_counts().sort_index()

# S5: MULTIMODAL OVERLAP
log("Section 5: Multimodal overlap ...")
all_usable_ids = usable_cxr_ids & gen_usable_ids & dst_usable_ids
cxr_gen_ids    = usable_cxr_ids & gen_usable_ids
cxr_dst_ids    = usable_cxr_ids & dst_usable_ids
gen_dst_ids    = gen_usable_ids & dst_usable_ids
log(f"  all3={len(all_usable_ids):,}  cxr+gen={len(cxr_gen_ids):,}  cxr+dst={len(cxr_dst_ids):,}  gen+dst={len(gen_dst_ids):,}")

# BUILD SUMMARY CSV
log("Building summary CSV ...")
sr = [
    {"section":"imaging","metric":"total_linked_conditions","value":len(linked)},
    {"section":"imaging","metric":"usable_cxr_conditions","value":len(usable_cxr_ids)},
    {"section":"imaging","metric":"avg_studies_per_condition","value":round(img_per_cond["n_studies"].mean(),2)},
    {"section":"imaging","metric":"avg_series_per_condition","value":round(img_per_cond["n_series"].mean(),2)},
    {"section":"imaging","metric":"max_studies_per_condition","value":int(img_per_cond["n_studies"].max())},
    {"section":"genomics","metric":"usable_genomic_conditions","value":len(gen_usable_ids)},
    {"section":"genomics","metric":"conditions_with_sra","value":int(has_sra)},
    {"section":"genomics","metric":"conflict_lineage","value":int(conflict_lin)},
    {"section":"genomics","metric":"unknown_lineage","value":int(unknown_lin)},
    {"section":"dst","metric":"usable_dst_conditions","value":len(dst_usable_ids)},
    {"section":"overlap","metric":"all_three_usable","value":len(all_usable_ids)},
    {"section":"overlap","metric":"cxr_genomics_usable","value":len(cxr_gen_ids)},
    {"section":"overlap","metric":"cxr_dst_usable","value":len(cxr_dst_ids)},
    {"section":"overlap","metric":"genomics_dst_usable","value":len(gen_dst_ids)},
    {"section":"patients","metric":"unique_patients","value":unique_patients},
    {"section":"patients","metric":"patients_multi_condition","value":multi_cond},
]
for drug,s in dst_drug_stats.items():
    sr.append({"section":"dst_drug","metric":drug,
        "value":s["usable_RS"],"R":s["R"],"S":s["S"],"I":s["I"],
        "not_tested":s["not_tested"],"NaN":s["NaN"],"min_class":s["min_class"],
        "pct_R":s["pct_R"],"pct_S":s["pct_S"]})
os.makedirs(OUTPUT_DIR, exist_ok=True)
pd.DataFrame(sr).to_csv(SUMMARY_PATH, index=False, encoding="utf-8")
log(f"  Summary CSV: {SUMMARY_PATH}")

# WRITE FULL REPORT
log("Writing audit report ...")
ts = datetime.datetime.now().isoformat(timespec="seconds")
R = []
def r(line=""): R.append(str(line))

r(hdr()); r("TB PORTALS MARCH 2025 -- MASTER COHORT DETAILED AUDIT REPORT")
r(f"Generated : {ts}"); r(f"Input     : {MASTER_CSV}"); r(hdr())

r(hdr("SECTION 1: CXR / IMAGING AUDIT")); r()
r(f"  Total linked conditions (CXR+Genomics+DST)     : {len(linked):,}")
r(f"  Imaging raw rows for these conditions           : {len(img_linked):,}")
r(f"  Conditions with >=1 non-outlier CXR series      : {len(usable_cxr_ids):,}  ({pct(len(usable_cxr_ids),len(linked))})")
r(f"  Conditions where ALL series are outliers        : {len(linked)-len(usable_cxr_ids):,}  ({pct(len(linked)-len(usable_cxr_ids),len(linked))})")
r(sub_hdr("Imaging Studies per Condition (3,079 linked)"))
r(f"  Mean={img_per_cond['n_studies'].mean():.2f}  Median={img_per_cond['n_studies'].median():.1f}  Min={int(img_per_cond['n_studies'].min())}  Max={int(img_per_cond['n_studies'].max())}  Std={img_per_cond['n_studies'].std():.2f}")
r(sub_hdr("DICOM Series per Condition (3,079 linked)"))
r(f"  Mean={img_per_cond['n_series'].mean():.2f}  Median={img_per_cond['n_series'].median():.1f}  Min={int(img_per_cond['n_series'].min())}  Max={int(img_per_cond['n_series'].max())}  Std={img_per_cond['n_series'].std():.2f}")
r(sub_hdr("Imaging Modalities (raw series rows)"))
for mod,cnt in mod_counts.items(): r(f"  {str(mod):10s}: {cnt:,}")
r(sub_hdr("type_of_resistance (per condition, from imaging metadata)"))
for val,cnt in torc.items(): r(f"  {str(val):35s}: {cnt:,}  ({pct(cnt,len(linked))})")
r(sub_hdr("outcome (per condition, from imaging metadata)"))
for val,cnt in outc.items(): r(f"  {str(val):35s}: {cnt:,}  ({pct(cnt,len(linked))})")
r(sub_hdr("cxr_outlier (raw series rows, linked 3,079)"))
for val,cnt in cxr_outlier_dist.items(): r(f"  {str(val):20s}: {cnt:,}  ({pct(cnt,len(img_linked))})")
r(sub_hdr("Missing Values in Imaging Rows (linked 3,079)"))
if len(img_missing)==0: r("  No missing values.")
else:
    for col,n in img_missing.items(): r(f"  {col:40s}: {n:,}  ({pct(n,len(img_linked))})")
r(sub_hdr("CXR Modeling Usability"))
r(W70("DICOM file paths are available via series_instance_content_url in the imaging CSV, "
      "with paths relative to the zip archives (format: patient_id/StudyUID/SeriesUID/SOPUID.dcm). "
      "Only cxr_outlier='normal' series should be used. "
      "Best binary label: type_of_resistance (Sensitive vs MDR/XDR, derived from clinical records). "
      "Best multi-class label: type_of_resistance (6 classes, check balance above). "
      "Outcome can be used as auxiliary label."))

r(); r(hdr("SECTION 2: GENOMICS AUDIT")); r()
r(f"  Genomics raw rows for linked 3,079              : {len(gen_linked):,}")
r(f"  Conditions with >=1 SRA ID                      : {int(has_sra):,}  ({pct(int(has_sra),len(linked))})")
r(f"  Genomics rows with gene_snp_mutations data       : {int(has_snp):,}  ({pct(int(has_snp),len(gen_linked))} of genomics rows)")
r(f"  Usable genomics conditions (valid lineage+SRA)  : {len(gen_usable_ids):,}  ({pct(len(gen_usable_ids),len(linked))})")
r(f"  Conflicting main lineage                         : {int(conflict_lin):,}")
r(f"  Unknown main lineage                             : {int(unknown_lin):,}")
r(f"  Specimens per condition: Mean={spec_stats['mean']:.2f}  Max={int(spec_stats['max'])}")
r(sub_hdr("Main Lineage Distribution"))
for val,cnt in lineage_vals.items(): r(f"  {str(val):35s}: {cnt:,}  ({pct(cnt,len(linked))})")
r(sub_hdr("Genomic Drug Resistance Type (most severe per condition)"))
for val,cnt in gdr_vals.items(): r(f"  {str(val):35s}: {cnt:,}  ({pct(cnt,len(linked))})")
r(sub_hdr("WGS Per-Drug Resistance Calls (linked 3,079 conditions)"))
r(f"  {'Drug':35s} {'R':>5} {'S':>5} {'-':>5} {'unk':>5} {'NaN':>5} {'RS_tot':>7}")
r("  " + "-"*65)
for drug,s in sorted(wgs_summary.items(), key=lambda x:-x[1]["total_RS"]):
    r(f"  {drug:35s} {s['R']:>5} {s['S']:>5} {s['dash']:>5} {s['unknown']:>5} {s['NaN']:>5} {s['total_RS']:>7}")
r(sub_hdr("Feature Suitability and Leakage Notes"))
r(W70("VALID INPUT FEATURES: main_lineage, sub_lineage, n_genomic_specimens, n_sequencing_runs, "
      "and all wgs_* columns (20 per-drug WGS resistance calls -- genome-sequence derived, "
      "independent from culture-based DST)."))
r()
r(W70("LEAKAGE WARNING: Do NOT use genomic_drug_resistance_type as a raw input feature alongside "
      "wgs_* columns when predicting dst_pheno_* -- it is a summary of the same WGS pipeline. "
      "gene_snp_mutations is a free-text concatenated mutation list requiring structured parsing "
      "before any ML use (e.g., one-hot encoding per named mutation)."))

r(); r(hdr("SECTION 3: SEQUENCED DST AUDIT")); r()
r(f"  DST raw rows for linked 3,079                   : {len(dst_linked):,}")
r(f"  Conditions with >=1 phenotypic R or S call      : {len(dst_usable_ids):,}  ({pct(len(dst_usable_ids),len(linked))})")
r(f"  DST observations: Mean={obs_stats['mean']:.2f}  Median={obs_stats['50%']:.1f}  Max={int(obs_stats['max'])}")
r(sub_hdr("DST Test Methods Distribution (top combinations)"))
for val,cnt in methods_dist.items(): r(f"  {str(val):50s}: {cnt:,}")
r(sub_hdr("Non-null Result Rows per Method (linked 3,079)"))
for m,cnt in sorted(method_row_counts.items(), key=lambda x:-x[1]): r(f"  {m:20s}: {cnt:,}")
r(sub_hdr("Per-Drug Phenotypic DST Counts (ALL 27 drugs, linked 3,079 conditions)"))
r(f"  {'Drug':35s} {'R':>5} {'S':>5} {'I':>4} {'NT':>6} {'NaN':>5} {'RS_tot':>7} {'pct_R':>7} {'pct_S':>7} {'MinCls':>7}")
r("  " + "-"*90)
for drug in dst_drugs:
    s = dst_drug_stats[drug]
    r(f"  {drug:35s} {s['R']:>5} {s['S']:>5} {s['I']:>4} {s['not_tested']:>6} {s['NaN']:>5} "
      f"{s['usable_RS']:>7} {s['pct_R']:>7.1f} {s['pct_S']:>7.1f} {s['min_class']:>7}")
r(sub_hdr("STRONG TARGETS: min_class>=50, RS>=100, minority>=10%"))
if len(strong_drugs)==0:
    r("  No drug meets all three strong criteria simultaneously.")
else:
    r(f"  {'Drug':35s} {'R':>5} {'S':>5} {'RS_tot':>7} {'MinCls':>7}  pct_R  pct_S")
    for drug,rw in strong_drugs.iterrows():
        r(f"  {drug:35s} {int(rw['R']):>5} {int(rw['S']):>5} {int(rw['usable_RS']):>7} {int(rw['min_class']):>7}  {rw['pct_R']:.1f}%  {rw['pct_S']:.1f}%")
r(sub_hdr("PARTIAL TARGETS: min_class 10-49 (viable with class-weighting or SMOTE)"))
if len(partial_drugs)==0: r("  None.")
else:
    for drug,rw in partial_drugs.iterrows():
        r(f"  {drug:35s}  R={int(rw['R'])}  S={int(rw['S'])}  MinCls={int(rw['min_class'])}  pct_R={rw['pct_R']:.1f}%")
r(sub_hdr("INSUFFICIENT DATA: min_class < 10 (not recommended as primary target)"))
for drug,rw in insuff_drugs.iterrows():
    r(f"  {drug:35s}  R={int(rw['R'])}  S={int(rw['S'])}  MinCls={int(rw['min_class'])}")

r(); r(hdr("SECTION 4: PATIENT / CONDITION STRUCTURE")); r()
r(f"  Total linked conditions                         : {len(linked):,}")
r(f"  Conditions with patient_id                      : {has_pid:,}  ({pct(has_pid,len(linked))})")
r(f"  Unique patient_ids                              : {unique_patients:,}")
r(f"  Conditions / patients ratio                     : {len(linked)/unique_patients:.3f}")
r(f"  Patients with > 1 linked condition              : {multi_cond:,}  ({pct(multi_cond,unique_patients)} of patients)")
r(f"  Maximum conditions per patient                  : {max_cond}")
r(sub_hdr("Conditions-per-Patient Distribution"))
for n_cond,n_pts in cond_dist.items(): r(f"  {n_cond} condition(s) : {n_pts:,} patients")
r(sub_hdr("Leakage-Safe Split Strategy"))
r(W70(f"CRITICAL: Split unit must be PATIENT (patient_id), not condition_id. "
      f"{multi_cond} patients have multiple conditions -- condition-level splitting would "
      "allow the same patient to appear in both train and test sets, causing patient-level leakage. "
      "RECOMMENDED: sklearn GroupShuffleSplit or GroupKFold with groups=patient_id. "
      "Suggested split: 70/10/20 train/val/test (patient-grouped). "
      "For cross-validation: 5-fold GroupKFold. "
      "Stratify by type_of_resistance to maintain class proportions."))

r(); r(hdr("SECTION 5: MULTIMODAL OVERLAP (USABILITY)")); r()
r("  Usable definition per domain:")
r("    CXR usable      = >=1 non-outlier DICOM series (cxr_outlier='normal')")
r("    Genomics usable = has >=1 SRA ID AND non-Unknown/Conflicting lineage")
r("    DST usable      = has >=1 drug with phenotypic R or S call"); r()
r(f"  {'Domain combination':42s} {'Count':>6}  {'% of 3,079':^12}")
r("  " + "-"*65)
r(f"  {'CXR usable':42s} {len(usable_cxr_ids):>6}  ({pct(len(usable_cxr_ids),len(linked)):^12})")
r(f"  {'Genomics usable':42s} {len(gen_usable_ids):>6}  ({pct(len(gen_usable_ids),len(linked)):^12})")
r(f"  {'DST usable':42s} {len(dst_usable_ids):>6}  ({pct(len(dst_usable_ids),len(linked)):^12})")
r(f"  {'CXR + Genomics + DST  (all 3 usable)':42s} {len(all_usable_ids):>6}  ({pct(len(all_usable_ids),len(linked)):^12})")
r(f"  {'CXR + Genomics usable':42s} {len(cxr_gen_ids):>6}  ({pct(len(cxr_gen_ids),len(linked)):^12})")
r(f"  {'CXR + DST usable':42s} {len(cxr_dst_ids):>6}  ({pct(len(cxr_dst_ids),len(linked)):^12})")
r(f"  {'Genomics + DST usable':42s} {len(gen_dst_ids):>6}  ({pct(len(gen_dst_ids),len(linked)):^12})")

r(); r(hdr("SECTION 6: PREDICTION TASK RECOMMENDATION")); r()
r("  Based strictly on actual data counts. No assumptions."); r()
r("  PRIORITY 1: Binary Drug Resistance Classification (R vs S per drug)")
r(W70("Target: dst_pheno_{drug} (R vs S). Culture-based phenotypic ground truth -- "
      "the clinical gold standard. Input features: CXR images (non-outlier DICOM), "
      "WGS features (lineage, wgs_* drug resistance calls from sequencing -- independent from culture DST), "
      "patient demographics (age_of_onset, sex, country). "
      "This is NOT leaking because WGS and culture-DST are independent assays.", "    "))
r()
r("  Recommended drug targets ranked by minority class size:")
r(f"  {'Drug':35s} {'R':>5} {'S':>5} {'RS_tot':>7} {'MinCls':>8}  Tier")
r("  " + "-"*70)
all_viable = list(strong_drugs.iterrows()) + list(partial_drugs.iterrows())
if not all_viable:
    r("  NOTE: No drugs meet even partial criteria. Further investigation required.")
else:
    for drug,rw in all_viable:
        tier = "STRONG" if drug in strong_drugs.index else "PARTIAL"
        r(f"  {drug:35s} {int(rw['R']):>5} {int(rw['S']):>5} {int(rw['usable_RS']):>7} {int(rw['min_class']):>8}  {tier}")
r()
r("  PRIORITY 2: Multi-class Drug Resistance Type from CXR (CXR-only baseline)")
for val,cnt in torc.items(): r(f"    {str(val):35s}: {cnt:,}")
r()
r("  LEAKAGE WARNINGS:")
r(W70("1. Split by patient_id (not condition_id). "
      "2. Do NOT use genomic_drug_resistance_type as a raw input feature alongside wgs_* columns. "
      "3. Do NOT use any dst_pheno_* column as a feature when predicting another dst_pheno_* "
      "unless there is an explicit clinical rationale and feature-target separation is confirmed. "
      "4. type_of_resistance (imaging metadata) correlates with DST phenotype -- "
      "use carefully to avoid indirect target leakage.", "  "))
r(); r(hdr()); r("END OF AUDIT REPORT"); r(hdr())

os.makedirs(OUTPUT_DIR, exist_ok=True)
with open(REPORT_PATH,"w",encoding="utf-8") as f:
    f.write("\n".join(R))
log(f"Report: {REPORT_PATH}")
log(f"Summary CSV: {SUMMARY_PATH}")
log("AUDIT COMPLETE.")
_lf.close()