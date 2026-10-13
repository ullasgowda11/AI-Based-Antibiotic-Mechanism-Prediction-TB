import os
import sys
import datetime
import re
import pandas as pd
import numpy as np

PROJECT_ROOT = r"C:\Users\Ullas gowda\OneDrive\Desktop\Major Project"
BASE_DL      = r"C:\Users\Ullas gowda\Downloads"
MASTER_CSV   = os.path.join(PROJECT_ROOT, "datasets", "processed", "master_cohort.csv")
SPLITS_CSV   = os.path.join(PROJECT_ROOT, "datasets", "processed", "splits.csv")
GEN_SRC      = os.path.join(BASE_DL, "TB_Portals_Published_Genomics_Data_March_2025",
                            "TB_Portals_Published_Genomics_Data_March_2025",
                            "TB_Portals_Genomics_March_2025.csv")

OUTPUT_DIR   = os.path.join(PROJECT_ROOT, "datasets", "processed")
GEN_OUT_DIR  = os.path.join(OUTPUT_DIR, "genomics")
GEN_CSV_OUT  = os.path.join(OUTPUT_DIR, "genomic_features.csv")
GEN_BENCHMARK_CSV_OUT = os.path.join(OUTPUT_DIR, "genomic_features_benchmark.csv")

def log(msg):
    print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

log("Starting Genomic Feature Preparation & Mutational Engineering...")

os.makedirs(GEN_OUT_DIR, exist_ok=True)

splits  = pd.read_csv(SPLITS_CSV, low_memory=False)
master  = pd.read_csv(MASTER_CSV, low_memory=False)
gen_raw = pd.read_csv(GEN_SRC, low_memory=False, dtype=str)
for c in gen_raw.columns:
    gen_raw[c] = gen_raw[c].str.strip()

eligible_ids = set(splits["condition_id"])
log(f"Loaded {len(splits):,} eligible conditions from splits.csv.")

# Filter master and raw genomics for eligible conditions
master_el = master[master["condition_id"].isin(eligible_ids)].copy().reset_index(drop=True)
gen_el    = gen_raw[gen_raw["condition_id"].isin(eligible_ids)].copy()

# Parse gene_snp_mutations per condition
# Aggregate gene_snp_mutations across specimens for a condition if multiple exist
def extract_genes_and_mutations(text_series):
    genes = set()
    raw_tokens = set()
    for txt in text_series.dropna():
        # Split by comma or space
        parts = [p.strip() for p in re.split(r"[,;\s]+", txt) if p.strip()]
        for p in parts:
            raw_tokens.add(p)
            # Gene name is usually alphanumeric (e.g. rpoB, katG, embB, pncA, gyrA, rpsL, rrs, gid, fabG1, eis, ethA, embA, etc.)
            gene_match = re.match(r"^([a-zA-Z0-9]+)", p)
            if gene_match:
                genes.add(gene_match.group(1).lower())
    return genes, raw_tokens

# Map mutations per condition
cond_mut_text = gen_el.groupby("condition_id")["gene_snp_mutations"].apply(lambda x: " ".join(x.dropna())).reset_index()

# Find top gene mutations across cohort
all_genes = set()
all_tokens = set()
for txt in cond_mut_text["gene_snp_mutations"]:
    tokens = [t.strip(",; ") for t in txt.split() if t.strip(",; ")]
    for t in tokens:
        all_tokens.add(t)
        m = re.match(r"^([a-zA-Z0-9]+)", t)
        if m:
            all_genes.add(m.group(1).lower())

log(f"Discovered {len(all_genes):,} unique genes and {len(all_tokens):,} mutation tokens in genomic records.")

# Focus on primary resistance-associated genes & top frequent mutation tokens
gene_counts = {}
for g in sorted(all_genes):
    count = cond_mut_text["gene_snp_mutations"].str.lower().str.contains(g).sum()
    gene_counts[g] = count

top_genes = [g for g, cnt in sorted(gene_counts.items(), key=lambda x: -x[1]) if cnt >= 5]
log(f"Selected top {len(top_genes):,} genes present in >= 5 conditions.")

# Create genomic feature dataframe starting with identifiers
gf = master_el[["condition_id", "patient_id"]].copy()

# 1. Lineage One-Hot Encoding
main_lin = master_el["genomic_main_lineage"].fillna("Unknown").astype(str)
lin_dummies = pd.get_dummies(main_lin, prefix="lin", dtype=int)
gf = pd.concat([gf, lin_dummies], axis=1)

# 2. Specimen & Run Counts
gf["n_genomic_specimens"] = master_el["n_genomic_specimens"].fillna(1).astype(int)
gf["n_sequencing_runs"]   = master_el["n_sequencing_runs"].fillna(1).astype(int)

# 3. Demographics (Sex & Age)
sex_val = master_el["sex"].fillna("Unknown").astype(str)
sex_dummies = pd.get_dummies(sex_val, prefix="sex", dtype=int)
gf = pd.concat([gf, sex_dummies], axis=1)

age_val = pd.to_numeric(master_el["age_of_onset"], errors="coerce")
gf["age_of_onset"] = age_val.fillna(age_val.median())

# 4. Mutational Binary Feature Indicators
cond_mut_map = dict(zip(cond_mut_text["condition_id"], cond_mut_text["gene_snp_mutations"].str.lower()))

for gene in top_genes:
    col_name = f"mut_gene_{gene}"
    gf[col_name] = gf["condition_id"].map(lambda cid: 1 if gene in cond_mut_map.get(cid, "") else 0)

# Merge split information
gf = gf.merge(splits[["condition_id", "split", "dst_pheno_rifampicin"]], on="condition_id", how="inner")

# 5. Create Benchmark Genomic Features (EXP-02B only)
gf_benchmark = gf.copy()
wgs_rif_val  = master_el["wgs_rifampicin"].fillna("unknown").astype(str)
wgs_rif_dummies = pd.get_dummies(wgs_rif_val, prefix="wgs_rif_call", dtype=int)
gf_benchmark = pd.concat([gf_benchmark, wgs_rif_dummies], axis=1)

# Leakage Verification: Ensure dst_pheno_*, genomic_drug_resistance_type, type_of_resistance are NOT present
forbidden_cols = ["genomic_drug_resistance_type", "type_of_resistance", "outcome", "treatment_outcome"]
for fc in forbidden_cols:
    assert fc not in gf.columns, f"LEAKAGE DETECTED: {fc} found in primary genomic features!"

assert "wgs_rifampicin" not in gf.columns, "LEAKAGE DETECTED: wgs_rifampicin found in primary genomic features!"

# Save feature files
gf.to_csv(GEN_CSV_OUT, index=False, encoding="utf-8")
gf_benchmark.to_csv(GEN_BENCHMARK_CSV_OUT, index=False, encoding="utf-8")

log(f"Primary Genomic Features Saved: {GEN_CSV_OUT}")
log(f"  Dimensions: {len(gf):,} rows x {len(gf.columns)} columns")
log(f"  Feature columns (excluding IDs/split/target): {len(gf.columns) - 4}")
log(f"Benchmark Genomic Features Saved: {GEN_BENCHMARK_CSV_OUT}")
log("Genomic Feature Preparation Complete!")
