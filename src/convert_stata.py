"""Convert CBPS .dta files to csv for easier loading."""
import pyreadstat, os, glob

RAW = "data_raw"
OUT = "data_processed/csv"
os.makedirs(OUT, exist_ok=True)

for fpath in sorted(glob.glob(os.path.join(RAW, "**/*.dta"), recursive=True)):
    fname = os.path.basename(fpath)
    short = fname.replace("cbps_baseline_", "").replace("_nopii", "").replace(".dta", "")
    df, _ = pyreadstat.read_dta(fpath)
    df.columns = df.columns.str.lower().str.strip()
    df.to_csv(os.path.join(OUT, f"{short}.csv"), index=False)
    print(f"{short}: {df.shape}")
