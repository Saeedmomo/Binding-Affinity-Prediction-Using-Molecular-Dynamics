"""Revision: Supplementary analysis Archived — MD Reproducibility, 50ns vs 100ns Convergence,
4-Target Split-Half Stability, and Existing TDP1 Repeat-Run Consistency Analysis.
"""
from __future__ import annotations

import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
OUT = REPO_ROOT / "results" / "supplementary"
MDS = Path(r"D:\Chua files\MDS_analysis")
COMP = MDS / "100and50ns_compa"


def parse_sid_dat(text: str) -> pd.DataFrame | None:
    """Parse Schrödinger SID PL_RMSD.dat or PL-Contacts_*.dat (tab/space separated)."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if len(lines) < 5:
        return None
    # Detect numeric rows
    rows = []
    for ln in lines:
        parts = ln.split()
        try:
            vals = [float(x) for x in parts]
            rows.append(vals)
        except ValueError:
            continue
    if len(rows) < 5:
        return None
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("=== R1-MAJOR-6 OPTION A: RECOVERED MD CONVERGENCE, SPLIT-HALF & REPEAT AUDIT ===")

    # 1. Existing 50 ns vs 100 ns SASA / RMSD / RMSF t-tests
    ttest_p = COMP / "T-Test_Results_for_100ns_vs_50ns_Simulations_SASA.csv"
    if ttest_p.exists():
        tdf = pd.read_csv(ttest_p)
        tdf.to_csv(OUT / "md_50ns_vs_100ns_ttests.csv", index=False)
        print("\n--- 1. Existing 4-Target 50 ns vs 100 ns t-Tests ---")
        print(tdf.to_string(index=False))

    # 2. Split-half (0-25 ns vs 25-50 ns) trajectory stability from recovered raw-data-*.zip across all 4 targets
    zip_map = {
        "ESR1 (1SJ0 cocrystal, 50ns)": COMP / "1SJ0" / "raw-data-20250205T182817Z-001.zip",
        "TP53 (6GGB cocrystal, 50ns)": COMP / "6GGB" / "raw-data-20250205T185554Z-001.zip",
        "MAPK1 (8AOJ cocrystal, 50ns)": COMP / "8AOJ" / "raw-data-20250205T185958Z-001.zip",
        "TDP1 (6N0D cocrystal, 50ns)": COMP / "6NOD" / "raw-data-20250205T191011Z-001.zip",
        "TDP1 (6N0D Active2nd, 100ns #1)": COMP / "6NOD" / "raw-data-20250205T191229Z-001.zip",
        "TDP1 (6N0D Active2nd, 100ns #2)": COMP / "6NOD" / "raw-data-20250205T191415Z-001.zip",
    }

    split_rows = []
    for label, zp in zip_map.items():
        if not zp.exists():
            continue
        with zipfile.ZipFile(zp) as z:
            for name in z.namelist():
                if name.endswith("PL_RMSD.dat"):
                    raw = z.read(name).decode("utf-8", errors="replace")
                    df = parse_sid_dat(raw)
                    if df is not None and df.shape[1] >= 3:
                        # Typical Desmond PL_RMSD.dat: frame, P-CA, P-Backbone, P-Heavy, L-fit-P, L-fit-L
                        # Use columns 1 (protein) and -2 or -1 (ligand)
                        n = len(df)
                        half = n // 2
                        p_col = df.iloc[:, 1].to_numpy()
                        l_col = df.iloc[:, -2].to_numpy() if df.shape[1] >= 4 else df.iloc[:, -1].to_numpy()
                        split_rows.append({
                            "System": label,
                            "n_frames": n,
                            "Prot_RMSD_H1_mean": round(float(p_col[:half].mean()), 3),
                            "Prot_RMSD_H2_mean": round(float(p_col[half:].mean()), 3),
                            "Prot_RMSD_diff_A": round(float(p_col[half:].mean() - p_col[:half].mean()), 3),
                            "Lig_RMSD_H1_mean": round(float(l_col[:half].mean()), 3),
                            "Lig_RMSD_H2_mean": round(float(l_col[half:].mean()), 3),
                            "Lig_RMSD_diff_A": round(float(l_col[half:].mean() - l_col[:half].mean()), 3),
                        })
    df_split = pd.DataFrame(split_rows)
    df_split.to_csv(OUT / "md_split_half_rmsd.csv", index=False)
    print("\n--- 2. Split-Half (First Half vs Second Half) Stability Across All 4 Targets ---")
    print(df_split.to_string(index=False))

    # 3. Also check split-half stability of TotalEnergy across all 4 targets (50 ns) + TDP1 repeat run (100 ns vs redo 100 ns)!
    ene_map = {
        "ESR1 (1SJ0 cocrystal, 50ns)": COMP / "1SJ0" / "TotalEnergy_1SJ0-cocrystal_50ns.csv",
        "TP53 (6GGB cocrystal, 50ns)": COMP / "6GGB" / "TotalEnergy_6GGB-cocrystal_50ns.csv",
        "MAPK1 (8AOJ cocrystal, 50ns)": COMP / "8AOJ" / "TotalEnergy_8AOJ-cocrystal_50ns.csv",
        "TDP1 (6N0D cocrystal, 50ns)": COMP / "6NOD" / "TotalEnergy_6N0D_cocrystal_50ns.csv",
        "TDP1 (6N0D cocrystal, 100ns)": COMP / "6NOD" / "TotalEnergy_6N0D_cocrystal_100ns.csv",
        "TDP1 (6N0D Active2nd, 100ns run1)": COMP / "6NOD" / "TotalEnergy_6NOD_Active2nd_100ns.csv",
        "TDP1 (6N0D Active2nd, 100ns redo)": COMP / "6NOD" / "TotalEnergy_6NOD_Active2nd_redo100ns.csv",
    }
    ene_rows = []
    for label, ep in ene_map.items():
        if not ep.exists():
            continue
        df = pd.read_csv(ep)
        col = [c for c in df.columns if "energy" in c.lower()][0]
        vals = df[col].dropna().to_numpy(dtype=float)
        h = len(vals) // 2
        h1, h2 = vals[:h], vals[h:]
        rel_diff_pct = 100.0 * (h2.mean() - h1.mean()) / abs(vals.mean())
        ene_rows.append({
            "System": label,
            "n_frames": len(vals),
            "Mean_Energy_kcal": round(float(vals.mean()), 2),
            "SD_Energy_kcal": round(float(vals.std()), 2),
            "CV_pct": round(100.0 * float(vals.std()) / abs(float(vals.mean())), 4),
            "H1_mean": round(float(h1.mean()), 2),
            "H2_mean": round(float(h2.mean()), 2),
            "H2_minus_H1_pct": round(float(rel_diff_pct), 4),
        })
    df_ene = pd.DataFrame(ene_rows)
    df_ene.to_csv(OUT / "md_energy_stability_and_repeat.csv", index=False)
    print("\n--- 3. Total Energy Split-Half & TDP1 Repeat-Run Consistency ---")
    print(df_ene.to_string(index=False))

    # 4. Compare TDP1 6N0D-Active2nd 50ns vs redo100ns pairwise energy-group tables if both parse cleanly
    # Also check 1SJ0/50ns_VS_100ns.xlsx sheets
    xls = COMP / "1SJ0" / "50ns_VS_100ns.xlsx"
    if xls.exists():
        xl = pd.ExcelFile(xls)
        print(f"\n--- 4. 1SJ0/50ns_VS_100ns.xlsx sheets: {xl.sheet_names} ---")
        for sh in xl.sheet_names[:3]:
            d = xl.parse(sh)
            print(f"  Sheet '{sh}': shape={d.shape}, cols={list(d.columns)[:8]}")


if __name__ == "__main__":
    main()
