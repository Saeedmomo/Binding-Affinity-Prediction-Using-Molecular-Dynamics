"""Revision: Supplementary analysis (Chemical Diversity), Supplementary analysis (Correlation/VIF),
Matrix check (Table S1 exact non-constant counts), and Supplementary analysis (Saved Split Indices).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors, MACCSkeys
from rdkit.Chem.Scaffolds import MurckoScaffold

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
OUT = REPO_ROOT / "results" / "supplementary"
sys.path.insert(0, str(SRC_DIR))

import ablation  # noqa: E402
import datasets  # noqa: E402
from robust import inner_cv, outer_splits  # noqa: E402


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ann = datasets.annotations()

    # ------------------------------------------------------------------
    # 1. Supplementary analysis: Chemical & Scaffold Diversity Audit (94 unique, 122 complexes)
    # ------------------------------------------------------------------
    print("=== 1. CHEMICAL & SCAFFOLD DIVERSITY AUDIT ===")
    aq_core = Chem.MolFromSmarts("O=C1c2ccccc2C(=O)c2ccccc12")

    uniq = ann.drop_duplicates(subset=["smiles"]).copy().reset_index(drop=True)
    assert len(uniq) == 94, f"expected 94 unique SMILES, got {len(uniq)}"

    scaffolds, generic_scaffolds, is_aq, mws, charges, heavy_atoms = [], [], [], [], [], []
    ecfp4_fps, maccs_fps = [], []
    for smi in uniq["smiles"]:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            mol = Chem.MolFromSmiles(smi, sanitize=False)
            mol.UpdatePropertyCache(strict=False)
            try:
                Chem.SanitizeMol(mol, Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES)
            except Exception:
                Chem.SanitizeMol(
                    mol,
                    Chem.SanitizeFlags.SANITIZE_ALL
                    ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE
                    ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES
                    ^ Chem.SanitizeFlags.SANITIZE_SETAROMATICITY,
                )
        try:
            scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
            gscaf = MurckoScaffold.MakeScaffoldGeneric(MurckoScaffold.GetScaffoldForMol(mol))
            gscaf_smi = Chem.MolToSmiles(gscaf)
        except Exception:
            scaf = smi
            gscaf_smi = smi
        scaffolds.append(scaf)
        generic_scaffolds.append(gscaf_smi)
        is_aq.append(bool(mol.HasSubstructMatch(aq_core)))
        mws.append(float(Descriptors.MolWt(mol)))
        charges.append(int(Chem.GetFormalCharge(mol)))
        heavy_atoms.append(int(mol.GetNumHeavyAtoms()))
        ecfp4_fps.append(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048))
        maccs_fps.append(MACCSkeys.GenMACCSKeys(mol))

    uniq["murcko_scaffold"] = scaffolds
    uniq["generic_scaffold"] = generic_scaffolds
    uniq["has_anthraquinone_core"] = is_aq
    uniq["rdkit_mw"] = mws
    uniq["rdkit_charge"] = charges
    uniq["rdkit_heavy"] = heavy_atoms

    # Pairwise Tanimoto similarity (all 94*(93)/2 = 4371 pairs)
    ecfp_sims, maccs_sims = [], []
    ecfp_nn, maccs_nn = [], []
    for i in range(len(uniq)):
        s_e = DataStructs.BulkTanimotoSimilarity(ecfp4_fps[i], ecfp4_fps)
        s_m = DataStructs.BulkTanimotoSimilarity(maccs_fps[i], maccs_fps)
        ecfp_nn.append(max(s_e[j] for j in range(len(uniq)) if j != i))
        maccs_nn.append(max(s_m[j] for j in range(len(uniq)) if j != i))
        for j in range(i + 1, len(uniq)):
            ecfp_sims.append(s_e[j])
            maccs_sims.append(s_m[j])

    scaf_counts = pd.Series(scaffolds).value_counts()
    top_scaf = scaf_counts.index[0]
    top_scaf_n = int(scaf_counts.iloc[0])

    # Per-target breakdown
    ann_m = ann.merge(uniq[["smiles", "murcko_scaffold", "has_anthraquinone_core", "rdkit_mw", "rdkit_charge", "rdkit_heavy"]], on="smiles", how="left")
    fp_idx = {smi: i for i, smi in enumerate(uniq["smiles"])}
    tgt_rows = []
    for tgt in ["ESR1", "MAPK1", "TDP1", "TP53", "ALL (122 complexes / 94 unique)"]:
        sub = ann_m if tgt.startswith("ALL") else ann_m[ann_m["target"] == tgt]
        u_sub = sub.drop_duplicates(subset=["smiles"])
        idxs = [fp_idx[s] for s in u_sub["smiles"]]
        pe, pm = [], []
        for ii in range(len(idxs)):
            for jj in range(ii + 1, len(idxs)):
                pe.append(DataStructs.TanimotoSimilarity(ecfp4_fps[idxs[ii]], ecfp4_fps[idxs[jj]]))
                pm.append(DataStructs.TanimotoSimilarity(maccs_fps[idxs[ii]], maccs_fps[idxs[jj]]))
        tgt_rows.append({
            "Target": tgt,
            "Complexes (n)": int(len(sub)),
            "Unique structures": int(len(u_sub)),
            "Unique Murcko scaffolds": int(u_sub["murcko_scaffold"].nunique()),
            "Top scaffold count (%)": f"{int(u_sub['murcko_scaffold'].value_counts().iloc[0])} ({100*u_sub['murcko_scaffold'].value_counts().iloc[0]/len(u_sub):.1f}%)",
            "Anthraquinone core (%)": f"{int(u_sub['has_anthraquinone_core'].sum())} ({100*u_sub['has_anthraquinone_core'].mean():.1f}%)",
            "ECFP4 Tanimoto median (IQR)": f"{np.median(pe):.3f} ({np.percentile(pe,25):.3f}-{np.percentile(pe,75):.3f})",
            "MACCS Tanimoto median (IQR)": f"{np.median(pm):.3f} ({np.percentile(pm,25):.3f}-{np.percentile(pm,75):.3f})",
            "MW median (range)": f"{u_sub['rdkit_mw'].median():.1f} ({u_sub['rdkit_mw'].min():.1f}-{u_sub['rdkit_mw'].max():.1f})",
            "Formal charge counts": str(u_sub["rdkit_charge"].value_counts().sort_index().to_dict()),
            "pIC50 mean +/- SD": f"{sub['PIC50'].mean():.2f} +/- {sub['PIC50'].std():.2f}",
            "pIC50 range": f"{sub['PIC50'].min():.2f} to {sub['PIC50'].max():.2f}",
        })
    df_div = pd.DataFrame(tgt_rows)
    df_div.to_csv(OUT / "chemical_diversity_summary.csv", index=False)
    scaf_counts.reset_index().rename(columns={"index": "murcko_scaffold", "count": "n_unique_compounds"}).to_csv(
        OUT / "murcko_scaffolds.csv", index=False
    )
    pd.DataFrame({
        "metric": ["ECFP4_all_pairs", "MACCS_all_pairs", "ECFP4_nearest_neighbor", "MACCS_nearest_neighbor"],
        "n": [len(ecfp_sims), len(maccs_sims), len(ecfp_nn), len(maccs_nn)],
        "mean": [np.mean(ecfp_sims), np.mean(maccs_sims), np.mean(ecfp_nn), np.mean(maccs_nn)],
        "median": [np.median(ecfp_sims), np.median(maccs_sims), np.median(ecfp_nn), np.median(maccs_nn)],
        "q25": [np.percentile(ecfp_sims, 25), np.percentile(maccs_sims, 25), np.percentile(ecfp_nn, 25), np.percentile(maccs_nn, 25)],
        "q75": [np.percentile(ecfp_sims, 75), np.percentile(maccs_sims, 75), np.percentile(ecfp_nn, 75), np.percentile(maccs_nn, 75)],
        "max": [np.max(ecfp_sims), np.max(maccs_sims), np.max(ecfp_nn), np.max(maccs_nn)],
    }).to_csv(OUT / "tanimoto_similarity_stats.csv", index=False)
    print(df_div.to_string(index=False))
    print(f"  Top Murcko scaffold: {top_scaf} ({top_scaf_n}/94 = {100*top_scaf_n/94:.1f}%), singletons={(scaf_counts==1).sum()}/{len(scaf_counts)}")

    # ------------------------------------------------------------------
    # 2. Supplementary analysis: Descriptor Correlation Matrix & VIF / Condition Number
    # ------------------------------------------------------------------
    print("\n=== 2. COMPACT56 CORRELATION & VIF AUDIT ===")
    X_c56, _, _ = datasets.load("md_compact56")
    corr_p = X_c56.corr(method="pearson")
    corr_s = X_c56.corr(method="spearman")
    corr_p.to_csv(OUT / "compact56_corr_pearson.csv")
    corr_s.to_csv(OUT / "compact56_corr_spearman.csv")

    # Standardize and compute VIF via pseudo-inverse / OLS R^2
    Z = (X_c56 - X_c56.mean()) / X_c56.std(ddof=0)
    Z_np = Z.to_numpy(dtype=float)
    svals = np.linalg.svd(Z_np, compute_uv=False)
    cond_num = float(svals[0] / svals[-1]) if svals[-1] > 0 else np.inf

    from sklearn.linear_model import LinearRegression
    vif_rows = []
    for j, col in enumerate(X_c56.columns):
        others = [k for k in range(X_c56.shape[1]) if k != j]
        r2_j = LinearRegression().fit(Z_np[:, others], Z_np[:, j]).score(Z_np[:, others], Z_np[:, j])
        vif = float(1.0 / (1.0 - r2_j)) if r2_j < 1.0 - 1e-12 else np.inf
        abs_r = corr_p[col].drop(index=col).abs()
        vif_rows.append({
            "Descriptor": col,
            "Max |Pearson r|": round(float(abs_r.max()), 4),
            "Most correlated partner": str(abs_r.idxmax()),
            "Pairs with |r| >= 0.70": int((abs_r >= 0.70).sum()),
            "Pairs with |r| >= 0.90": int((abs_r >= 0.90).sum()),
            "Collinearity R2": round(float(r2_j), 5),
            "VIF": round(vif, 2) if np.isfinite(vif) else np.inf,
        })
    df_vif = pd.DataFrame(vif_rows).sort_values("VIF", ascending=False)
    df_vif.to_csv(OUT / "compact56_vif.csv", index=False)

    # Pairwise high-correlation summary
    iu = np.triu_indices(corr_p.shape[0], k=1)
    vals_r = np.abs(corr_p.to_numpy()[iu])
    print(f"  Condition number (Compact56 standardized): {cond_num:.2e}")
    print(f"  Pairs (of {len(vals_r)}): |r|>=0.70 -> {(vals_r>=0.70).sum()}, |r|>=0.90 -> {(vals_r>=0.90).sum()}")
    print(f"  VIF > 10: {(df_vif['VIF'] > 10).sum()} / 56 | VIF > 100: {(df_vif['VIF'] > 100).sum()} / 56 | median VIF: {df_vif['VIF'].median():.1f}")
    pd.DataFrame([{
        "n_descriptors": 56,
        "n_pairs": int(len(vals_r)),
        "pairs_abs_r_ge_070": int((vals_r >= 0.70).sum()),
        "pairs_abs_r_ge_090": int((vals_r >= 0.90).sum()),
        "condition_number": cond_num,
        "n_vif_gt_10": int((df_vif["VIF"] > 10).sum()),
        "n_vif_gt_100": int((df_vif["VIF"] > 100).sum()),
        "median_vif": float(df_vif["VIF"].median()),
    }]).to_csv(OUT / "compact56_collinearity_summary.csv", index=False)

    # ------------------------------------------------------------------
    # 3. Matrix check: Table S1 Exact Non-Constant Column Counts
    # ------------------------------------------------------------------
    print("\n=== 3. TABLE S1 EXACT NON-CONSTANT COLUMN COUNTS ===")
    s1_rows = []
    for key, label in [
        ("md_core89", "Simulation-derived (89)"),
        ("md_compact56", "Compact trajectory subset (56)"),
        ("padel", "PaDEL"),
        ("mol2desc", "PyDescriptor"),
        ("dft", "Quantum-chemical"),
    ]:
        X, _, m = datasets.load(key)
        if key == "mol2desc":
            raw_cols = X.shape[1] + m.get("dropped_constant_columns", 0)
            nonconst = X.shape[1]
            # Also check nunique > 1 after median imputation
            nu = int((X.nunique(dropna=True) > 1).sum())
            s1_rows.append({"Representation": label, "Total raw columns": raw_cols, "Non-constant columns (var > 1e-12)": nonconst, "Columns with >1 unique non-NaN value": nu, "NaN cells": m["n_nan_cells"]})
        else:
            nu = int((X.nunique(dropna=True) > 1).sum())
            v = np.nanvar(X.to_numpy(dtype=float), axis=0)
            nv = int((v > 1e-12).sum())
            s1_rows.append({"Representation": label, "Total raw columns": X.shape[1], "Non-constant columns (var > 1e-12)": nv, "Columns with >1 unique non-NaN value": nu, "NaN cells": m["n_nan_cells"]})
    df_s1 = pd.DataFrame(s1_rows)
    df_s1.to_csv(OUT / "descriptor_matrix_nonconstant_counts.csv", index=False)
    print(df_s1.to_string(index=False))

    # ------------------------------------------------------------------
    # 4. Supplementary analysis: Export Exact Validation Splits (Outer 30 + Inner 5-Fold)
    # ------------------------------------------------------------------
    print("\n=== 4. EXPORTING EXACT 30-PARTITION VALIDATION SPLIT INDICES ===")
    _, _, meta = datasets.load("md_core89")
    groups = datasets.groups_for(meta)
    splits = outer_splits(groups, 30)
    export = {"seed_rule": "GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=1000+repeat)", "inner_rule": "GroupKFold(n_splits=5, shuffle=True, random_state=42)", "partitions": []}
    flat_rows = []
    for rep, (tr, te) in enumerate(splits):
        folds = inner_cv("group", groups[tr])
        export["partitions"].append({
            "repeat": rep,
            "random_state": 1000 + rep,
            "train_indices": [int(i) for i in tr],
            "test_indices": [int(i) for i in te],
            "inner_folds": [{"fold": f, "train_pos": [int(i) for i in itr], "val_pos": [int(i) for i in iva]} for f, (itr, iva) in enumerate(folds)],
        })
        for idx in tr:
            flat_rows.append({"repeat": rep, "row_index": int(idx), "mol_name": ann.loc[idx, "mol_name"], "target": ann.loc[idx, "target"], "role": "train"})
        for idx in te:
            flat_rows.append({"repeat": rep, "row_index": int(idx), "mol_name": ann.loc[idx, "mol_name"], "target": ann.loc[idx, "target"], "role": "test"})
    (OUT / "validation_splits_30.json").write_text(json.dumps(export, indent=2), encoding="utf-8")
    pd.DataFrame(flat_rows).to_csv(OUT / "validation_splits_30.csv", index=False)
    print("  Saved validation_splits_30.json and .csv")


if __name__ == "__main__":
    main()
