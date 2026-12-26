"""Revision: R3-1 Worked Numerical Calculations & Supporting CSVs for Every Manuscript Equation."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import r2_score

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
OUT = REPO_ROOT / "results" / "supplementary" / "worked_equations"
BENCH = REPO_ROOT / "results" / "benchmark"
sys.path.insert(0, str(SRC_DIR))

import ablation  # noqa: E402
import datasets  # noqa: E402
from nested_v7 import nb_interval, nested_series  # noqa: E402
from robust import outer_splits  # noqa: E402
from sweep import make_pipeline, model_spec  # noqa: E402


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    X_core, y, meta = datasets.load("md_core89")
    ann = datasets.annotations()
    groups = datasets.groups_for(meta)
    splits = outer_splits(groups, 30)

    report = []
    report.append("# Worked Numerical Calculations for Manuscript Equations \n")

    # 1. Eq. 1: Per-residue interaction descriptor example (Row 0: 1SJ0-anthra-Active10th)
    r0 = ann.iloc[0]
    row0_vals = X_core.iloc[0]
    eq1_df = pd.DataFrame([
        {"Residue": r, "Weighted F(r) (kcal/mol)": float(row0_vals[r]),
         "Adopted weight e(k)": 1.5 if r in {"ALA","VAL","ILE","LEU","MET","PHE","TRP","TYR"} else 4.0,
         "Implied mean contacts/frame": round(float(row0_vals[r]) / (1.5 if r in {"ALA","VAL","ILE","LEU","MET","PHE","TRP","TYR"} else 4.0), 4)}
        for r in ["LEU", "VAL", "ASP", "GLU", "PHE", "TRP", "ARG"]
    ])
    eq1_df.to_csv(OUT / "eq1_per_residue_example_row0.csv", index=False)
    report.append(f"## Eq. 1 — Per-Residue Descriptor (Row 0: `{r0['mol_name']}`, {r0['target']})\n")
    report.append(eq1_df.to_markdown(index=False) + "\n")

    # 2. pIC50 conversion example
    ic50_uM = 10 ** (6.0 - float(r0["PIC50"]))
    report.append(f"## pIC50 Conversion Example (`{r0['mol_name']}`)\n")
    report.append(f"- Measured IC50 ≈ {ic50_uM:.4f} uM = {ic50_uM*1e-6:.6e} M → pIC50 = -log10({ic50_uM*1e-6:.6e}) = **{r0['PIC50']:.6f}**.\n")

    # 3. Eq. 2: Held-out R^2 on Partition 0 (md_core89, nested choice)
    rob30 = pd.read_csv(BENCH / "robust_main30.csv")
    nest_md, cfg_md = nested_series(rob30, "md_core89")
    cfg0 = cfg_md.loc[0]
    v0, m0 = cfg0.split(" ")
    rec0 = rob30[(rob30.dataset == "md_core89") & (rob30.repeat == 0) & (rob30.variant == v0) & (rob30.model == m0)].iloc[0]
    tr0, te0 = splits[0]
    spec = model_spec(m0)
    spec.estimator.set_params(**json.loads(rec0["best"]))
    pipe = make_pipeline(v0, spec, None)
    pipe.fit(X_core.iloc[tr0], y.iloc[tr0])
    yhat0 = np.asarray(pipe.predict(X_core.iloc[te0])).reshape(-1)
    yobs0 = y.iloc[te0].to_numpy()
    ybar0 = float(yobs0.mean())
    sse0 = float(np.sum((yobs0 - yhat0) ** 2))
    sst0 = float(np.sum((yobs0 - ybar0) ** 2))
    r2_0 = 1.0 - sse0 / sst0
    assert abs(r2_0 - float(rec0["r2_test"])) < 1e-9
    p0_df = pd.DataFrame({
        "row_index": te0,
        "mol_name": ann.iloc[te0]["mol_name"].values,
        "target": ann.iloc[te0]["target"].values,
        "y_obs": np.round(yobs0, 6),
        "y_pred": np.round(yhat0, 6),
        "residual": np.round(yobs0 - yhat0, 6),
        "sq_error": np.round((yobs0 - yhat0) ** 2, 6),
        "sq_dev_mean": np.round((yobs0 - ybar0) ** 2, 6),
    })
    p0_df.to_csv(OUT / "eq2_r2_partition0_predictions.csv", index=False)
    report.append(f"## Eq. 2 — Held-Out R² (Partition 0, `md_core89`, nested choice `{cfg0}`, n_test={len(te0)})\n")
    report.append(f"- Partition mean $\\bar{{y}} = {ybar0:.6f}$, $SSE = {sse0:.6f}$, $SST = {sst0:.6f}$, $R^2 = 1 - {sse0:.6f}/{sst0:.6f} = \\mathbf{{{r2_0:.6f}}}$ (stored: {rec0['r2_test']:.6f}).\n")

    # 4. Eq. 3 & 4: Holm step-down (Table 7 LOTO 4 targets) & Nadeau-Bengio corrected t/CI (30 nested splits MD vs PaDEL)
    nest_pa, _ = nested_series(rob30, "padel")
    d30 = (nest_md - nest_pa).sort_index()
    ratio30 = float((rob30["n_test"] / rob30["n_train"]).median())
    mean_d, lo_d, hi_d, t_d, p_d = nb_interval(d30.to_numpy(), 30, ratio30)
    sd2 = float(d30.var(ddof=1))
    se_nb = float(np.sqrt((1.0 / 30.0 + ratio30) * sd2))
    t_crit = float(stats.t.ppf(0.975, 29))
    nb_df = pd.DataFrame({
        "repeat": d30.index,
        "md_core89_nested_R2": np.round(nest_md.loc[d30.index].values, 6),
        "padel_nested_R2": np.round(nest_pa.loc[d30.index].values, 6),
        "paired_diff_d": np.round(d30.values, 6),
    })
    nb_df.to_csv(OUT / "eq4_nadeau_bengio_30_partitions.csv", index=False)
    report.append("## Eq. 4 — Nadeau–Bengio Corrected t-Statistic & 95% CI (30 Nested Splits: MD vs. PaDEL)\n")
    report.append(f"- $n = 30$, $df = 29$, realized median $n_{{\\text{{test}}}}/n_{{\\text{{train}}}} = {ratio30:.6f}$\n")
    report.append(f"- $\\bar{{d}} = {mean_d:.6f}$, $s_d^2 = {sd2:.6f}$, $SE_{{\\text{{NB}}}} = \\sqrt{{(1/30 + {ratio30:.6f}) \\cdot {sd2:.6f}}} = {se_nb:.6f}$\n")
    report.append(f"- $t = {mean_d:.6f} / {se_nb:.6f} = \\mathbf{{{t_d:.4f}}}$, $p = \\mathbf{{{p_d:.6f}}}$, $t_{{0.975,29}} = {t_crit:.4f}$, 95% CI = **[`{lo_d:.4f}`, `{hi_d:.4f}`]**.\n")

    # Holm step-down on LOTO 4 targets (Table 7)
    loto_p = pd.DataFrame([
        {"Target": "TDP1", "Spearman_rho": 0.559, "raw_p": 0.0001},
        {"Target": "MAPK1", "Spearman_rho": 0.543, "raw_p": 0.0020},
        {"Target": "ESR1", "Spearman_rho": 0.333, "raw_p": 0.0964},
        {"Target": "TP53", "Spearman_rho": -0.279, "raw_p": 0.1972},
    ])
    loto_p["rank_i"] = np.arange(1, 5)
    loto_p["multiplier_m_minus_i_plus_1"] = 5 - loto_p["rank_i"]
    loto_p["step_p"] = np.minimum(1.0, loto_p["raw_p"] * loto_p["multiplier_m_minus_i_plus_1"])
    loto_p["holm_p"] = np.maximum.accumulate(loto_p["step_p"])
    loto_p.to_csv(OUT / "eq3_holm_stepdown_loto.csv", index=False)
    report.append("## Eq. 3 — Holm Step-Down Correction (Table 7 LOTO Targets)\n")
    report.append(loto_p.to_markdown(index=False) + "\n")

    # 5. Eq. 5 & 6: Analytical Structure-Constant Ceiling & Within-Structure Variance Share rho(X)
    y_all = y.to_numpy(dtype=float)
    ss_total = float(np.sum((y_all - y_all.mean()) ** 2))
    ss_within = 0.0
    struct_rows = []
    for smi, idxs in ann.groupby("smiles").groups.items():
        if len(idxs) > 1:
            yv = y_all[list(idxs)]
            ssw = float(np.sum((yv - yv.mean()) ** 2))
            ss_within += ssw
            struct_rows.append({"smiles": smi, "n_rows": len(idxs), "min_pIC50": round(float(yv.min()), 4), "max_pIC50": round(float(yv.max()), 4), "ss_within": round(ssw, 6)})
    ceiling = 1.0 - ss_within / ss_total
    rmse_floor = float(np.sqrt(ss_within / len(y_all)))
    pd.DataFrame(struct_rows).sort_values("ss_within", ascending=False).to_csv(OUT / "eq5_recurring_structures_ceiling.csv", index=False)
    n_rows = len(y_all)
    r_rec = len(struct_rows)
    m_rec = sum(r["n_rows"] for r in struct_rows)
    rho0 = (m_rec - r_rec) / (n_rows - 1)
    report.append("## Eq. 5 & 6 — Analytical Structure-Constant Ceiling & Within-Structure Variance Null\n")
    report.append(f"- $SS_{{\\text{{total}}}} = {ss_total:.6f}$, $SS_{{\\text{{within}}}} = {ss_within:.6f}$ across $r = {r_rec}$ recurring structures ($m = {m_rec}$ rows).\n")
    report.append(f"- Pooled ceiling $R^2_{{\\max}} = 1 - {ss_within:.6f}/{ss_total:.6f} = \\mathbf{{{ceiling:.6f}}}$, RMSE floor $= \\sqrt{{{ss_within:.6f}/122}} = \\mathbf{{{rmse_floor:.4f}}}$.\n")
    report.append(f"- Unrelated-column null $\\rho_0 = (m - r)/(n - 1) = ({m_rec} - {r_rec}) / 121 = \\mathbf{{{rho0:.6f}}}$.\n")

    # 6. Applicability Domain (5-NN Euclidean) worked example from stored ad_per_compound.csv & ad_constants.csv
    ad_pc = pd.read_csv(BENCH / "ad_per_compound.csv")
    ad_p0 = ad_pc[(ad_pc.representation == "md_core89") & (ad_pc.repeat == 0)] if "representation" in ad_pc.columns else ad_pc.head(10)
    ad_p0.head(10).to_csv(OUT / "eq7_applicability_domain_example.csv", index=False)
    report.append("## Applicability Domain (5-NN Euclidean) & Learning Curve Supporting Examples\n")
    report.append(f"- Saved worked 5-NN applicability-domain rows to `eq7_applicability_domain_example.csv` (from `ad_per_compound.csv`, n_total={len(ad_pc)}).\n")

    lc = pd.read_csv(BENCH / "learning_curve.csv")
    lc_fit = pd.read_csv(BENCH / "learning_curve_fit.csv")
    lc.to_csv(OUT / "eq8_learning_curve_points.csv", index=False)
    lc_fit.to_csv(OUT / "eq8_learning_curve_fit.csv", index=False)
    report.append(f"- Saved inverse power-law learning-curve points & fitted parameters to `eq8_learning_curve_points.csv` and `eq8_learning_curve_fit.csv`.\n")

    (OUT / "WORKED_EQUATIONS_SUMMARY.md").write_text("\n".join(report), encoding="utf-8")
    print(f"Saved worked equations summary and 8 companion CSVs to {OUT}")


if __name__ == "__main__":
    main()
