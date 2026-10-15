"""Attribution for the 56-descriptor compact subset, computed on held-out rows only.

Why this is not the usual feature-importance plot.

  Attributions are computed only for rows the model did not see. For each of the
  thirty structure-disjoint partitions the pipeline is refitted on that partition's
  training rows with the hyperparameters its own inner cross-validation selected,
  and TreeSHAP is evaluated on the held-out rows. An attribution computed on
  training rows describes what the model memorised; one computed on held-out rows
  describes what it uses to predict. Every row is held out in several partitions,
  so each contributes several independent attributions.

  The refit is verified rather than assumed. The random state is fixed, so
  refitting with the stored hyperparameters on the stored training indices must
  reproduce the held-out coefficient of determination already recorded for that
  partition. The script asserts this to machine precision, which makes the
  attributions properties of the models the paper already reports rather than of
  a new model that happens to resemble them.

  Shapley values are taken with respect to the marginal distribution of the
  training rows, the interventional option, rather than by following tree paths.
  The interaction-energy block is strongly collinear, and the path-dependent
  estimator divides credit between collinear columns in a way that depends on the
  tree structure. Block totals are reported as the primary result for the same
  reason: a sum over a correlated group is stable where the split within it is not.

  Two diagnostics accompany the ranking, because on a multi-target dataset a large
  attribution has two possible meanings. The share of each descriptor's variance
  that lies between the four targets says whether the model is using it as a proxy
  for protein identity, which a four-column indicator alone already predicts at
  0.475. The spread of each descriptor's rank across the thirty partitions says
  whether its position in the ranking is reproducible.

Writes to results/shap56.

    python shap_compact56.py
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "benchmark_work" / "src"))
sys.path.insert(0, str(ROOT))

import ablation                                    # patches datasets.load  # noqa: E402
import datasets                                    # noqa: E402
from robust import outer_splits                    # noqa: E402
from sweep import make_pipeline, model_spec        # noqa: E402

import shap                                        # noqa: E402
from sklearn.metrics import r2_score               # noqa: E402

RES = ROOT / "results"
OUT = RES / "shap56"
DATASET = "md_compact56"
VARIANT, MODEL = "raw", "rf"
REPEATS = 30

# The five blocks the Methods describes, plus the per-residue block that has no
# ligand-only counterpart. Assignment is by descriptor definition, not by name
# matching, so it is stated here explicitly and checked for completeness.
RESIDUES = ("ALA", "ARG", "ASP", "GLU", "ILE", "LEU", "LYS", "MET",
            "PHE", "TRP", "TYR", "VAL")
STABILITY = ("PL RMSD", "PL RMSF", "L RMSD", "L RMSF")
MOTION = ("Explained-variance-ratio-pc1", "Explained-variance-ratio-pc2",
          "Explained-variance-ratio-pc3")
GLOBAL_ENERGY = ("Total energy", "Potential energy", "Kinetic energy",
                 "Coulombic energy", "Excluded volume interactions",
                 "Energy with forces", "SS charges_atoms")
SURFACE = ("SASA",)

# Amino-acid chemistry, for reading the per-residue block. The descriptor sums
# interaction types before aggregating by residue identity, so this grouping is
# the finest interpretation the descriptor supports.
CHEMISTRY = {"ALA": "apolar", "ILE": "apolar", "LEU": "apolar", "VAL": "apolar",
             "MET": "apolar", "PHE": "aromatic", "TRP": "aromatic",
             "TYR": "aromatic", "ARG": "cationic", "LYS": "cationic",
             "ASP": "anionic", "GLU": "anionic"}


def block_of(name):
    if name in RESIDUES:
        return "per-residue interactions"
    if name in STABILITY:
        return "structural stability"
    if name in MOTION:
        return "ligand conformational motion"
    if name in GLOBAL_ENERGY:
        return "global energy terms"
    if name in SURFACE:
        return "solvent accessible surface"
    return "interaction energy decomposition"


def eta_squared(values, labels):
    """Share of a descriptor's variance lying between the four protein targets."""
    v = np.asarray(values, dtype=float)
    total = ((v - v.mean()) ** 2).sum()
    if total <= 0:
        return np.nan
    between = 0.0
    for lab in pd.unique(labels):
        g = v[np.asarray(labels) == lab]
        between += len(g) * (g.mean() - v.mean()) ** 2
    return float(between / total)


def main():
    warnings.filterwarnings("ignore")
    OUT.mkdir(parents=True, exist_ok=True)

    X, y, meta = datasets.load(DATASET)
    groups = datasets.groups_for(meta)
    names = list(X.columns)
    if X.shape != (122, 56):
        sys.exit("expected a 122 by 56 matrix, got %s" % (X.shape,))

    ann = datasets.annotations()
    targets = ann["target"].iloc[meta["row_ids"]].reset_index(drop=True).to_numpy()

    stored = pd.read_csv(RES / "p30" / "ablation30.csv")
    stored = stored[(stored.dataset == DATASET) & (stored.variant == VARIANT) &
                    (stored.model == MODEL)].set_index("repeat").sort_index()
    if len(stored) != REPEATS:
        sys.exit("expected %d stored partitions, found %d" % (REPEATS, len(stored)))

    splits = outer_splits(groups, REPEATS)
    # one row per (held-out row, partition) attribution, in the original 56 columns
    rows, meta_rows, checks = [], [], []
    for rep, (tr, te) in enumerate(splits):
        rec = stored.loc[rep]
        if int(rec["n_test"]) != len(te) or int(rec["n_train"]) != len(tr):
            sys.exit("partition %d does not match the stored split sizes" % rep)
        params = json.loads(rec["best"])
        spec = model_spec(MODEL)
        spec.estimator.set_params(**params)
        pipe = make_pipeline(VARIANT, spec, None)
        pipe.fit(X.iloc[tr], y.iloc[tr])
        pred = np.asarray(pipe.predict(X.iloc[te])).reshape(-1)
        got = float(r2_score(y.iloc[te], pred))
        gap = abs(got - float(rec["r2_test"]))
        checks.append({"repeat": rep, "stored_r2": float(rec["r2_test"]),
                       "refit_r2": got, "difference": gap,
                       "hyperparameters": rec["best"]})
        if gap > 1e-9:
            sys.exit("partition %d does not reproduce: stored %.10f, refit %.10f"
                     % (rep, float(rec["r2_test"]), got))

        # the columns that survived this partition's variance gate
        keep = pipe.named_steps["variance"].keep_
        kept = [n for n, k in zip(names, keep) if k]
        head = pipe[:-1]
        bg = head.transform(X.iloc[tr])
        fg = head.transform(X.iloc[te])
        expl = shap.TreeExplainer(pipe.named_steps["model"], data=bg,
                                  feature_perturbation="interventional")
        sv = expl.shap_values(fg, check_additivity=True)
        sv = np.asarray(sv)
        if sv.shape != (len(te), len(kept)):
            sys.exit("partition %d: shap array is %s, expected %s"
                     % (rep, sv.shape, (len(te), len(kept))))
        # additivity: base value plus attributions must equal the prediction
        recon = float(np.abs(expl.expected_value + sv.sum(axis=1) - pred).max())
        checks[-1]["additivity_gap"] = recon
        # Interventional TreeSHAP accumulates in single precision, so the identity
        # holds to a small fraction of the potency range rather than to machine
        # precision. The tolerance is one per cent of that range, and the realised
        # gap, about a tenth of one per cent, is recorded for every partition
        # rather than left implicit.
        span = float(y.max() - y.min())
        if recon > 1e-2 * span:
            sys.exit("partition %d: attributions do not sum to the prediction "
                     "(%.2e against a tolerance of %.2e)"
                     % (rep, recon, 1e-2 * span))

        frame = pd.DataFrame(0.0, index=range(len(te)), columns=names)
        frame.loc[:, kept] = sv
        frame["__row"] = te
        frame["__repeat"] = rep
        rows.append(frame)
        meta_rows.append(pd.DataFrame({"row": te, "repeat": rep,
                                       "prediction": pred,
                                       "measured": y.iloc[te].to_numpy(),
                                       "target": targets[te]}))
        print("  partition %2d  refit reproduces r2 %.4f  |  %d held-out rows  |  "
              "%d columns kept" % (rep, got, len(te), len(kept)), flush=True)

    sv_all = pd.concat(rows, ignore_index=True)
    info = pd.concat(meta_rows, ignore_index=True)
    pd.DataFrame(checks).to_csv(OUT / "refit_verification.csv", index=False)

    # ----------------------------------------------------------- the ranking
    absv = sv_all[names].abs()
    per_partition = absv.groupby(sv_all["__repeat"]).mean()
    ranks = per_partition.rank(axis=1, ascending=False)
    summary = pd.DataFrame({
        "Descriptor": names,
        "Block": [block_of(n) for n in names],
        "Mean absolute SHAP": absv.mean().to_numpy(),
        "Standard deviation across partitions": per_partition.std().to_numpy(),
        "Mean signed SHAP": sv_all[names].mean().to_numpy(),
        "Best rank across partitions": ranks.min().to_numpy(),
        "Worst rank across partitions": ranks.max().to_numpy(),
        "Median rank across partitions": ranks.median().to_numpy(),
        "Between-target variance share":
            [eta_squared(X[n].to_numpy(), targets) for n in names],
        "Correlation with potency":
            [float(np.corrcoef(X[n], y)[0, 1]) if X[n].std() > 0 else np.nan
             for n in names],
        # The direction in which the model uses a descriptor: the dependence
        # between a descriptor's value and the attribution it receives on the
        # rows where it was held out. The mean signed attribution is near zero
        # for every descriptor by construction and says nothing about direction.
        "Direction of use":
            [float(np.corrcoef(X[n].to_numpy()[sv_all["__row"].to_numpy()],
                               sv_all[n].to_numpy())[0, 1])
             if np.std(X[n].to_numpy()[sv_all["__row"].to_numpy()]) > 0
             else np.nan
             for n in names],
    })
    summary["Rank"] = summary["Mean absolute SHAP"].rank(ascending=False).astype(int)
    summary["Share of total attribution"] = (summary["Mean absolute SHAP"] /
                                             summary["Mean absolute SHAP"].sum())
    summary = summary.sort_values("Rank").reset_index(drop=True)

    blocks = (summary.groupby("Block")
              .agg(Descriptors=("Descriptor", "size"),
                   total=("Mean absolute SHAP", "sum"),
                   per_descriptor=("Mean absolute SHAP", "mean"))
              .reset_index())
    blocks["Share of total attribution"] = blocks["total"] / blocks["total"].sum()
    # per-partition block totals, so the block result carries its own spread
    blk_part = per_partition.T.groupby([block_of(n) for n in names]).sum().T
    blocks = blocks.merge(
        pd.DataFrame({"Block": blk_part.columns,
                      "Share standard deviation across partitions":
                          (blk_part.div(blk_part.sum(axis=1), axis=0)).std().to_numpy()}),
        on="Block")
    blocks = blocks.sort_values("total", ascending=False).reset_index(drop=True)

    residue = summary[summary.Block == "per-residue interactions"].copy()
    residue["Chemistry"] = residue["Descriptor"].map(CHEMISTRY)
    chem = (residue.groupby("Chemistry")
            .agg(Residues=("Descriptor", "size"),
                 total=("Mean absolute SHAP", "sum"),
                 per_residue=("Mean absolute SHAP", "mean"))
            .sort_values("total", ascending=False).reset_index())

    # Does the ranking depend on using thirty partitions?
    first_ten = absv[sv_all["__repeat"] < 10].mean()
    order30 = summary.set_index("Descriptor")["Mean absolute SHAP"]
    spearman = float(pd.Series(first_ten[order30.index]).corr(order30,
                                                             method="spearman"))

    summary.to_csv(OUT / "shap_descriptors.csv", index=False)
    blocks.to_csv(OUT / "shap_blocks.csv", index=False)
    chem.to_csv(OUT / "shap_residue_chemistry.csv", index=False)
    sv_all.to_csv(OUT / "shap_values_heldout.csv", index=False)
    info.to_csv(OUT / "shap_heldout_rows.csv", index=False)
    pd.Series({
        "dataset": DATASET, "variant": VARIANT, "model": MODEL,
        "partitions": REPEATS,
        "attributions": len(sv_all),
        "distinct_rows_attributed": int(sv_all["__row"].nunique()),
        "attributions_per_row_mean": round(len(sv_all) / sv_all["__row"].nunique(), 2),
        "largest_refit_difference": max(c["difference"] for c in checks),
        "largest_additivity_gap": max(c["additivity_gap"] for c in checks),
        "rank_agreement_ten_against_thirty": round(spearman, 4),
        "per_residue_share": round(float(
            blocks.loc[blocks.Block == "per-residue interactions",
                       "Share of total attribution"].iloc[0]), 4),
    }).to_csv(OUT / "shap_constants.csv", header=False)

    print("\n" + "=" * 78)
    print("REFIT VERIFICATION: largest difference from the stored held-out value "
          "%.2e" % max(c["difference"] for c in checks))
    print("ADDITIVITY: largest gap between base plus attributions and prediction "
          "%.2e" % max(c["additivity_gap"] for c in checks))
    print("%d attributions over %d distinct rows, %.1f per row"
          % (len(sv_all), sv_all["__row"].nunique(),
             len(sv_all) / sv_all["__row"].nunique()))
    print("rank agreement, first ten partitions against all thirty: rho = %.3f"
          % spearman)
    print("\n" + "=" * 78)
    print("BLOCK TOTALS")
    print(blocks.round(4).to_string(index=False))
    print("\n" + "=" * 78)
    print("TOP FIFTEEN DESCRIPTORS")
    cols = ["Rank", "Descriptor", "Block", "Mean absolute SHAP",
            "Share of total attribution", "Median rank across partitions",
            "Between-target variance share", "Correlation with potency"]
    print(summary[cols].head(15).round(4).to_string(index=False))
    print("\n" + "=" * 78)
    print("PER-RESIDUE BLOCK, BY AMINO-ACID CHEMISTRY")
    print(chem.round(4).to_string(index=False))
    print()
    print(residue[["Rank", "Descriptor", "Chemistry", "Mean absolute SHAP",
                   "Mean signed SHAP", "Between-target variance share",
                   "Correlation with potency"]].round(4).to_string(index=False))
    print("\nwrote 7 files to %s" % OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
