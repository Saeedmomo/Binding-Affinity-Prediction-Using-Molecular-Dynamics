"""Learning curves: whether more systems would raise performance, and by how much.

The benchmark concludes that the margin between the simulation-derived set and
PaDEL is limited by the number of ligand-protein systems rather than by the
number of resampling partitions, because the dependence correction has a floor
that added partitions cannot pass. That conclusion is an inference from the
form of the correction. This script tests it directly by withholding training
systems and measuring what performance is lost.

Protocol. Within each of the thirty structure-disjoint partitions the held-out
set is left exactly as it is, so every training size is scored against the same
compounds and the curve is not confounded by an easier or harder test set at
one end. The training partition is then subsampled by canonical structure
rather than by row, which keeps the subsample structure-disjoint from the
held-out set and prevents a structure from being half present. Subsampling is
seeded per partition, and the sizes are nested, so a smaller training set is a
subset of a larger one and the curve for a partition is monotone in information
rather than in luck.

Hyperparameters are re-selected by the inner group-disjoint folds at every
training size, because the complexity a learner can support depends on how much
data it has and holding the hyperparameters fixed at their full-sample values
would understate performance at small sizes. The learner family is held fixed
at the configuration the benchmark reports for that representation, so the
curve isolates the effect of training size on a stated model rather than mixing
it with a change of model.

The largest size withholds nothing, so it must reproduce the benchmark's own
held-out value for that representation and configuration. That is an identity,
not a tolerance: the same rows, inner folds, grid and seed. It is asserted,
and it verifies the whole subsampling path at once.

Extrapolation. The partition medians are fitted with the standard inverse power
law for a learning curve, in which performance approaches a ceiling as the
training set grows: r2(n) = ceiling - a * n ** (-b). The ceiling estimates what
the representation would reach with unlimited systems of the same kind, and the
number of systems required to come within a stated distance of it follows from
the same fit. The fit is bootstrapped over partitions, so the ceiling carries an
interval rather than a single optimistic number, and the extrapolation is
reported with the warning it deserves: it assumes further systems resemble the
122 already present, which is an assumption about chemistry and not a property
of the fit.

Whether the curve is still rising is judged on the upper quarter of the range
rather than on the final step. The final step adds about a tenth to the
training data, and a gain of the size seen here is not separable from zero over
thirty partitions, so resting the verdict on it would mistake low power for a
plateau. Both are reported.

Writes to results/v7.

    python learning_curve_v7.py                   the full run
    python learning_curve_v7.py --quick           fewer partitions, a smoke test
    python learning_curve_v7.py --summarise-only  recompute from the stored fits
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
import warnings
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
from scipy import optimize, stats
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "benchmark_work" / "src"))
sys.path.insert(0, str(ROOT))

import datasets                                     # noqa: E402
from robust import PCA_COMPONENTS, inner_cv, outer_splits   # noqa: E402
from sweep import make_pipeline, model_spec         # noqa: E402

RES = ROOT / "results"
OUT = RES / "v7"

# The configuration the benchmark reports for each representation, held fixed so
# the curve describes training size rather than a change of learner.
PLAN = (("md_core89", "raw", "rf", "Simulation-derived"),
        ("padel", "raw", "xgb", "PaDEL"))
FRACTIONS = (0.30, 0.45, 0.60, 0.75, 0.90, 1.00)
REPEATS = 30


def subsample_groups(groups_train, fraction, seed):
    """Nested subsample of training rows, drawn by structure.

    One permutation of the distinct structures is drawn per partition, and each
    fraction takes a prefix of it. The sizes are therefore nested: the rows at
    0.30 are a subset of those at 0.45, so a partition's curve reflects added
    information rather than a different draw at every point.
    """
    uniq = np.array(sorted(set(groups_train)))
    order = np.random.RandomState(seed).permutation(len(uniq))
    take = max(2, int(round(fraction * len(uniq))))
    chosen = set(uniq[order[:take]])
    mask = np.array([g in chosen for g in groups_train])
    return mask, len(chosen)


def power_law(n, ceiling, a, b):
    return ceiling - a * np.power(n, -b)


def fit_ceiling(sizes, scores):
    """Inverse power law fit, returning the ceiling, the scale and the exponent."""
    sizes = np.asarray(sizes, float)
    scores = np.asarray(scores, float)
    try:
        popt, _ = optimize.curve_fit(
            power_law, sizes, scores,
            p0=[max(scores) + 0.05, 1.0, 0.5],
            bounds=([max(scores) - 0.02, 1e-6, 0.05], [1.0, 1e6, 3.0]),
            maxfev=40000)
        return float(popt[0]), float(popt[1]), float(popt[2])
    except Exception:
        return np.nan, np.nan, np.nan


def systems_for(ceiling, a, b, target):
    """Training systems needed to reach a stated score under the fitted law."""
    if not np.isfinite([ceiling, a, b]).all() or target >= ceiling:
        return np.nan
    return float((a / (ceiling - target)) ** (1.0 / b))


def verify_full_size(curve):
    """The largest training size must reproduce the stored benchmark exactly."""
    verify = []
    stored = pd.read_csv(RES / "p30" / "robust_main30.csv")
    for dataset, variant, model, label in PLAN:
        s = stored[(stored.dataset == dataset) & (stored.variant == variant) &
                   (stored.model == model)].set_index("repeat")
        full = curve[(curve.dataset == dataset) & (curve.fraction == 1.0)]
        for t in full.itertuples():
            if t.repeat in s.index:
                verify.append({
                    "Representation": label, "repeat": t.repeat,
                    "curve_r2": t.r2_test,
                    "stored_r2": float(s.loc[t.repeat, "r2_test"]),
                    "difference": abs(t.r2_test - float(s.loc[t.repeat, "r2_test"])),
                    "curve_n_train": t.n_train,
                    "stored_n_train": int(s.loc[t.repeat, "n_train"])})
    vt = pd.DataFrame(verify)
    vt.to_csv(OUT / "learning_curve_verification.csv", index=False)
    if vt.empty:
        print("note: no full-size rows to verify")
        return
    if (vt.curve_n_train != vt.stored_n_train).any():
        sys.exit("the full training size does not match the stored partition")
    worst = float(vt.difference.max())
    print("full size reproduces the benchmark: largest difference %.2e over %d "
          "partitions" % (worst, len(vt)))
    if worst > 1e-9:
        sys.exit("the full training size does not reproduce the stored value")


def summarise_and_report(curve):
    """Curve, ceiling and verdict from the stored fits.

    Kept separate from the fitting loop so the summary can be recomputed from
    learning_curve_raw.csv without paying for the refits again.
    """
    verify_full_size(curve)

    summary = (curve.groupby(["Representation", "fraction"])
               .agg(training_rows=("n_train", "median"),
                    training_systems=("n_train_groups", "median"),
                    median=("r2_test", "median"),
                    mean=("r2_test", "mean"),
                    lower=("r2_test", lambda v: v.quantile(0.25)),
                    upper=("r2_test", lambda v: v.quantile(0.75)),
                    partitions=("r2_test", "size"))
               .reset_index())
    summary.to_csv(OUT / "learning_curve.csv", index=False)
    print()
    print("LEARNING CURVE")
    print(summary.to_string(index=False))

    # --------------------------------------------------- ceiling and its interval
    fits = []
    for label in summary.Representation.unique():
        s = summary[summary.Representation == label].sort_values("fraction")
        sizes = s.training_systems.to_numpy()
        ceiling, a, b = fit_ceiling(sizes, s["median"])
        wide = curve[curve.Representation == label].pivot_table(
            index="repeat", columns="fraction", values="r2_test")
        boot, rng = [], np.random.RandomState(11)
        for _ in range(600):
            idx = rng.randint(0, len(wide), len(wide))
            med = wide.iloc[idx].median().reindex(sorted(wide.columns)).to_numpy()
            c, _a, _b = fit_ceiling(sizes, med)
            if np.isfinite(c):
                boot.append(c)
        boot = np.array(boot)
        attained = float(s[s.fraction == 1.0]["median"].iloc[0])
        fits.append({
            "Representation": label,
            "Training systems at full size":
                int(s[s.fraction == 1.0].training_systems.iloc[0]),
            "Median held-out R2 at full size": round(attained, 4),
            "Median held-out R2 at the smallest size":
                round(float(s["median"].iloc[0]), 4),
            "Rise across the curve": round(attained - float(s["median"].iloc[0]), 4),
            "Fitted ceiling": (round(ceiling, 4) if np.isfinite(ceiling)
                               else "not identified"),
            "Ceiling interval": ("%.3f to %.3f" % (np.percentile(boot, 2.5),
                                                   np.percentile(boot, 97.5))
                                 if len(boot) > 50 else "not identified"),
            "Exponent": round(b, 3) if np.isfinite(b) else "not identified",
            "Remaining headroom": (round(ceiling - attained, 4)
                                   if np.isfinite(ceiling) else "not identified"),
            "Systems to come within 0.05 of the ceiling":
                (int(round(systems_for(ceiling, a, b, ceiling - 0.05)))
                 if np.isfinite(ceiling) else "not identified"),
            "Systems to come within 0.02 of the ceiling":
                (int(round(systems_for(ceiling, a, b, ceiling - 0.02)))
                 if np.isfinite(ceiling) else "not identified")})
    ft = pd.DataFrame(fits)
    ft.to_csv(OUT / "learning_curve_fit.csv", index=False)
    print()
    print("CEILING")
    print(ft.to_string(index=False))

    # ----------------------------- is the curve still rising at the largest size?
    tail = []
    for label in summary.Representation.unique():
        wide = curve[curve.Representation == label].pivot_table(
            index="repeat", columns="fraction", values="r2_test")
        cols = sorted(wide.columns)
        last = cols[-1]

        def span(lo):
            d = (wide[last] - wide[lo]).dropna()
            if len(d) <= 5 or d.nunique() <= 1:
                return (float(d.median()) if len(d) else np.nan), "", np.nan
            return (float(d.median()),
                    "%d of %d" % (int((d > 0).sum()), len(d)),
                    float(stats.wilcoxon(d).pvalue))

        fin_gain, fin_imp, fin_p = span(cols[-2])
        verdict_from = cols[-3] if len(cols) >= 3 else cols[0]
        up_gain, up_imp, up_p = span(verdict_from)
        tail.append({
            "Representation": label,
            "Final step from fraction": cols[-2], "To fraction": last,
            "Final step median gain": round(fin_gain, 4),
            "Final step partitions improving": fin_imp,
            "Final step signed rank p": round(fin_p, 4),
            "Upper span from fraction": verdict_from,
            "Median gain": round(up_gain, 4),
            "Partitions improving": up_imp,
            "Signed rank p": round(up_p, 4)})
    tt = pd.DataFrame(tail)
    tt.to_csv(OUT / "learning_curve_tail.csv", index=False)
    print()
    print("STILL RISING AT THE LARGEST SIZE")
    print(tt.to_string(index=False))
    print()
    print("wrote %s" % (OUT / "learning_curve.csv"))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--summarise-only", action="store_true",
                    help="recompute the curve, the ceiling and the verdict from "
                         "learning_curve_raw.csv without refitting anything")
    args = ap.parse_args()
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                  errors="replace")
    warnings.filterwarnings("ignore")
    OUT.mkdir(parents=True, exist_ok=True)

    if args.summarise_only:
        raw = OUT / "learning_curve_raw.csv"
        if not raw.exists():
            sys.exit("missing %s" % raw)
        curve = pd.read_csv(raw)
        print("recomputing from %d stored fits" % len(curve))
        return summarise_and_report(curve)

    repeats = 6 if args.quick else REPEATS
    rows = []
    for dataset, variant, model, label in PLAN:
        X, y, meta = datasets.load(dataset)
        groups = datasets.groups_for(meta)
        print("%s: %s, %d rows by %d columns, configuration %s %s"
              % (label, dataset, X.shape[0], X.shape[1], variant, model),
              flush=True)
        for rep, (tr, te) in enumerate(outer_splits(groups, repeats)):
            for frac in FRACTIONS:
                mask, n_groups = subsample_groups(groups[tr], frac, seed=7000 + rep)
                sub = tr[mask]
                spec = model_spec(model)
                grid = {"model__%s" % k: v for k, v in spec.grid.items()}
                if variant == "pca":
                    comps = sorted({min(c, len(sub) - 1, X.shape[1])
                                    for c in PCA_COMPONENTS})
                    grid["pca__n_components"] = comps
                folds = inner_cv("group", groups[sub])
                t0 = time.perf_counter()
                gs = GridSearchCV(make_pipeline(variant, spec, None), grid,
                                  scoring="r2", cv=folds, n_jobs=1,
                                  refit=True, error_score="raise")
                gs.fit(X.iloc[sub], y.iloc[sub])
                pred = np.asarray(gs.best_estimator_.predict(X.iloc[te])).reshape(-1)
                rows.append({
                    "Representation": label, "dataset": dataset,
                    "variant": variant, "model": model, "repeat": rep,
                    "fraction": frac, "n_train": len(sub),
                    "n_train_groups": n_groups, "n_test": len(te),
                    "r2_cv": float(gs.best_score_),
                    "r2_test": float(r2_score(y.iloc[te], pred)),
                    "rmse_test": float(np.sqrt(mean_squared_error(y.iloc[te], pred))),
                    "seconds": time.perf_counter() - t0,
                    "best": json.dumps(
                        {k.split("__")[-1]: (v.item() if isinstance(v, np.generic) else v)
                         for k, v in gs.best_params_.items()}, sort_keys=True)})
                print("  rep%02d frac%.2f n=%3d groups=%2d test r2=%.3f (%.0fs)"
                      % (rep, frac, len(sub), n_groups,
                         rows[-1]["r2_test"], rows[-1]["seconds"]), flush=True)

    curve = pd.DataFrame(rows)
    curve.to_csv(OUT / "learning_curve_raw.csv", index=False)
    return summarise_and_report(curve)


if __name__ == "__main__":
    raise SystemExit(main())
