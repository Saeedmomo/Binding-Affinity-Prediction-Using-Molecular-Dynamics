"""Applicability domain: where the predictions can be trusted.

A held-out coefficient of determination is an average over a test set, and it
says nothing about which of its members were predicted well. For a method
whose intended use is lead optimisation, where the question is always whether
one new compound falls within what the model has seen, the average is the wrong
summary. This script computes, for every held-out prediction the benchmark
makes, how far the compound sits from the training set that produced it, and
then asks whether that distance predicts the error.

The distance is measured in the space the model actually receives, not in the
raw descriptor space: after median imputation, after the variance gate has
dropped the columns that are constant on that partition's training rows, and
after standardisation with that partition's training means and deviations. A
distance computed before those steps would be dominated by whichever descriptor
happened to carry the largest units.

The measure is the mean Euclidean distance to the five nearest training
compounds, which is the usual choice for a dataset of this size because it
tolerates a training set that is not elliptically distributed. Leverage, the
other common measure, is not usable here: the core representation has 89
columns against about 90 training rows, so the hat matrix is singular or nearly
so and every row would appear equally extreme.

The threshold is the 95th percentile of the training set's own distances,
computed by giving each training compound the same treatment as a held-out one,
that is by measuring it against the other training compounds and never against
itself. A compound further from the training set than 95 per cent of the
training set is outside the domain. This is a distribution-free threshold
fixed before any error is examined, which matters: a threshold tuned on the
errors would guarantee the result the analysis is meant to test.

Each partition is verified before it is used. Refitting with the stored
hyperparameters on the stored training rows must reproduce the held-out
coefficient of determination already recorded for that partition, which makes
the domain a property of the models the paper reports rather than of new models
that resemble them.

Every compound is held out in several partitions, so the per-compound summary
averages over several independent judgements rather than resting on one.

Writes to results/ad.

    python applicability_v7.py
"""
from __future__ import annotations

import io
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "benchmark_work" / "src"))
sys.path.insert(0, str(ROOT))

import datasets                                     # noqa: E402
from robust import outer_splits                     # noqa: E402
from sweep import make_pipeline, model_spec         # noqa: E402

from sklearn.metrics import mean_squared_error, r2_score   # noqa: E402

RES = ROOT / "results"
OUT = RES / "ad"
REPEATS = 30
NEIGHBOURS = 5
PERCENTILE = 95.0

PLAN = (("md_core89", "raw", "rf", "Simulation-derived",
         RES / "p30" / "robust_main30.csv"),
        ("padel", "raw", "xgb", "PaDEL",
         RES / "p30" / "robust_main30.csv"))


def knn_distance(reference, query, k, exclude_self=False):
    """Mean Euclidean distance from each query row to its k nearest references."""
    d = np.sqrt(((query[:, None, :] - reference[None, :, :]) ** 2).sum(axis=2))
    if exclude_self:
        np.fill_diagonal(d, np.inf)
    d.sort(axis=1)
    return d[:, :k].mean(axis=1)


def main():
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                  errors="replace")
    warnings.filterwarnings("ignore")
    OUT.mkdir(parents=True, exist_ok=True)

    ann = datasets.annotations()
    per_row, checks = [], []

    for dataset, variant, model, label, store in PLAN:
        X, y, meta = datasets.load(dataset)
        groups = datasets.groups_for(meta)
        targets = ann["target"].iloc[meta["row_ids"]].reset_index(drop=True).to_numpy()
        names = ann["mol_name"].iloc[meta["row_ids"]].reset_index(drop=True).to_numpy()

        stored = pd.read_csv(store)
        stored = stored[(stored.dataset == dataset) & (stored.variant == variant) &
                        (stored.model == model)].set_index("repeat").sort_index()
        if len(stored) != REPEATS:
            sys.exit("%s: expected %d partitions, found %d"
                     % (label, REPEATS, len(stored)))

        print("%s: %s, %s %s, %d rows by %d columns"
              % (label, dataset, variant, model, X.shape[0], X.shape[1]), flush=True)

        for rep, (tr, te) in enumerate(outer_splits(groups, REPEATS)):
            rec = stored.loc[rep]
            if int(rec["n_test"]) != len(te) or int(rec["n_train"]) != len(tr):
                sys.exit("%s partition %d does not match the stored split" % (label, rep))
            spec = model_spec(model)
            spec.estimator.set_params(**json.loads(rec["best"]))
            pipe = make_pipeline(variant, spec, None)
            pipe.fit(X.iloc[tr], y.iloc[tr])
            pred = np.asarray(pipe.predict(X.iloc[te])).reshape(-1)
            got = float(r2_score(y.iloc[te], pred))
            gap = abs(got - float(rec["r2_test"]))
            checks.append({"Representation": label, "repeat": rep,
                           "stored_r2": float(rec["r2_test"]), "refit_r2": got,
                           "difference": gap})
            if gap > 1e-9:
                sys.exit("%s partition %d does not reproduce: stored %.10f refit %.10f"
                         % (label, rep, float(rec["r2_test"]), got))

            # the space the model receives, up to but not including the learner
            head = pipe[:-1]
            train_space = np.asarray(head.transform(X.iloc[tr]), dtype=float)
            test_space = np.asarray(head.transform(X.iloc[te]), dtype=float)
            d_train = knn_distance(train_space, train_space, NEIGHBOURS,
                                   exclude_self=True)
            d_test = knn_distance(train_space, test_space, NEIGHBOURS)
            threshold = float(np.percentile(d_train, PERCENTILE))

            resid = np.asarray(y.iloc[te], dtype=float) - pred
            for pos, row in enumerate(te):
                per_row.append({
                    "Representation": label, "repeat": rep, "row": int(row),
                    "compound": names[row], "target": targets[row],
                    "observed": float(y.iloc[row]), "predicted": float(pred[pos]),
                    "error": float(resid[pos]),
                    "absolute error": float(abs(resid[pos])),
                    "distance": float(d_test[pos]),
                    "threshold": threshold,
                    "distance over threshold": float(d_test[pos] / threshold),
                    "inside": bool(d_test[pos] <= threshold),
                    "training distance median": float(np.median(d_train))})
            print("  rep%02d threshold=%.2f inside=%d of %d"
                  % (rep, threshold, int((d_test <= threshold).sum()), len(te)),
                  flush=True)

    rows = pd.DataFrame(per_row)
    rows.to_csv(OUT / "ad_predictions.csv", index=False)
    pd.DataFrame(checks).to_csv(OUT / "ad_refit_verification.csv", index=False)

    # ------------------------------------------------------------ the headline
    summary = []
    for label, g in rows.groupby("Representation"):
        ins, out = g[g.inside], g[~g.inside]

        def stats_for(frame):
            if len(frame) < 3:
                return np.nan, np.nan, np.nan
            return (float(r2_score(frame.observed, frame.predicted)),
                    float(np.sqrt(mean_squared_error(frame.observed, frame.predicted))),
                    float(frame["absolute error"].mean()))

        r2_all, rmse_all, mae_all = stats_for(g)
        r2_in, rmse_in, mae_in = stats_for(ins)
        r2_out, rmse_out, mae_out = stats_for(out)
        # agreement between distance and error, computed per partition so the
        # correlation is not inflated by pooling partitions with different scales
        rhos = [float(stats.spearmanr(s.distance, s["absolute error"]).statistic)
                for _, s in g.groupby("repeat")
                if s.distance.nunique() > 2 and s["absolute error"].nunique() > 2]
        summary.append({
            "Representation": label,
            "Predictions": len(g),
            "Inside the domain": "%d of %d" % (len(ins), len(g)),
            "Coverage": round(len(ins) / len(g), 4),
            "R2 all": round(r2_all, 4),
            "R2 inside": round(r2_in, 4),
            "R2 outside": round(r2_out, 4) if np.isfinite(r2_out) else "too few",
            "RMSE all": round(rmse_all, 4),
            "RMSE inside": round(rmse_in, 4),
            "RMSE outside": round(rmse_out, 4) if np.isfinite(rmse_out) else "too few",
            "Mean absolute error inside": round(mae_in, 4),
            "Mean absolute error outside": round(mae_out, 4) if np.isfinite(mae_out) else "too few",
            "RMSE ratio outside to inside": (round(rmse_out / rmse_in, 3)
                                             if np.isfinite(rmse_out) else "too few"),
            "Distance against error rank agreement": round(float(np.median(rhos)), 3),
            "Partitions contributing": int(g.repeat.nunique())})
    st = pd.DataFrame(summary)
    st.to_csv(OUT / "ad_summary.csv", index=False)
    print()
    print("APPLICABILITY DOMAIN")
    print(st.to_string(index=False))

    # ------------------------------------------------------- error against distance
    bins = []
    for label, g in rows.groupby("Representation"):
        q = pd.qcut(g["distance over threshold"], 5, labels=False, duplicates="drop")
        for b in sorted(pd.unique(q.dropna())):
            s = g[q == b]
            bins.append({
                "Representation": label, "Quintile": int(b) + 1,
                "Predictions": len(s),
                "Distance over threshold, median": round(float(s["distance over threshold"].median()), 3),
                "Distance over threshold, range": "%.2f to %.2f"
                                                  % (s["distance over threshold"].min(),
                                                     s["distance over threshold"].max()),
                "Mean absolute error": round(float(s["absolute error"].mean()), 4),
                "RMSE": round(float(np.sqrt(mean_squared_error(s.observed, s.predicted))), 4),
                "R2": round(float(r2_score(s.observed, s.predicted)), 4),
                "Share inside the domain": round(float(s.inside.mean()), 3)})
    bt = pd.DataFrame(bins)
    bt.to_csv(OUT / "ad_bins.csv", index=False)
    print()
    print("ERROR AGAINST DISTANCE")
    print(bt.to_string(index=False))

    # -------------------------------------------------------------- by target
    by_target = []
    for (label, tgt), g in rows.groupby(["Representation", "target"]):
        by_target.append({
            "Representation": label, "Target": tgt,
            "Predictions": len(g),
            "Coverage": round(float(g.inside.mean()), 3),
            "Mean absolute error": round(float(g["absolute error"].mean()), 4),
            "RMSE": round(float(np.sqrt(mean_squared_error(g.observed, g.predicted))), 4),
            "Median distance over threshold": round(float(g["distance over threshold"].median()), 3)})
    tg = pd.DataFrame(by_target)
    tg.to_csv(OUT / "ad_by_target.csv", index=False)
    print()
    print("BY TARGET")
    print(tg.to_string(index=False))

    # ------------------------------------------------------------- per compound
    comp = (rows.groupby(["Representation", "compound", "target"])
            .agg(times_held_out=("repeat", "nunique"),
                 mean_absolute_error=("absolute error", "mean"),
                 median_distance=("distance over threshold", "median"),
                 share_inside=("inside", "mean"),
                 observed=("observed", "first"))
            .reset_index()
            .sort_values(["Representation", "median_distance"], ascending=[True, False]))
    comp.to_csv(OUT / "ad_per_compound.csv", index=False)

    const = {}
    for r in summary:
        tag = "md" if r["Representation"].startswith("Simulation") else "padel"
        const["ad_coverage_%s" % tag] = r["Coverage"]
        const["ad_rmse_inside_%s" % tag] = r["RMSE inside"]
        const["ad_rmse_outside_%s" % tag] = r["RMSE outside"]
        const["ad_r2_inside_%s" % tag] = r["R2 inside"]
        const["ad_r2_outside_%s" % tag] = r["R2 outside"]
        const["ad_r2_all_%s" % tag] = r["R2 all"]
        const["ad_rank_agreement_%s" % tag] = r["Distance against error rank agreement"]
        const["ad_predictions_%s" % tag] = r["Predictions"]
    const["ad_neighbours"] = NEIGHBOURS
    const["ad_percentile"] = PERCENTILE
    pd.Series(const).to_csv(OUT / "ad_constants.csv", header=False)
    print()
    for k, v in const.items():
        print("%-32s %s" % (k, v))
    print()
    print("wrote %s" % (OUT / "ad_summary.csv"))


if __name__ == "__main__":
    main()
