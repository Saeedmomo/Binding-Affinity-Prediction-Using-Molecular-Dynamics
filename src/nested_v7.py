"""Fully nested model selection: what a practitioner would actually obtain.

The benchmark reports, for each representation, the held-out performance of the
configuration that scores best across the partitions. That configuration is
chosen with knowledge of every partition's held-out score, so the number it
carries is a property of the grid rather than a prediction of what a new user of
the method would see. Two weaker estimators of the same quantity already appear
in this work: leave one partition out, which chooses on the other partitions'
held-out scores, and the median over the whole grid, which chooses nothing.

This script computes the estimator that removes the selection step entirely.
Within each outer partition the configuration is chosen by the score of the
inner, group-disjoint cross-validation folds of that partition's training rows,
and the chosen configuration is then scored on the held-out rows. Nothing
outside the training partition takes part in the choice, so the resulting
distribution is a fully nested estimate: selection and evaluation are separated
at every level, and the median over partitions estimates the performance of the
entire procedure, grid search included, rather than of one favoured setting.

Nothing is refitted. The inner cross-validated score and the held-out score of
every configuration on every partition were both recorded when the resampling
ran, so the nested estimator is a different reading of the same fits, which also
means it cannot disagree with the published numbers through any difference in
implementation.

Three further quantities are reported because they say how much the nested
estimate can be trusted and what drives the gap.

  The selection penalty is the difference between the optimistic median and the
  nested median. It measures how much of a representation's headline figure is
  owed to having chosen its learner on the test scores.

  The rank agreement between the inner score and the held-out score, taken over
  the configurations, says whether inner cross-validation can identify a good
  configuration at all on a sample this size. A representation whose inner
  ranking is informative loses little by being selected honestly.

  The paired comparison between representations is recomputed on the nested
  values with the same dependence correction used elsewhere, so the central
  claim of the paper can be restated without any selection advantage on either
  side.

Writes to results/v7.

    python nested_v7.py
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
OUT = RES / "v7"

LABEL = {"md_core89": "Simulation-derived", "padel": "PaDEL",
         "mol2desc": "PyDescriptor", "dft": "Quantum-chemical"}


def nb_interval(diff, n_parts, ratio, conf=0.95):
    """Nadeau and Bengio corrected interval, as used throughout this work."""
    x = np.asarray(diff, dtype=float)
    n = len(x)
    factor = 1.0 / n_parts + ratio
    se = float(np.sqrt(factor * x.var(ddof=1)))
    t_crit = float(stats.t.ppf(0.5 + conf / 2, n - 1))
    mean = float(x.mean())
    t_stat = mean / se if se > 0 else np.inf
    p = float(2 * (1 - stats.t.cdf(abs(t_stat), n - 1)))
    return mean, mean - t_crit * se, mean + t_crit * se, t_stat, p


def nested_series(frame, dataset):
    """Held-out score of the configuration the inner folds chose, per partition.

    Ties on the inner score are broken by configuration name so the choice is
    deterministic and independent of row order in the stored file.
    """
    s = frame[frame.dataset == dataset].copy()
    if s.empty:
        return None, None
    s["config"] = s.variant + " " + s.model
    s = s.sort_values(["repeat", "r2_cv", "config"],
                      ascending=[True, False, True])
    pick = s.groupby("repeat", as_index=False).first()
    return pick.set_index("repeat")["r2_test"], pick.set_index("repeat")["config"]


def optimistic(frame, dataset):
    """Median held-out score of the configuration best by median held-out score."""
    s = frame[frame.dataset == dataset].copy()
    if s.empty:
        return None, None, None
    s["config"] = s.variant + " " + s.model
    med = s.groupby("config").r2_test.median()
    best = med.idxmax()
    return float(med.max()), best, s


def lopo_series(frame, dataset):
    """Configuration chosen on the other partitions' held-out scores."""
    s = frame[frame.dataset == dataset].copy()
    s["config"] = s.variant + " " + s.model
    wide = s.pivot_table(index="repeat", columns="config", values="r2_test")
    out = {}
    for rep in wide.index:
        others = wide.drop(index=rep).median()
        out[rep] = float(wide.loc[rep, others.idxmax()])
    return pd.Series(out)


def agreement(frame, dataset):
    """Rank agreement between the inner score and the held-out score.

    Computed per partition over the configurations and summarised by the median,
    so it describes the choice a practitioner faces on one partition rather than
    an average over a pooled cloud of points.
    """
    s = frame[frame.dataset == dataset].copy()
    s["config"] = s.variant + " " + s.model
    rhos = []
    for _, g in s.groupby("repeat"):
        if g.r2_cv.nunique() > 2 and g.r2_test.nunique() > 2:
            rhos.append(float(stats.spearmanr(g.r2_cv, g.r2_test).statistic))
    return float(np.median(rhos)), len(rhos)


def describe(frame, dataset, n_parts, rows):
    nest, cfg = nested_series(frame, dataset)
    if nest is None:
        return None
    opt, best, s = optimistic(frame, dataset)
    lopo = lopo_series(frame, dataset)
    rho, _ = agreement(frame, dataset)
    s = s if s is not None else frame
    grid_median = float(s.groupby(s.variant + " " + s.model)
                        .r2_test.median().median())
    counts = cfg.value_counts()
    rows.append({
        "Representation": LABEL.get(dataset, dataset),
        "Partitions": n_parts,
        "Configurations": int(s.groupby([s.variant, s.model]).ngroups),
        "Optimistic median": round(opt, 4),
        "Configuration chosen on all partitions": best,
        "Leave one partition out median": round(float(lopo.median()), 4),
        "Fully nested median": round(float(nest.median()), 4),
        "Fully nested mean": round(float(nest.mean()), 4),
        "Fully nested interquartile range":
            "%.3f to %.3f" % (nest.quantile(0.25), nest.quantile(0.75)),
        "Selection penalty": round(opt - float(nest.median()), 4),
        "Distinct configurations chosen": int(cfg.nunique()),
        "Most frequent nested choice": "%s on %d of %d"
                                       % (counts.index[0], counts.iloc[0], len(cfg)),
        "Inner against held-out rank agreement": round(rho, 3),
        "Median over the whole grid": round(grid_median, 4)})
    return nest


def main():
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                  errors="replace")
    OUT.mkdir(parents=True, exist_ok=True)

    thirty = pd.read_csv(RES / "p30" / "robust_main30.csv")
    ten = pd.read_csv(RES / "robust_fast.csv")
    extra = RES / "robust_mol2desc.csv"
    if extra.exists():
        e = pd.read_csv(extra)
        if "r2_cv" in e.columns:
            ten = pd.concat([ten, e], ignore_index=True, sort=False)

    rows, series30, series10 = [], {}, {}
    print("FULLY NESTED SELECTION")
    print()
    for ds in ("md_core89", "padel"):
        series30[ds] = describe(thirty, ds, 30, rows)
    for ds in ("md_core89", "padel", "mol2desc", "dft"):
        out = describe(ten, ds, 10, rows)
        if out is not None:
            series10[ds] = out

    table = pd.DataFrame(rows).sort_values(["Partitions", "Fully nested median"],
                                           ascending=[False, False])
    table.to_csv(OUT / "nested_selection.csv", index=False)
    print(table.to_string(index=False))
    print()

    # ------------------------------------------------- paired, nested, corrected
    paired = []
    for n_parts, series, frame in ((30, series30, thirty), (10, series10, ten)):
        ratio = float((frame["n_test"] / frame["n_train"]).median())
        keys = [k for k in ("md_core89", "padel", "mol2desc", "dft")
                if series.get(k) is not None]
        for b in keys[1:]:
            a = "md_core89"
            sa, sb = series[a], series[b]
            common = sa.index.intersection(sb.index)
            d = (sa.loc[common] - sb.loc[common]).to_numpy()
            mean, lo, hi, t, p = nb_interval(d, len(d), ratio)
            w = float(stats.wilcoxon(sa.loc[common], sb.loc[common]).pvalue)
            paired.append({
                "Representation A": LABEL[a], "Representation B": LABEL[b],
                "Partitions": len(d),
                "Partitions where A wins": "%d of %d" % (int((d > 0).sum()), len(d)),
                "Median paired difference": round(float(np.median(d)), 3),
                "Mean paired difference": round(mean, 3),
                "Corrected interval": "%.3f to %.3f" % (lo, hi),
                "Wilcoxon p": round(w, 6),
                "Corrected t": round(t, 3),
                "Corrected p": round(p, 4)})
    pt = pd.DataFrame(paired)
    pt.to_csv(OUT / "nested_paired.csv", index=False)
    print("PAIRED ON THE NESTED VALUES")
    print(pt.to_string(index=False))
    print()

    # ------------------------------------------------------------- robustness
    # Three things could make a nested verdict an artefact rather than a result:
    # a tie on the inner score resolved in a flattering direction, one unusual
    # partition carrying the whole comparison, or the choice landing on one of
    # the catastrophic fits that the grid is known to contain. Each is checked.
    checks = {}
    ratio = float((thirty["n_test"] / thirty["n_train"]).median())
    picks = {}
    for ds in ("md_core89", "padel"):
        s = thirty[thirty.dataset == ds].copy()
        s["config"] = s.variant + " " + s.model
        worst, best_rows = {}, {}
        for rep, g in s.groupby("repeat"):
            tied = g[g.r2_cv == g.r2_cv.max()]
            worst[rep] = float(tied.r2_test.min())      # least flattering tie
            best_rows[rep] = g.sort_values(["r2_cv", "config"],
                                           ascending=[False, True]).iloc[0]
        picks[ds] = pd.DataFrame(best_rows).T
        checks["worst_tie_median_%s" % ds] = round(float(pd.Series(worst).median()), 4)
        checks["worst_nested_pick_%s" % ds] = round(
            float(picks[ds].r2_test.astype(float).min()), 4)
    d30 = (series30["md_core89"] - series30["padel"]).to_numpy()
    jack = [nb_interval(np.delete(d30, i), 29, ratio)[4] for i in range(len(d30))]
    checks["jackknife_p_min"] = round(float(min(jack)), 4)
    checks["jackknife_p_max"] = round(float(max(jack)), 4)
    checks["jackknife_partitions_losing_significance"] = \
        int(sum(1 for p in jack if p >= 0.05))
    cat = thirty[thirty.r2_test < -10]
    checks["catastrophic_fits"] = "%d of %d" % (len(cat), len(thirty))
    checks["catastrophic_fits_representations"] = \
        ", ".join(sorted({LABEL.get(x, x) for x in cat.dataset.unique()})) or "none"
    checks["catastrophic_fits_learners"] = \
        ", ".join(sorted({"%s %s" % (r.variant, r.model) for r in cat.itertuples()}))
    checks["nested_picks_that_are_catastrophic"] = int(sum(
        (picks[ds].r2_test.astype(float) < -10).sum() for ds in picks))
    pd.Series(checks).to_csv(OUT / "nested_robustness.csv", header=False)
    print("ROBUSTNESS")
    for k, v in checks.items():
        print("  %-44s %s" % (k, v))
    print()

    # ------------------------------------------------------------------ constants
    const = {}
    for ds in ("md_core89", "padel"):
        row = table[(table.Representation == LABEL[ds]) &
                    (table.Partitions == 30)].iloc[0]
        tag = "md" if ds == "md_core89" else "padel"
        const["nested_median_%s_thirty" % tag] = row["Fully nested median"]
        const["optimistic_median_%s_thirty" % tag] = row["Optimistic median"]
        const["selection_penalty_%s_thirty" % tag] = row["Selection penalty"]
        const["rank_agreement_%s_thirty" % tag] = \
            row["Inner against held-out rank agreement"]
        const["distinct_choices_%s_thirty" % tag] = row["Distinct configurations chosen"]
    r30 = pt[pt.Partitions == 30]
    if not r30.empty:
        const["nested_gap_thirty"] = r30.iloc[0]["Mean paired difference"]
        const["nested_interval_thirty"] = r30.iloc[0]["Corrected interval"]
        const["nested_corrected_p_thirty"] = r30.iloc[0]["Corrected p"]
        const["nested_corrected_t_thirty"] = r30.iloc[0]["Corrected t"]
        const["nested_wins_thirty"] = r30.iloc[0]["Partitions where A wins"]
    pd.Series(const).to_csv(OUT / "nested_constants.csv", header=False)
    for k, v in const.items():
        print("%-38s %s" % (k, v))
    print()
    print("wrote %s" % (OUT / "nested_selection.csv"))


if __name__ == "__main__":
    main()
