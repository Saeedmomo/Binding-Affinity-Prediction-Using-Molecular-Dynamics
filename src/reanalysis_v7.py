"""Inference at thirty outer partitions for the simulation-derived set and PaDEL.

V6 reported the central comparison on ten structure-disjoint partitions. This
script repeats every partition-based calculation on thirty, and reports the ten
and thirty partition answers side by side so that the effect of the extra
partitions is visible rather than asserted.

Three properties of the design make the extension a clean experiment.

  The partitions are nested. robust.outer_splits seeds the ith partition with
  random_state 1000 + i, so partitions 0 to 9 of the thirty-partition run are the
  same ten partitions V6 used. The script asserts this rather than trusting it,
  which turns the extension into twenty fresh partitions added to the existing ten
  instead of a different experiment that happens to use a larger number.

  The dependence correction does not reward resampling. The Nadeau and Bengio
  standard error is s times the square root of one over the number of partitions
  plus the ratio of held-out to training rows. The second term does not fall as
  partitions are added, because the extra partitions reuse the same 122 rows. At a
  ratio of about 0.319 the factor moves from 0.419 at ten partitions to 0.352 at
  thirty, so the standard error falls by about eight per cent, not by the square
  root of three. What thirty partitions buy is a better estimate of the mean and
  of the variance, and twenty nine degrees of freedom in place of nine, rather
  than a third of the former interval. The uncorrected signed-rank test, which
  treats the partitions as independent, gains much more, and the corrected
  statistic still governs every claim.

  Selection remains outside the scored partition. Configurations are chosen
  leave-one-partition-out, now on twenty nine partitions rather than nine.

Comparisons involving PyDescriptor and the quantum-chemical set stay at ten
partitions, because those two representations were not re-run; they are reported
from the common first ten partitions so that every pair is matched.

    python reanalysis_v7.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
OUT = RES / "v7"
P30 = RES / "p30"

ORDER = ["md_core89", "padel", "mol2desc", "dft"]
WIDE = ["md_core89", "padel"]                      # re-run at thirty partitions
LABEL = {"md_core89": "Simulation-derived", "padel": "PaDEL",
         "mol2desc": "PyDescriptor", "dft": "Quantum-chemical"}
MODEL = {"nusvr": "Nu-support vector regression", "svr": "support vector regression",
         "ridge": "ridge regression", "enet": "elastic net",
         "knn": "k nearest neighbours", "pls": "partial least squares",
         "rf": "random forest", "et": "extremely randomised trees",
         "gbr": "gradient boosting", "hgb": "histogram gradient boosting",
         "xgb": "XGBoost", "lgbm": "LightGBM"}
BLOCK_LABEL = {"md272_correct": "Full corrected set (272)",
               "md_core89": "Simulation-derived core (89)",
               "md_compact56": "Compact trajectory subset (56)",
               "md_core89_maccs": "Core plus recomputed MACCS (256)",
               "maccs_correct": "MACCS keys alone (167)",
               "alphafold16": "Protein confidence alone (16)",
               "target_indicator": "Protein identity alone (4)"}
MARGIN = 0.05
KEYS = ["dataset", "variant", "model", "repeat"]


# ------------------------------------------------------------------ ingestion
def _read(paths):
    parts = [pd.read_csv(p) for p in paths if p.exists()]
    if not parts:
        sys.exit("missing input: %s" % [str(p) for p in paths])
    d = pd.concat(parts, ignore_index=True)
    return d.drop_duplicates(subset=KEYS, keep="first").reset_index(drop=True)


def load_ten():
    """The ten-partition grouped resampling behind V5c and V6."""
    return _read(sorted(p for p in (RES / "grouped").glob("robust_*.csv")
                        if p.name not in ("robust_summary.csv", "robust_tests.csv")))


def load_thirty():
    return _read([P30 / "robust_main30.csv"])


def load_ablation(thirty=False):
    if thirty:
        return _read([P30 / "ablation30.csv"])
    return _read([RES / "ablation" / "ablation.csv",
                  RES / "ablation" / "target_baseline.csv",
                  RES / "ablation" / "compact56.csv"])


def verify_nested(ten, thirty, what):
    """The first ten partitions of the new run must reproduce the old run exactly.

    Both runs build their outer partitions from GroupShuffleSplit seeded with
    random_state 1000 + i, so this is an identity and not an approximation. If it
    fails, the two runs are not measuring the same thing and nothing below is
    comparable.
    """
    a = ten[ten.dataset.isin(thirty.dataset.unique()) & (ten.repeat < 10)]
    b = thirty[thirty.repeat < 10]
    m = a.merge(b, on=KEYS, suffixes=("_ten", "_thirty"))
    if len(m) != len(a):
        sys.exit("%s: %d of %d rows of the ten-partition run have no counterpart"
                 % (what, len(a) - len(m), len(a)))
    gap = (m["r2_test_ten"] - m["r2_test_thirty"]).abs().max()
    same_rows = bool((m["n_test_ten"] == m["n_test_thirty"]).all())
    print("  %s: %d rows matched, largest held-out difference %.2e, "
          "split sizes identical: %s" % (what, len(m), gap, same_rows))
    if gap > 1e-9 or not same_rows:
        sys.exit("%s: the first ten partitions do not reproduce; "
                 "largest difference %.3e" % (what, gap))
    return gap


# ------------------------------------------------------- dependence correction
def nb_ratio(frame):
    return float((frame["n_test"] / frame["n_train"]).median())


def nb_interval(diff, n_parts, ratio, conf=0.95):
    x = np.asarray(diff, dtype=float)
    n = len(x)
    factor = 1.0 / n_parts + ratio
    se = float(np.sqrt(factor * x.var(ddof=1)))
    t_crit = float(stats.t.ppf(0.5 + conf / 2, n - 1))
    mean = float(x.mean())
    t_stat = mean / se if se > 0 else np.inf
    p = float(2 * (1 - stats.t.cdf(abs(t_stat), n - 1)))
    return mean, mean - t_crit * se, mean + t_crit * se, t_stat, p


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    run, adj = 0.0, np.empty(len(p))
    for rank, idx in enumerate(order):
        run = max(run, (len(p) - rank) * p[idx])
        adj[idx] = min(1.0, run)
    return adj


# ------------------------------------------------------------- LOPO selection
def lopo_series(frame, ds):
    w = frame[frame.dataset == ds].pivot_table(
        index="repeat", columns=["variant", "model"], values="r2_test")
    picks, scores = [], []
    for i in w.index:
        cfg = w.drop(index=i).median().idxmax()
        picks.append(cfg)
        scores.append(float(w.loc[i, cfg]))
    s = pd.Series(scores, index=w.index).sort_index()
    counts = pd.Series(picks).value_counts()
    top = int(counts.iloc[0])
    # Two configurations can be chosen equally often. Naming one of them as the
    # modal choice would hide the tie, so the tie is reported as a tie.
    tied = [k for k, v in counts.items() if v == top]
    return s, {"modal_variant": tied[0][0], "modal_model": tied[0][1],
               "modal_share": top, "n_distinct": int(len(counts)),
               "n_tied": len(tied),
               "tied": [(a, b) for a, b in tied],
               "n_partitions": int(len(s)),
               "reported_best": float(w.median().max()),
               "lopo_median": float(s.median())}


def paired_table(frame, pairs, ratio, n_parts):
    series, meta = {}, {}
    for ds in {x for pair in pairs for x in pair}:
        series[ds], meta[ds] = lopo_series(frame, ds)
    rows, raw_w, raw_nb = [], [], []
    for a, b in pairs:
        sa, sb = series[a], series[b]
        common = sa.index.intersection(sb.index)
        d = (sa.loc[common] - sb.loc[common]).to_numpy()
        pw = float(stats.wilcoxon(sa.loc[common], sb.loc[common]).pvalue)
        mean, lo, hi, t, pnb = nb_interval(d, len(d), ratio)
        raw_w.append(pw)
        raw_nb.append(pnb)
        rows.append({
            "Representation A": LABEL[a], "Representation B": LABEL[b],
            "Partitions": len(d),
            "Partitions where A wins": f"{int((d > 0).sum())} of {len(d)}",
            "Median paired difference": round(float(np.median(d)), 3),
            "Mean paired difference": round(mean, 3),
            "Corrected interval": f"{lo:.3f} to {hi:.3f}",
            "Wilcoxon p": float("%.4g" % pw),   # kept to four significant
            # figures rather than four decimal places, because the
            # thirty-partition value is of the order of ten to the minus
            # seven and rounds to zero on a decimal scale
            "Corrected t": round(t, 3),
            "Corrected p": round(pnb, 4)})
    for r, hw, hn in zip(rows, holm(raw_w), holm(raw_nb)):
        r["Wilcoxon p after Holm"] = float("%.4g" % float(hw))
        r["Corrected p after Holm"] = round(float(hn), 4)
    return pd.DataFrame(rows), meta


def configuration_grid(frame, datasets):
    piv = frame.pivot_table(index=["variant", "model"], columns="dataset",
                            values="r2_test", aggfunc="median").dropna()
    rows = [{"Representation": LABEL[ds],
             "Configurations": len(piv),
             "Worst configuration": round(float(piv[ds].min()), 4),
             "Median configuration": round(float(piv[ds].median()), 4),
             "Best configuration": round(float(piv[ds].max()), 4)}
            for ds in datasets]
    first = int(sum(r[list(datasets)].idxmax() == datasets[0]
                    for _, r in piv.iterrows()))
    return pd.DataFrame(rows), {"n_configurations": len(piv), "first": first,
                                "worst": float(piv[datasets[0]].min()),
                                "median": float(piv[datasets[0]].median()),
                                "best_other": {LABEL[d]: float(piv[d].max())
                                               for d in datasets[1:]}}


# ------------------------------------------------------- equivalence, corrected
def equivalence(abl, ratio, margin=MARGIN):
    best = (abl.groupby(["dataset", "variant", "model"])["r2_test"].median()
            .reset_index().sort_values("r2_test", ascending=False)
            .groupby("dataset").head(1).set_index("dataset"))

    def series(key):
        b = best.loc[key]
        return (abl[(abl.dataset == key) & (abl.variant == b["variant"]) &
                    (abl.model == b["model"])]
                .set_index("repeat")["r2_test"].sort_index())

    pairs = [("md_core89", "md272_correct"),
             ("md_core89_maccs", "md_core89"),
             ("md_compact56", "md_core89"),
             ("md_compact56", "target_indicator"),
             ("md_core89", "target_indicator"),
             ("maccs_correct", "target_indicator")]
    rows = []
    for a, b in pairs:
        if a not in best.index or b not in best.index:
            continue
        sa, sb = series(a), series(b)
        common = sa.index.intersection(sb.index)
        d = (sa.loc[common] - sb.loc[common]).to_numpy()
        mean, lo, hi, t, p = nb_interval(d, len(d), ratio)
        med = float(np.median(d))
        if lo > 0:
            verdict = "improvement supported by the data"
        elif hi < -margin:
            verdict = "meaningful loss of predictive information"
        elif hi < 0:
            verdict = "decrease supported by the data, size below the margin"
        elif lo > -margin and hi < margin:
            verdict = "equivalent within the margin of practical interest"
        elif abs(mean) < margin:
            verdict = ("consistent with equivalence, but not established at this "
                       "sample size")
        elif mean > 0:
            verdict = "numerically higher, without statistical support"
        else:
            verdict = "numerically lower, without statistical support"
        rows.append({
            "Representation A": BLOCK_LABEL[a], "Representation B": BLOCK_LABEL[b],
            "Partitions": len(d),
            "Mean paired difference": round(mean, 4),
            "Median paired difference": round(med, 4),
            "Corrected interval": f"{lo:.3f} to {hi:.3f}",
            "Partitions where the first is higher":
                f"{int((d > 0).sum())} of {len(d)}",
            "Corrected p": round(p, 4),
            "Verdict": verdict})
    return pd.DataFrame(rows), best


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ten, thirty = load_ten(), load_thirty()
    abl10, abl30 = load_ablation(False), load_ablation(True)

    print("NESTING CHECK")
    verify_nested(ten, thirty, "resampling")
    # The ablation may still be running; only the blocks it has finished are
    # checked, and the thirty-partition equivalence waits until all seven exist.
    # A block counts as done only when every configuration has all thirty
    # partitions; a block still being written passes a repeat count on its own.
    ncfg = abl10.groupby("dataset").apply(
        lambda g: g.groupby(["variant", "model"]).ngroups).max()
    blocks_done = sorted(
        k for k, g in abl30.groupby("dataset")
        if g.repeat.nunique() == 30
        and g.groupby(["variant", "model"]).ngroups == ncfg)
    abl30_ready = set(blocks_done) == set(BLOCK_LABEL)
    if len(abl30):
        verify_nested(abl10[abl10.dataset.isin(blocks_done)],
                      abl30[abl30.dataset.isin(blocks_done)], "ablation")
    print("  ablation blocks complete at thirty partitions: %d of %d %s"
          % (len(blocks_done), len(BLOCK_LABEL),
             "" if abl30_ready else "(equivalence at thirty deferred)"))
    n30 = int(thirty.repeat.nunique())
    if n30 != 30:
        sys.exit("the extended run holds %d partitions, not 30" % n30)
    print()

    r10, r30 = nb_ratio(ten), nb_ratio(thirty)
    print("DEPENDENCE RATIO  ten %.4f   thirty %.4f" % (r10, r30))
    print("NB variance factor  ten %.4f   thirty %.4f   "
          "standard error ratio %.3f"
          % (1 / 10 + r10, 1 / 30 + r30,
             np.sqrt((1 / 30 + r30) / (1 / 10 + r10))))
    print()

    # The comparison the extension targets, on ten partitions and on thirty.
    md_pad = [("md_core89", "padel")]
    a10, m10 = paired_table(ten, md_pad, r10, 10)
    a30, m30 = paired_table(thirty, md_pad, r30, 30)
    central = pd.concat([a10.assign(Partitions=10), a30.assign(Partitions=30)],
                        ignore_index=True)

    # Every pair, matched on the ten partitions all four representations share.
    allpairs = [(a, b) for i, a in enumerate(ORDER) for b in ORDER[i + 1:]]
    full10, _ = paired_table(ten, allpairs, r10, 10)

    # The twenty partitions that are new, on their own: the replication test.
    sa, _ = lopo_series(thirty, "md_core89")
    sb, _ = lopo_series(thirty, "padel")
    fresh = (sa - sb).loc[10:]
    fresh_rec = {"fresh_partitions": int(len(fresh)),
                 "fresh_wins": int((fresh > 0).sum()),
                 "fresh_median": float(fresh.median()),
                 "fresh_mean": float(fresh.mean()),
                 "fresh_md_median": float(sa.loc[10:].median()),
                 "fresh_padel_median": float(sb.loc[10:].median()),
                 # the first ten of the SAME thirty-partition series, so that the
                 # replication compares like with like rather than across two
                 # different selection procedures
                 "first_ten_median_same_series": float((sa - sb).loc[:9].median())}
    print("REPLICATION on the twenty new partitions: simulation-derived ahead on "
          "%d of %d, median advantage %+.4f (original ten: %+.4f)"
          % (fresh_rec["fresh_wins"], fresh_rec["fresh_partitions"],
             fresh_rec["fresh_median"], float((sa - sb).loc[:9].median())))
    print()

    g10, d10 = configuration_grid(ten, ["md_core89", "padel"])
    g30, d30 = configuration_grid(thirty, ["md_core89", "padel"])
    grid = pd.concat([g10.assign(Partitions=10), g30.assign(Partitions=30)],
                     ignore_index=True)

    sel = pd.DataFrame([
        {"Representation": LABEL[ds], "Partitions": meta[ds]["n_partitions"],
         "Best configuration on all partitions": round(meta[ds]["reported_best"], 4),
         "Leave one partition out median": round(meta[ds]["lopo_median"], 4),
         "Optimism": round(meta[ds]["reported_best"] - meta[ds]["lopo_median"], 4),
         "Configuration chosen most often":
             (" and ".join(f"{MODEL[m]} ({v})" for v, m in meta[ds]["tied"])
              + (", tied" if meta[ds]["n_tied"] > 1 else "")),
         "Partitions choosing it":
             (f"{meta[ds]['modal_share']} of {meta[ds]['n_partitions']} each"
              if meta[ds]["n_tied"] > 1
              else f"{meta[ds]['modal_share']} of {meta[ds]['n_partitions']}"),
         "Distinct configurations chosen": meta[ds]["n_distinct"]}
        for meta in (m10, m30) for ds in WIDE])

    eq10, _ = equivalence(abl10, r10)
    if abl30_ready:
        eq30, _ = equivalence(abl30, r30)
        equiv = pd.concat([eq10.assign(Partitions=10), eq30.assign(Partitions=30)],
                          ignore_index=True)
    else:
        equiv = eq10.assign(Partitions=10)

    central.to_csv(OUT / "central_md_vs_padel.csv", index=False)
    full10.to_csv(OUT / "central_paired_ten.csv", index=False)
    grid.to_csv(OUT / "configuration_grid.csv", index=False)
    sel.to_csv(OUT / "selection_optimism.csv", index=False)
    equiv.to_csv(OUT / "equivalence_corrected.csv", index=False)
    pd.Series({**fresh_rec, "n_partitions_wide": 30, "n_partitions_all": 10,
               "nb_ratio_ten": r10, "nb_ratio_thirty": r30,
               "nb_factor_ten": 1 / 10 + r10, "nb_factor_thirty": 1 / 30 + r30,
               "md_first_of_configurations_thirty": d30["first"],
               "n_configurations": d30["n_configurations"],
               "md_worst_configuration_thirty": d30["worst"],
               "md_median_configuration_thirty": d30["median"],
               "margin": MARGIN}).to_csv(OUT / "constants.csv", header=False)

    for title, frame in (
            ("SELECTION OPTIMISM", sel),
            ("SIMULATION-DERIVED AGAINST PaDEL, ten partitions then thirty", central),
            ("CONFIGURATION GRID", grid),
            ("EVERY PAIR, the ten partitions all four representations share", full10),
            ("EQUIVALENCE, dependence adjusted", equiv)):
        print("=" * 78)
        print(title)
        print(frame.to_string(index=False))
        print()
    print("simulation-derived ranks first at %d of %d configurations at thirty "
          "partitions; worst %.4f, median %.4f, best PaDEL %.4f"
          % (d30["first"], d30["n_configurations"], d30["worst"], d30["median"],
             d30["best_other"]["PaDEL"]))
    print("\nwrote 6 files to %s" % OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
