"""Revision: Supplementary analysis (Unweighted Contact-Count Sensitivity) & Supplementary analysis Target-bias (Protein-Identity Bias Ablations).

Exact fold-cached engine: computes SimpleImputer -> VarianceGate -> StandardScaler (-> SafePCA)
ONCE per inner CV fold and ONCE per outer split rather than repeating identical preprocessing
thousands of times across hyperparameter grids. Verifies machine-precision identity against
stored ablation30.csv before running new datasets.
"""
from __future__ import annotations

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
import shap
from joblib import Parallel, delayed
from scipy import stats
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, ParameterGrid
from sklearn.preprocessing import StandardScaler

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
OUT = REPO_ROOT / "results" / "supplementary"
BENCH = REPO_ROOT / "results" / "benchmark"

sys.path.insert(0, str(SRC_DIR))
import ablation  # noqa: E402
import datasets  # noqa: E402
from robust import PCA_COMPONENTS, SEED, inner_cv, leak_rows, outer_splits  # noqa: E402
from sweep import MODELS, VARIANTS, make_pipeline, model_spec  # noqa: E402
from sweep_support import SafePCA, VarianceGate  # noqa: E402

REPEATS = 30
HYDROPHOBIC = ("ALA", "VAL", "ILE", "LEU", "MET", "PHE", "TRP", "TYR")
CHARGED = ("ARG", "LYS", "ASP", "GLU")
RESIDUES_12 = HYDROPHOBIC + CHARGED
STABILITY = ("PL RMSD", "PL RMSF", "L RMSD", "L RMSF")
MOTION = ("Explained-variance-ratio-pc1", "Explained-variance-ratio-pc2",
          "Explained-variance-ratio-pc3")
GLOBAL_ENERGY = ("Total energy", "Potential energy", "Kinetic energy",
                 "Coulombic energy", "Excluded volume interactions",
                 "Energy with forces", "SS charges_atoms")
SURFACE = ("SASA",)


def nb_interval(diff, n_parts, ratio, conf=0.95):
    x = np.asarray(diff, dtype=float)
    n = len(x)
    factor = 1.0 / n_parts + ratio
    se = float(np.sqrt(factor * x.var(ddof=1)))
    t_crit = float(stats.t.ppf(0.5 + conf / 2, n - 1))
    mean = float(x.mean())
    if se == 0.0:
        return mean, mean, mean, (0.0 if mean == 0 else np.inf), (1.0 if mean == 0 else 0.0)
    t_stat = mean / se
    p = float(2 * (1 - stats.t.cdf(abs(t_stat), n - 1)))
    return mean, mean - t_crit * se, mean + t_crit * se, t_stat, p


def eta_squared(values, labels):
    v = np.asarray(values, dtype=float)
    total = ((v - v.mean()) ** 2).sum()
    if total <= 0:
        return 0.0
    between = 0.0
    for lab in pd.unique(labels):
        g = v[np.asarray(labels) == lab]
        between += len(g) * (g.mean() - v.mean()) ** 2
    return float(between / total)


def _prep_raw(Xtr_df, Xte_df):
    imp = SimpleImputer(strategy="median")
    vg = VarianceGate()
    sc = StandardScaler()
    Ztr = sc.fit_transform(vg.fit_transform(imp.fit_transform(Xtr_df)))
    Zte = sc.transform(vg.transform(imp.transform(Xte_df)))
    return Ztr, Zte


def _fit_repeat_all_24(name: str, rep: int, tr, te, Xtr_df: pd.DataFrame, Xte_df: pd.DataFrame,
                       ytr_arr: np.ndarray, yte_arr: np.ndarray, g_tr: np.ndarray,
                       pca_grid_vals=PCA_COMPONENTS) -> list[dict]:
    """Fit all 24 (variant x model) configs for one outer repeat using exact fold-cached preprocessing."""
    warnings.filterwarnings("ignore")
    folds = inner_cv("group", g_tr)
    n_leak = leak_rows(g_tr, folds)
    n_feat = int(Xtr_df.shape[1])

    # Pre-compute raw scaled arrays for every inner fold and outer split ONCE
    outer_raw_tr, outer_raw_te = _prep_raw(Xtr_df, Xte_df)
    fold_raw = []
    for itr, iva in folds:
        Ztr, Zva = _prep_raw(Xtr_df.iloc[itr], Xtr_df.iloc[iva])
        fold_raw.append((Ztr, Zva, ytr_arr[itr], ytr_arr[iva]))

    # Pre-compute PCA projections for every requested n_components ONCE per fold & outer split
    comps_list = sorted({min(c, len(tr) - 1, n_feat) for c in pca_grid_vals})
    fold_pca = {}
    outer_pca = {}
    for k in comps_list:
        p_out = SafePCA(k, SEED)
        outer_pca[k] = (p_out.fit_transform(outer_raw_tr), p_out.transform(outer_raw_te))
        fp = []
        for Ztr, Zva, yitr, yiva in fold_raw:
            pk = SafePCA(k, SEED)
            fp.append((pk.fit_transform(Ztr), pk.transform(Zva), yitr, yiva))
        fold_pca[k] = fp

    rows = []
    for variant in VARIANTS:
        for model in MODELS:
            t0 = time.perf_counter()
            spec = model_spec(model)
            raw_grid = dict(spec.grid)
            if "n_components" in raw_grid:
                width = min(n_feat, len(tr) - 1)
                raw_grid["n_components"] = sorted({min(c, width) for c in raw_grid["n_components"]})

            best_score = -np.inf
            best_params = None
            best_k = None

            if variant == "raw":
                for params in ParameterGrid(raw_grid):
                    scores = []
                    for Ztr, Zva, yitr, yiva in fold_raw:
                        est = clone(spec.estimator).set_params(**params)
                        est.fit(Ztr, yitr)
                        scores.append(float(r2_score(yiva, np.asarray(est.predict(Zva)).reshape(-1))))
                    sc = float(np.mean(scores))
                    if sc > best_score:
                        best_score = sc
                        best_params = params
                est = clone(spec.estimator).set_params(**best_params)
                est.fit(outer_raw_tr, ytr_arr)
                pred = np.asarray(est.predict(outer_raw_te)).reshape(-1)
                best_dict = dict(best_params)
            else:
                for k in comps_list:
                    fp = fold_pca[k]
                    for params in ParameterGrid(raw_grid):
                        p_use = dict(params)
                        if "n_components" in p_use:
                            p_use["n_components"] = min(p_use["n_components"], fp[0][0].shape[1])
                        scores = []
                        for Ztr, Zva, yitr, yiva in fp:
                            est = clone(spec.estimator).set_params(**p_use)
                            est.fit(Ztr, yitr)
                            scores.append(float(r2_score(yiva, np.asarray(est.predict(Zva)).reshape(-1))))
                        sc = float(np.mean(scores))
                        if sc > best_score:
                            best_score = sc
                            best_params = p_use
                            best_k = k
                Ztr_o, Zte_o = outer_pca[best_k]
                p_fin = dict(best_params)
                if "n_components" in p_fin:
                    p_fin["n_components"] = min(p_fin["n_components"], Ztr_o.shape[1])
                est = clone(spec.estimator).set_params(**p_fin)
                est.fit(Ztr_o, ytr_arr)
                pred = np.asarray(est.predict(Zte_o)).reshape(-1)
                best_dict = dict(p_fin)
                best_dict["n_components"] = best_k if "n_components" not in raw_grid else best_dict["n_components"]
                best_dict["pca_n_components"] = best_k

            rows.append(dict(
                dataset=name,
                variant=variant,
                model=model,
                repeat=rep,
                inner="group",
                inner_leak_rows=n_leak,
                n_features=n_feat,
                n_train=len(tr),
                n_test=len(te),
                r2_cv=float(best_score),
                r2_test=float(r2_score(yte_arr, pred)),
                rmse_test=float(np.sqrt(mean_squared_error(yte_arr, pred))),
                mae_test=float(mean_absolute_error(yte_arr, pred)),
                seconds=time.perf_counter() - t0,
                best=json.dumps(
                    {k: (v.item() if isinstance(v, np.generic) else v) for k, v in best_dict.items()},
                    sort_keys=True,
                ),
            ))
    return rows


def nested_pick(frame: pd.DataFrame, dataset: str) -> pd.DataFrame:
    s = frame[frame.dataset == dataset].copy()
    s["config"] = s.variant + " " + s.model
    s = s.sort_values(["repeat", "r2_cv", "config"], ascending=[True, False, True])
    return s.groupby("repeat", as_index=False).first().set_index("repeat").sort_index()


def run_dataset_30(name: str, X: pd.DataFrame, y: pd.Series, groups: np.ndarray,
                   n_jobs: int = 20, splits=None, col_selector=None) -> pd.DataFrame:
    cache_dir = OUT / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{name}.csv"
    if cache_path.exists():
        df = pd.read_csv(cache_path)
        if len(df) == REPEATS * len(VARIANTS) * len(MODELS):
            nest = nested_pick(df, name)
            print(f"  [CACHED] {name:26s} | nested_med_R2={nest['r2_test'].median():.4f} | "
                  f"nested_med_RMSE={nest['rmse_test'].median():.4f}", flush=True)
            return df

    if splits is None:
        splits = outer_splits(groups, REPEATS)
    t_ds = time.perf_counter()
    y_arr = y.to_numpy(dtype=float)

    tasks = []
    for rep, (tr, te) in enumerate(splits):
        if col_selector is not None:
            keep = col_selector(X.iloc[tr], tr)
            Xtr, Xte = X.iloc[tr][keep], X.iloc[te][keep]
        else:
            Xtr, Xte = X.iloc[tr], X.iloc[te]
        tasks.append((rep, tr, te, Xtr, Xte, y_arr[tr], y_arr[te], groups[tr]))

    nested_lists = Parallel(n_jobs=min(n_jobs, REPEATS), backend="loky")(
        delayed(_fit_repeat_all_24)(name, rep, tr, te, Xtr, Xte, ytr, yte, g_tr)
        for (rep, tr, te, Xtr, Xte, ytr, yte, g_tr) in tasks
    )
    rows = [r for sub in nested_lists for r in sub]
    df = pd.DataFrame(rows)
    df.to_csv(cache_path, index=False)
    nest = nested_pick(df, name)
    print(f"  [DONE]   {name:26s} | n_feat={df['n_features'].median():.0f} | "
          f"nested_med_R2={nest['r2_test'].median():.4f} | nested_med_RMSE={nest['rmse_test'].median():.4f} "
          f"| {time.perf_counter()-t_ds:.1f}s", flush=True)
    return df


def paired_nested(df_a: pd.DataFrame, name_a: str, df_b: pd.DataFrame, name_b: str, ratio: float) -> dict:
    pa = nested_pick(df_a, name_a)
    pb = nested_pick(df_b, name_b)
    common = pa.index.intersection(pb.index)
    da = pa.loc[common, "r2_test"].to_numpy()
    db = pb.loc[common, "r2_test"].to_numpy()
    d = da - db
    mean, lo, hi, t, pnb = nb_interval(d, len(d), ratio)
    try:
        pw = float(stats.wilcoxon(da, db).pvalue) if np.any(np.abs(d) > 1e-12) else 1.0
    except ValueError:
        pw = 1.0
    return {
        "Representation A": name_a,
        "Representation B": name_b,
        "Partitions": len(d),
        "A nested median R2": round(float(np.median(da)), 4),
        "B nested median R2": round(float(np.median(db)), 4),
        "A nested median RMSE": round(float(pa.loc[common, "rmse_test"].median()), 4),
        "B nested median RMSE": round(float(pb.loc[common, "rmse_test"].median()), 4),
        "A wins": f"{int((d > 1e-12).sum())} of {len(d)}",
        "Median paired diff": round(float(np.median(d)), 4),
        "Mean paired diff": round(mean, 4),
        "NB 95% CI": f"{lo:.3f} to {hi:.3f}",
        "NB t": round(t, 3),
        "NB p": round(pnb, 4),
        "Wilcoxon p": float(f"{pw:.4g}"),
    }


def _wt_one_rep(tgt: str, ds_name: str, rep: int, Xt: pd.DataFrame, yt_arr: np.ndarray, gt: np.ndarray) -> dict:
    warnings.filterwarnings("ignore")
    n_rows = len(yt_arr)
    n_groups = len(set(gt))
    outer = list(GroupKFold(n_splits=3, shuffle=True, random_state=2000 + rep).split(np.arange(n_rows), groups=gt))
    oof_pred = np.full(n_rows, np.nan)
    chosen_cfgs = []

    for tr, te in outer:
        Xtr_df, Xte_df = Xt.iloc[tr], Xt.iloc[te]
        ytr_a, yte_a = yt_arr[tr], yt_arr[te]
        inner_folds = list(GroupKFold(n_splits=3, shuffle=True, random_state=42).split(np.arange(len(tr)), groups=gt[tr]))
        outer_raw_tr, outer_raw_te = _prep_raw(Xtr_df, Xte_df)
        fold_raw = [(*_prep_raw(Xtr_df.iloc[itr], Xtr_df.iloc[iva]), ytr_a[itr], ytr_a[iva]) for itr, iva in inner_folds]
        n_feat = outer_raw_tr.shape[1]

        comps_list = sorted({min(c, len(tr) - 1, n_feat) for c in (5, 10, 15, 20) if min(c, len(tr) - 1, n_feat) >= 1})
        fold_pca, outer_pca = {}, {}
        if n_feat >= 2:
            for k in comps_list:
                po = SafePCA(k, SEED)
                outer_pca[k] = (po.fit_transform(outer_raw_tr), po.transform(outer_raw_te))
                fold_pca[k] = [(SafePCA(k, SEED).fit_transform(Ztr), SafePCA(k, SEED).fit(Ztr).transform(Zva), yi, yv)
                               for Ztr, Zva, yi, yv in fold_raw]

        best_cv = -np.inf
        best_pred = None
        best_cfg = None
        for variant in VARIANTS:
            if variant == "pca" and n_feat < 2:
                continue
            for model in MODELS:
                spec = model_spec(model)
                raw_grid = dict(spec.grid)
                if "n_components" in raw_grid:
                    w = min(n_feat, len(tr) - 1)
                    raw_grid["n_components"] = sorted({min(c, w) for c in raw_grid["n_components"] if min(c, w) >= 1})
                if variant == "raw":
                    b_sc, b_p = -np.inf, None
                    for params in ParameterGrid(raw_grid):
                        try:
                            scs = [float(r2_score(yv, np.asarray(clone(spec.estimator).set_params(**params).fit(Ztr, yi).predict(Zva)).reshape(-1)))
                                   for Ztr, Zva, yi, yv in fold_raw]
                            sc = float(np.mean(scs))
                            if sc > b_sc:
                                b_sc, b_p = sc, params
                        except Exception:
                            continue
                    if b_p is None:
                        continue
                    cfg = f"raw {model}"
                    if b_sc > best_cv or (b_sc == best_cv and (best_cfg is None or cfg < best_cfg)):
                        best_cv, best_cfg = b_sc, cfg
                        best_pred = np.asarray(clone(spec.estimator).set_params(**b_p).fit(outer_raw_tr, ytr_a).predict(outer_raw_te)).reshape(-1)
                else:
                    b_sc, b_p, b_k = -np.inf, None, None
                    for k in comps_list:
                        fp = fold_pca[k]
                        for params in ParameterGrid(raw_grid):
                            p_use = dict(params)
                            if "n_components" in p_use:
                                p_use["n_components"] = min(p_use["n_components"], fp[0][0].shape[1])
                            try:
                                scs = [float(r2_score(yv, np.asarray(clone(spec.estimator).set_params(**p_use).fit(Ztr, yi).predict(Zva)).reshape(-1)))
                                       for Ztr, Zva, yi, yv in fp]
                                sc = float(np.mean(scs))
                                if sc > b_sc:
                                    b_sc, b_p, b_k = sc, p_use, k
                            except Exception:
                                continue
                    if b_p is None:
                        continue
                    cfg = f"pca {model}"
                    if b_sc > best_cv or (b_sc == best_cv and (best_cfg is None or cfg < best_cfg)):
                        best_cv, best_cfg = b_sc, cfg
                        Ztr_o, Zte_o = outer_pca[b_k]
                        p_f = dict(b_p)
                        if "n_components" in p_f:
                            p_f["n_components"] = min(p_f["n_components"], Ztr_o.shape[1])
                        best_pred = np.asarray(clone(spec.estimator).set_params(**p_f).fit(Ztr_o, ytr_a).predict(Zte_o)).reshape(-1)
        oof_pred[te] = best_pred
        chosen_cfgs.append(best_cfg)

    rho = float(stats.spearmanr(yt_arr, oof_pred).statistic) if np.std(oof_pred) > 1e-12 else np.nan
    return dict(
        target=tgt,
        dataset=ds_name,
        repeat=rep,
        n_rows=n_rows,
        n_unique_structures=n_groups,
        r2_oof=float(r2_score(yt_arr, oof_pred)),
        rmse_oof=float(np.sqrt(mean_squared_error(yt_arr, oof_pred))),
        mae_oof=float(mean_absolute_error(yt_arr, oof_pred)),
        spearman_oof=rho,
        chosen_configs="; ".join(chosen_cfgs),
    )


def _res_one_rep(ds_name: str, rep: int, tr, te, Xtr_df: pd.DataFrame, Xte_df: pd.DataFrame,
                 y_tr: np.ndarray, y_te: np.ndarray, g_tr: np.ndarray,
                 t_tr: np.ndarray, t_te: np.ndarray) -> dict:
    """Leakage-free target-residualized modeling for one outer split using exact fold-cached arrays."""
    warnings.filterwarnings("ignore")
    tr_means = {t: float(y_tr[t_tr == t].mean()) for t in np.unique(t_tr)}
    global_mean = float(y_tr.mean())
    y_tr_res = np.array([val - tr_means[t] for val, t in zip(y_tr, t_tr)])
    te_base = np.array([tr_means.get(t, global_mean) for t in t_te])
    sse_base = float(np.sum((y_te - te_base) ** 2))

    folds = inner_cv("group", g_tr)
    outer_raw_tr, outer_raw_te = _prep_raw(Xtr_df, Xte_df)
    n_feat = outer_raw_tr.shape[1]

    # Strictly inner-fold target means (zero leakage!)
    fold_raw = []
    for itr, iva in folds:
        Ztr, Zva = _prep_raw(Xtr_df.iloc[itr], Xtr_df.iloc[iva])
        it_tr, it_va = t_tr[itr], t_tr[iva]
        iy_tr, iy_va = y_tr[itr], y_tr[iva]
        imeans = {t: float(iy_tr[it_tr == t].mean()) for t in np.unique(it_tr)}
        ig = float(iy_tr.mean())
        iy_tr_res = np.array([v - imeans[t] for v, t in zip(iy_tr, it_tr)])
        iva_base = np.array([imeans.get(t, ig) for t in it_va])
        fold_raw.append((Ztr, Zva, iy_tr_res, iy_va, iva_base))

    comps_list = sorted({min(c, len(tr) - 1, n_feat) for c in PCA_COMPONENTS})
    fold_pca, outer_pca = {}, {}
    for k in comps_list:
        po = SafePCA(k, SEED)
        outer_pca[k] = (po.fit_transform(outer_raw_tr), po.transform(outer_raw_te))
        fp = []
        for Ztr, Zva, iy_tr_res, iy_va, iva_base in fold_raw:
            pk = SafePCA(k, SEED)
            fp.append((pk.fit_transform(Ztr), pk.transform(Zva), iy_tr_res, iy_va, iva_base))
        fold_pca[k] = fp

    best_skill = -np.inf
    best_cfg = None
    best_pred_res = None

    for variant in VARIANTS:
        for model in MODELS:
            spec = model_spec(model)
            raw_grid = dict(spec.grid)
            if "n_components" in raw_grid:
                w = min(n_feat, len(tr) - 1)
                raw_grid["n_components"] = sorted({min(c, w) for c in raw_grid["n_components"]})
            if variant == "raw":
                b_sc, b_p = -np.inf, None
                for params in ParameterGrid(raw_grid):
                    scs = []
                    for Ztr, Zva, iy_tr_res, iy_va, iva_base in fold_raw:
                        pr = np.asarray(clone(spec.estimator).set_params(**params).fit(Ztr, iy_tr_res).predict(Zva)).reshape(-1)
                        sse_m = float(np.sum((iy_va - (iva_base + pr)) ** 2))
                        sse_b = float(np.sum((iy_va - iva_base) ** 2))
                        scs.append(1.0 - sse_m / sse_b if sse_b > 0 else np.nan)
                    sc = float(np.nanmean(scs))
                    if sc > b_sc:
                        b_sc, b_p = sc, params
                cfg = f"raw {model}"
                if b_sc > best_skill or (b_sc == best_skill and (best_cfg is None or cfg < best_cfg)):
                    best_skill, best_cfg = b_sc, cfg
                    best_pred_res = np.asarray(clone(spec.estimator).set_params(**b_p).fit(outer_raw_tr, y_tr_res).predict(outer_raw_te)).reshape(-1)
            else:
                b_sc, b_p, b_k = -np.inf, None, None
                for k in comps_list:
                    fp = fold_pca[k]
                    for params in ParameterGrid(raw_grid):
                        p_use = dict(params)
                        if "n_components" in p_use:
                            p_use["n_components"] = min(p_use["n_components"], fp[0][0].shape[1])
                        scs = []
                        for Ztr, Zva, iy_tr_res, iy_va, iva_base in fp:
                            pr = np.asarray(clone(spec.estimator).set_params(**p_use).fit(Ztr, iy_tr_res).predict(Zva)).reshape(-1)
                            sse_m = float(np.sum((iy_va - (iva_base + pr)) ** 2))
                            sse_b = float(np.sum((iy_va - iva_base) ** 2))
                            scs.append(1.0 - sse_m / sse_b if sse_b > 0 else np.nan)
                        sc = float(np.nanmean(scs))
                        if sc > b_sc:
                            b_sc, b_p, b_k = sc, p_use, k
                cfg = f"pca {model}"
                if b_sc > best_skill or (b_sc == best_skill and (best_cfg is None or cfg < best_cfg)):
                    best_skill, best_cfg = b_sc, cfg
                    Ztr_o, Zte_o = outer_pca[b_k]
                    p_f = dict(b_p)
                    if "n_components" in p_f:
                        p_f["n_components"] = min(p_f["n_components"], Ztr_o.shape[1])
                    best_pred_res = np.asarray(clone(spec.estimator).set_params(**p_f).fit(Ztr_o, y_tr_res).predict(Zte_o)).reshape(-1)

    y_hat = te_base + best_pred_res
    sse_model = float(np.sum((y_te - y_hat) ** 2))
    skill = 1.0 - sse_model / sse_base
    return dict(
        dataset=ds_name,
        repeat=rep,
        chosen_config=best_cfg,
        inner_skill=best_skill,
        r2_skill_over_target_mean=skill,
        r2_pooled_reconstructed=float(r2_score(y_te, y_hat)),
        rmse_reconstructed=float(np.sqrt(mean_squared_error(y_te, y_hat))),
        rmse_target_mean_baseline=float(np.sqrt(sse_base / len(y_te))),
        mae_reconstructed=float(mean_absolute_error(y_te, y_hat)),
        n_train=len(tr),
        n_test=len(te),
    )


def main():
    warnings.filterwarnings("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    X_core89, y, meta = datasets.load("md_core89")
    X_c56, _, _ = datasets.load("md_compact56")
    X_padel, _, _ = datasets.load("padel")
    X_tid, _, _ = datasets.load("target_indicator")
    groups = datasets.groups_for(meta)
    ann = datasets.annotations()
    targets = ann["target"].iloc[meta["row_ids"]].reset_index(drop=True).to_numpy()
    splits = outer_splits(groups, REPEATS)

    abl30 = pd.read_csv(BENCH / "ablation30.csv")
    rob30 = pd.read_csv(BENCH / "robust_main30.csv")
    ratio = float((rob30["n_test"] / rob30["n_train"]).median())

    # ------------------------------------------------------------------
    # VERIFICATION GATE: Confirm fold-cached engine reproduces stored ablation30.csv rep 0!
    # ------------------------------------------------------------------
    print("=== VERIFICATION GATE: Checking exact reproduction on md_compact56 rep 0 ===", flush=True)
    tr0, te0 = splits[0]
    g0 = pd.DataFrame(_fit_repeat_all_24("md_compact56", 0, tr0, te0, X_c56.iloc[tr0], X_c56.iloc[te0],
                                         y.iloc[tr0].to_numpy(float), y.iloc[te0].to_numpy(float), groups[tr0]))
    ref0 = abl30[(abl30.dataset == "md_compact56") & (abl30.repeat == 0)][["variant", "model", "r2_cv", "r2_test"]]
    mg = g0.merge(ref0, on=["variant", "model"], suffixes=("_fast", "_stored"))
    max_gap = float((mg["r2_test_fast"] - mg["r2_test_stored"]).abs().max())
    print(f"  Gate matched {len(mg)}/24 configs in {g0['seconds'].sum():.1f}s single-core; max |dR2_test| = {max_gap:.3e}", flush=True)
    assert max_gap < 1e-6, f"Gate failed: max_gap={max_gap}"

    # ------------------------------------------------------------------
    # PART A: Supplementary analysis Unweighted Contact-Count Sensitivity Analysis
    # ------------------------------------------------------------------
    print("\n=== PART A: Supplementary analysis Unweighted Contact-Count Sensitivity (30 splits x 24 configs) ===", flush=True)
    X_c56_unw = X_c56.copy()
    X_core89_unw = X_core89.copy()
    for c in HYDROPHOBIC:
        X_c56_unw[c] = X_c56_unw[c] / 1.5
        X_core89_unw[c] = X_core89_unw[c] / 1.5
    for c in CHARGED:
        X_c56_unw[c] = X_c56_unw[c] / 4.0
        X_core89_unw[c] = X_core89_unw[c] / 4.0

    df_c56_unw = run_dataset_30("md_compact56_unweighted", X_c56_unw, y, groups, splits=splits)
    df_core89_unw = run_dataset_30("md_core89_unweighted", X_core89_unw, y, groups, splits=splits)
    df_unw = pd.concat([df_c56_unw, df_core89_unw], ignore_index=True)
    df_unw.to_csv(OUT / "unweighted_contacts_30.csv", index=False)

    cmp_rows = []
    for unw_name, orig_df, orig_name in [
        ("md_compact56_unweighted", abl30, "md_compact56"),
        ("md_core89_unweighted", rob30, "md_core89"),
    ]:
        a = df_unw[df_unw.dataset == unw_name][["variant", "model", "repeat", "r2_cv", "r2_test", "rmse_test"]]
        b = orig_df[orig_df.dataset == orig_name][["variant", "model", "repeat", "r2_cv", "r2_test", "rmse_test"]]
        m = a.merge(b, on=["variant", "model", "repeat"], suffixes=("_unw", "_orig"))
        assert len(m) == 720
        pair_stat = paired_nested(df_unw, unw_name, orig_df, orig_name, ratio)
        pair_stat["Max |dR2| across 720 fits"] = float(f"{(m['r2_test_unw'] - m['r2_test_orig']).abs().max():.3e}")
        pair_stat["Median |dR2| across 720 fits"] = float(f"{(m['r2_test_unw'] - m['r2_test_orig']).abs().median():.3e}")
        pair_stat["Max |dRMSE| across 720 fits"] = float(f"{(m['rmse_test_unw'] - m['rmse_test_orig']).abs().max():.3e}")
        cmp_rows.append(pair_stat)
    df_unw_summary = pd.DataFrame(cmp_rows)
    df_unw_summary.to_csv(OUT / "unweighted_contacts_summary.csv", index=False)
    print(df_unw_summary.to_string(index=False), flush=True)

    # Verify held-out SHAP on md_compact56_unweighted (raw rf across 30 splits)
    stored_rf = df_c56_unw[(df_c56_unw.variant == "raw") & (df_c56_unw.model == "rf")].set_index("repeat").sort_index()
    shap_orig = pd.read_csv(BENCH / "shap_descriptors.csv")
    shap_rows = []
    for rep, (tr, te) in enumerate(splits):
        params = json.loads(stored_rf.loc[rep, "best"])
        spec = model_spec("rf")
        spec.estimator.set_params(**params)
        pipe = make_pipeline("raw", spec, None)
        pipe.fit(X_c56_unw.iloc[tr], y.iloc[tr])
        bg = pipe[:-1].transform(X_c56_unw.iloc[tr])
        fg = pipe[:-1].transform(X_c56_unw.iloc[te])
        sv = np.asarray(shap.TreeExplainer(pipe.named_steps["model"], data=bg,
                                           feature_perturbation="interventional").shap_values(fg))
        shap_rows.append(np.abs(sv))
    all_sv = np.vstack(shap_rows)
    unw_mean_abs = pd.Series(all_sv.mean(axis=0), index=X_c56_unw.columns)
    orig_map = shap_orig.set_index("Descriptor")["Mean absolute SHAP"]
    common_desc = [c for c in X_c56_unw.columns if c in orig_map.index]
    shap_max_diff = float((unw_mean_abs[common_desc] - orig_map[common_desc]).abs().max())
    shap_rho = float(stats.spearmanr(unw_mean_abs[common_desc], orig_map[common_desc]).statistic)
    res_share_unw = float(unw_mean_abs[list(RESIDUES_12)].sum() / unw_mean_abs.sum())
    pd.DataFrame([{
        "n_descriptors_checked": len(common_desc),
        "max_abs_diff_mean_SHAP": shap_max_diff,
        "spearman_rho_vs_weighted": shap_rho,
        "per_residue_block_share_unweighted": round(res_share_unw, 4),
    }]).to_csv(OUT / "unweighted_contacts_shap_check.csv", index=False)
    print(f"  Unweighted SHAP check: max|diff|={shap_max_diff:.3e}, rho={shap_rho:.6f}, residue_share={res_share_unw:.4f}", flush=True)

    # ------------------------------------------------------------------
    # PART B: Supplementary analysis Target-bias Missing Target-Aware & Inner-Block Ablations
    # ------------------------------------------------------------------
    print("\n=== PART B: Supplementary analysis Target-bias Missing Ablations (30 splits x 24 configs) ===", flush=True)
    X_padel_tid = pd.concat([X_padel.reset_index(drop=True), X_tid.reset_index(drop=True)], axis=1)
    X_dock_tid = pd.concat([X_core89[["Docking score"]].reset_index(drop=True), X_tid.reset_index(drop=True)], axis=1)
    X_c56_tid = pd.concat([X_c56.reset_index(drop=True), X_tid.reset_index(drop=True)], axis=1)

    energy_29 = [c for c in X_c56.columns if c not in set(RESIDUES_12) | set(STABILITY) | set(MOTION) | set(GLOBAL_ENERGY) | set(SURFACE)]
    assert len(energy_29) == 29
    X_res12 = X_c56[list(RESIDUES_12)]
    X_ene29 = X_c56[energy_29]
    X_no_res44 = X_c56[[c for c in X_c56.columns if c not in RESIDUES_12]]
    X_no_ene27 = X_c56[[c for c in X_c56.columns if c not in energy_29]]

    def low_eta2_selector(Xtr, tr_idx):
        t_tr = targets[tr_idx]
        return [c for c in Xtr.columns if eta_squared(Xtr[c].to_numpy(), t_tr) < 0.50]

    stage1_dfs = [
        run_dataset_30("docking_plus_target", X_dock_tid, y, groups, splits=splits),
        run_dataset_30("compact56_plus_target", X_c56_tid, y, groups, splits=splits),
        run_dataset_30("compact56_residue12", X_res12, y, groups, splits=splits),
        run_dataset_30("compact56_energy29", X_ene29, y, groups, splits=splits),
        run_dataset_30("compact56_no_residue44", X_no_res44, y, groups, splits=splits),
        run_dataset_30("compact56_no_energy27", X_no_ene27, y, groups, splits=splits),
        run_dataset_30("compact56_low_eta2", X_c56, y, groups, splits=splits, col_selector=low_eta2_selector),
        run_dataset_30("padel_plus_target", X_padel_tid, y, groups, splits=splits),
    ]
    df_stage1 = pd.concat(stage1_dfs, ignore_index=True)
    df_stage1.to_csv(OUT / "target_bias_ablations_30.csv", index=False)

    all30 = pd.concat([
        abl30[abl30.dataset.isin(["md_compact56", "md_core89", "target_indicator", "md272_correct", "md_core89_maccs"])],
        rob30[rob30.dataset == "padel"],
        df_stage1,
    ], ignore_index=True, sort=False)

    sum_rows = []
    for ds in [
        "md_core89", "md_compact56", "compact56_plus_target",
        "padel_plus_target", "padel", "docking_plus_target", "target_indicator",
        "compact56_residue12", "compact56_energy29", "compact56_no_residue44",
        "compact56_no_energy27", "compact56_low_eta2",
    ]:
        sub = all30[all30.dataset == ds]
        nest = nested_pick(all30, ds)
        opt_med = float(sub.groupby(["variant", "model"])["r2_test"].median().max())
        sum_rows.append({
            "Representation": ds,
            "Source": "Core benchmark" if ds in ("md_core89", "md_compact56", "padel", "target_indicator") else "Target-bias ablation",
            "Nested median R2": round(float(nest["r2_test"].median()), 4),
            "Nested mean R2": round(float(nest["r2_test"].mean()), 4),
            "Nested IQR R2": f"{nest['r2_test'].quantile(0.25):.3f} to {nest['r2_test'].quantile(0.75):.3f}",
            "Nested median RMSE": round(float(nest["rmse_test"].median()), 4),
            "Nested median MAE": round(float(nest["mae_test"].median()), 4),
            "Best-config median R2": round(opt_med, 4),
        })
    df_s1_sum = pd.DataFrame(sum_rows)
    df_s1_sum.to_csv(OUT / "target_bias_ablations_summary.csv", index=False)
    print("\n--- STAGE 1 UNIFIED NESTED SUMMARY (30 PARTITIONS) ---", flush=True)
    print(df_s1_sum.to_string(index=False), flush=True)

    contrasts = [
        ("md_compact56", "padel_plus_target"),
        ("md_core89", "padel_plus_target"),
        ("md_compact56", "docking_plus_target"),
        ("md_compact56", "target_indicator"),
        ("padel_plus_target", "target_indicator"),
        ("padel_plus_target", "padel"),
        ("docking_plus_target", "target_indicator"),
        ("compact56_plus_target", "md_compact56"),
        ("md_compact56", "compact56_no_residue44"),
        ("md_compact56", "compact56_no_energy27"),
        ("compact56_no_residue44", "target_indicator"),
        ("compact56_residue12", "target_indicator"),
        ("compact56_energy29", "target_indicator"),
        ("compact56_low_eta2", "target_indicator"),
    ]
    df_pairs = pd.DataFrame([paired_nested(all30, a, all30, b, ratio) for a, b in contrasts])
    df_pairs.to_csv(OUT / "target_bias_ablations_paired.csv", index=False)
    print("\n--- STAGE 1 PAIRED NESTED CONTRASTS (NADEAU-BENGIO CORRECTED) ---", flush=True)
    print(df_pairs.to_string(index=False), flush=True)

    # ------------------------------------------------------------------
    # PART C: Supplementary analysis Within-Target Structure-Grouped CV
    # ------------------------------------------------------------------
    print("\n=== PART C: Supplementary analysis Within-Target Structure-Grouped CV (5 x 3-fold nested) ===", flush=True)
    X_dock_only = X_core89[["Docking score"]].copy()
    wt_map = {"md_compact56": X_c56, "padel": X_padel, "docking_only": X_dock_only}
    y_arr = y.to_numpy(dtype=float)
    wt_tasks = []
    for tgt in ["ESR1", "MAPK1", "TDP1", "TP53"]:
        mask = np.where(targets == tgt)[0]
        yt_a = y_arr[mask]
        gt = groups[mask]
        for ds_name, Xfull in wt_map.items():
            Xt = Xfull.iloc[mask].reset_index(drop=True)
            for rep in range(5):
                wt_tasks.append((tgt, ds_name, rep, Xt, yt_a, gt))
    wt_rows = Parallel(n_jobs=20, backend="loky")(
        delayed(_wt_one_rep)(tgt, ds_name, rep, Xt, yt_a, gt)
        for (tgt, ds_name, rep, Xt, yt_a, gt) in wt_tasks
    )
    wt_df = pd.DataFrame(wt_rows)
    wt_df.to_csv(OUT / "within_target_cv_raw.csv", index=False)
    wt_sum = (
        wt_df.groupby(["target", "dataset"])
        .agg(
            n_rows=("n_rows", "first"),
            n_structures=("n_unique_structures", "first"),
            median_R2=("r2_oof", "median"),
            mean_R2=("r2_oof", "mean"),
            sd_R2=("r2_oof", "std"),
            median_RMSE=("rmse_oof", "median"),
            median_MAE=("mae_oof", "median"),
            median_Spearman=("spearman_oof", "median"),
        )
        .reset_index()
    )
    wt_sum.to_csv(OUT / "within_target_cv_summary.csv", index=False)
    print(wt_sum.round(4).to_string(index=False), flush=True)

    # ------------------------------------------------------------------
    # PART D: Supplementary analysis Leakage-Free Target-Residualized Outcome Analysis
    # ------------------------------------------------------------------
    print("\n=== PART D: Supplementary analysis Leakage-Free Target-Residualized Outcomes (30 splits) ===", flush=True)
    res_map = {"md_compact56": X_c56, "compact56_no_residue44": X_no_res44, "padel": X_padel}
    res_rows = []
    for ds_name, X in res_map.items():
        t0 = time.perf_counter()
        rr = Parallel(n_jobs=20, backend="loky")(
            delayed(_res_one_rep)(
                ds_name, rep, tr, te, X.iloc[tr], X.iloc[te],
                y_arr[tr], y_arr[te], groups[tr], targets[tr], targets[te],
            )
            for rep, (tr, te) in enumerate(splits)
        )
        res_rows.extend(rr)
        sub = pd.DataFrame(rr)
        print(f"  [DONE residualized] {ds_name:24s} | med_skill={sub['r2_skill_over_target_mean'].median():.4f} | "
              f"med_R2_recon={sub['r2_pooled_reconstructed'].median():.4f} | "
              f"med_RMSE={sub['rmse_reconstructed'].median():.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)
    res_df = pd.DataFrame(res_rows)
    res_df.to_csv(OUT / "target_residualized_30.csv", index=False)

    res_sum_rows = []
    for ds in ["md_compact56", "compact56_no_residue44", "padel"]:
        s = res_df[res_df.dataset == ds]
        sk = s["r2_skill_over_target_mean"].to_numpy()
        mean_sk, lo_sk, hi_sk, t_sk, p_sk = nb_interval(sk, len(sk), ratio)
        res_sum_rows.append({
            "Representation": ds,
            "Median skill over target mean": round(float(np.median(sk)), 4),
            "Mean skill": round(mean_sk, 4),
            "NB 95% CI skill": f"{lo_sk:.3f} to {hi_sk:.3f}",
            "NB p (skill > 0)": round(p_sk, 4),
            "Partitions skill > 0": f"{int((sk > 0).sum())} of {len(sk)}",
            "Median reconstructed R2": round(float(s["r2_pooled_reconstructed"].median()), 4),
            "Median reconstructed RMSE": round(float(s["rmse_reconstructed"].median()), 4),
            "Median baseline RMSE": round(float(s["rmse_target_mean_baseline"].median()), 4),
        })
    df_res_sum = pd.DataFrame(res_sum_rows)
    df_res_sum.to_csv(OUT / "target_residualized_summary.csv", index=False)
    print(df_res_sum.to_string(index=False), flush=True)

    s_md = res_df[res_df.dataset == "md_compact56"].set_index("repeat")["r2_skill_over_target_mean"].sort_index()
    s_pa = res_df[res_df.dataset == "padel"].set_index("repeat")["r2_skill_over_target_mean"].sort_index()
    d_sk = (s_md - s_pa).to_numpy()
    m_d, lo_d, hi_d, t_d, p_d = nb_interval(d_sk, len(d_sk), ratio)
    pw_d = float(stats.wilcoxon(s_md, s_pa).pvalue)
    pd.DataFrame([{
        "Comparison": "md_compact56 vs padel (residualized skill)",
        "A wins": f"{int((d_sk > 0).sum())} of {len(d_sk)}",
        "Median diff": round(float(np.median(d_sk)), 4),
        "Mean diff": round(m_d, 4),
        "NB 95% CI": f"{lo_d:.3f} to {hi_d:.3f}",
        "NB t": round(t_d, 3),
        "NB p": round(p_d, 4),
        "Wilcoxon p": float(f"{pw_d:.4g}"),
    }]).to_csv(OUT / "target_residualized_paired.csv", index=False)

    print(f"\nALL STAGE 1 + R1-MAJOR-1 ANALYSES COMPLETE in {time.perf_counter() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
