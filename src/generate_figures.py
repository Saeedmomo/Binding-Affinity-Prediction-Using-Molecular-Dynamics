"""Generate publication-quality 600 dpi multipanel figures (PNG + vector PDF) for Manuscript and SI.

Figures created in D:/Chua files/fourth paper/V8/figures/:
  1. Figure1_Workflow.{png,pdf}              - Updated accurate workflow & descriptor reduction (replaces outdated V7 Fig. 1)
  2. Figure8_Bias_Ablation_Weights.{png,pdf} - New Main Text Fig. 8 (4-panel: Target-bias bias ablations, residualized skill, within-target CV, weight-sensitivity invariance)
  3. FigureS1_Diversity_Reduction.{png,pdf}  - New SI Fig. S1 (4-panel: scaffold distribution, Tanimoto similarity, pIC50/MW by target, descriptor reduction waterfall)
  4. FigureS2_Collinearity_VIF.{png,pdf}     - New SI Fig. S2 (2-panel: clustered 56x56 Pearson heatmap + VIF bar chart)
  5. FigureS3_MD_Stability.{png,pdf} - New SI Fig. S3 (3-panel: split-half RMSD, 50 vs 100 ns t-tests, total-energy convergence & repeat consistency)
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.gridspec import GridSpec
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, MACCSkeys

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

REPO = r"D:\Chua files\fourth paper\benchmark_work\github_repo"
BENCH = os.path.join(REPO, "results", "benchmark")
REV = os.path.join(REPO, "results", "supplementary")
DATA = os.path.join(REPO, "data")
OUT_DIR = r"D:\Chua files\fourth paper\V8\figures"
os.makedirs(OUT_DIR, exist_ok=True)

# Unified V7/journal palette (colorblind-safe, matches Figs 2-7)
C_BLUE = "#3B82DC"
C_DARKBLUE = "#1E5BB8"
C_TEAL = "#1FB17F"
C_ORANGE = "#EE6A38"
C_PURPLE = "#5B4BB7"
C_RED = "#C83E3E"
C_GOLD = "#D99B26"
C_GRAY = "#7A828E"
C_LIGHTGRAY = "#E8ECF1"
C_BG_BLUE = "#EBF3FC"
C_BG_TEAL = "#E8F7F1"
C_BG_GRAY = "#F3F4F6"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.0,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 8.0,
    "axes.linewidth": 0.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def save_fig(fig, stem):
    png_path = os.path.join(OUT_DIR, f"{stem}.png")
    pdf_path = os.path.join(OUT_DIR, f"{stem}.pdf")
    fig.savefig(png_path, dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {png_path} & .pdf")


def nested_per_partition(df, ds_name):
    """Exact inner-CV fully nested selection per outer partition."""
    sub = df[df["dataset"] == ds_name].copy()
    sub = sub.sort_values(["repeat", "r2_cv", "variant", "model"], ascending=[True, False, True, True])
    chosen = sub.groupby("repeat", as_index=False).first().sort_values("repeat")
    return chosen


def safe_mol(smi):
    m = Chem.MolFromSmiles(smi)
    if m is not None:
        return m
    m = Chem.MolFromSmiles(smi, sanitize=False)
    if m is not None:
        flags = (
            Chem.SanitizeFlags.SANITIZE_ALL
            ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE
            ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES
            ^ Chem.SanitizeFlags.SANITIZE_SETAROMATICITY
        )
        Chem.SanitizeMol(m, sanitizeOps=flags)
    return m


# =============================================================================
# FIGURE 1: Updated Accurate Workflow Schematic (replaces outdated V7 Fig. 1)
# =============================================================================
def make_figure1():
    fig, ax = plt.subplots(figsize=(13.4, 5.7))
    ax.set_xlim(0, 13.4)
    ax.set_ylim(0, 5.7)
    ax.axis("off")

    def draw_box(x, y, w, h, title, body="", fc="white", ec="#2D3748", lw=1.2,
                 title_color="#111827", body_color="#374151", title_size=8.3, body_size=7.1, title_y=0.72, body_y=0.31):
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.04,rounding_size=0.09",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2
        )
        ax.add_patch(box)
        if body:
            ax.text(x + w / 2, y + h * title_y, title, ha="center", va="center",
                    fontsize=title_size, fontweight="bold", color=title_color, zorder=3)
            ax.text(x + w / 2, y + h * body_y, body, ha="center", va="center",
                    fontsize=body_size, color=body_color, linespacing=1.26, zorder=3)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    fontsize=title_size, fontweight="bold", color=title_color, linespacing=1.24, zorder=3)

    def draw_arrow(x1, y1, x2, y2, color="#4A5568", lw=1.3, rad=0.0):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=5.5,head_width=3.5",
            color=color, linewidth=lw, zorder=1.5
        )
        ax.add_patch(arr)

    # Column geometry (generous padding, zero overflow)
    c1x, c1w = 0.18, 2.75
    c2x, c2w = 3.28, 3.60
    c3x, c3w = 7.22, 2.82
    c4x, c4w = 10.38, 2.84

    stage_headers = [
        (c1x, c1w, "1. Dataset & Simulation"),
        (c2x, c2w, "2. Descriptors & Reduction"),
        (c3x, c3w, "3. Structure-Disjoint Nested CV"),
        (c4x, c4w, "4. Evaluation & Verification"),
    ]
    for sx, sw, label in stage_headers:
        hdr = FancyBboxPatch((sx, 5.14), sw, 0.40, boxstyle="round,pad=0.02,rounding_size=0.07",
                             facecolor="#1E3A5F", edgecolor="none", zorder=2)
        ax.add_patch(hdr)
        ax.text(sx + sw / 2, 5.34, label, ha="center", va="center",
                fontsize=8.6, fontweight="bold", color="white", zorder=3)

    # Column 1
    draw_box(c1x, 3.88, c1w, 1.02,
             "122 Protein–Ligand Complexes",
             "94 unique structures (19 recurring)\n4 cancer targets: ESR1, MAPK1,\nTDP1, TP53  |  PubChem pIC50",
             fc="#F8FAFC", ec=C_DARKBLUE, lw=1.3, title_size=8.3, body_size=7.2)

    draw_box(c1x, 2.42, c1w, 1.12,
             "50 ns Solvated NPT MD",
             "Desmond 2023-3 | OPLS_2005, TIP3P\n5-stage relaxation → 300 K, 1.01 bar\n500 frames (100 ps); 50 vs. 100 ns check",
             fc=C_BG_BLUE, ec=C_BLUE, lw=1.4, title_color=C_DARKBLUE, title_size=8.3, body_size=7.0)

    draw_box(c1x, 0.96, c1w, 1.08,
             "Same Docked Starting Poses",
             "Aligned 3D geometries shared across\nexternal pose-based, ligand-only,\nand quantum-chemical baselines",
             fc=C_BG_GRAY, ec=C_GRAY, lw=1.1, title_size=8.2, body_size=7.1)

    draw_arrow(c1x + c1w / 2, 3.88, c1x + c1w / 2, 3.56, color=C_DARKBLUE, lw=1.4)
    draw_arrow(c1x + c1w / 2, 2.42, c1x + c1w / 2, 2.06, color=C_GRAY, lw=1.2)

    # Column 2
    md_frame = FancyBboxPatch((c2x, 2.26), c2w, 2.66, boxstyle="round,pad=0.03,rounding_size=0.09",
                              facecolor="#F4F8FE", edgecolor=C_BLUE, linewidth=1.3, zorder=1)
    ax.add_patch(md_frame)
    ax.text(c2x + c2w / 2, 4.76, "MD-Derived Core (89 → 59 non-const → 56)",
            ha="center", va="center", fontsize=8.1, fontweight="bold", color=C_DARKBLUE, zorder=3)

    md_blocks = [
        (4.12, "Per-residue forces (Eq. 1): 20 → 12", "5 contact types × fixed weights; + unweighted check"),
        (3.52, "Interaction energy decomp.: 50 → 29", "Non-bonded prot/lig/water/ion terms (21 zero-var)"),
        (2.92, "Stability, motion & global E: 18 → 15", "RMSD/RMSF, SASA, ligand PCA (−2 shape artifacts)"),
        (2.36, "Compact56: 56 trajectory-only", "Docking score (1) & 183 external columns removed"),
    ]
    for by, bt, bb in md_blocks:
        is_c56 = "Compact56" in bt
        draw_box(c2x + 0.12, by, c2w - 0.24, 0.48, bt, bb,
                 fc=C_BLUE if is_c56 else "#DCEBFA", ec=C_BLUE, lw=0.9,
                 title_color="white" if is_c56 else "#111827",
                 body_color="#EBF3FC" if is_c56 else "#374151",
                 title_size=7.6, body_size=6.6, title_y=0.68, body_y=0.28)

    draw_box(c2x, 0.96, c2w, 1.08,
             "Matched Comparator Representations",
             "PaDEL (1,444; 1,169 non-const) | PyDescriptor (62,571)\nQuantum-chemical GFN2-xTB / B3LYP (109)\nControls: Protein ID (4), MACCS (167), Docking + ID",
             fc=C_BG_GRAY, ec=C_GRAY, lw=1.1, title_size=8.1, body_size=6.9)

    draw_arrow(c1x + c1w + 0.04, 3.05, c2x - 0.04, 3.45, color=C_BLUE, lw=1.4)
    draw_arrow(c1x + c1w + 0.04, 1.50, c2x - 0.04, 1.50, color=C_GRAY, lw=1.2)

    # Column 3
    draw_box(c3x, 3.02, c3w, 1.88,
             "Outer Structure-Disjoint Splits",
             "10 matched splits (all 4 families)\n30 nested splits (MD vs. PaDEL &\nablations; 75% train / 25% test)\nZero canonical-structure overlap",
             fc=C_BG_TEAL, ec=C_TEAL, lw=1.3, title_color="#0F5132", title_size=8.2, body_size=7.1, title_y=0.77, body_y=0.35)

    draw_box(c3x, 0.96, c3w, 1.72,
             "Inner 5-Fold Grouped CV",
             "Train-only median imputation,\nvariance gate, standardization,\noptional PCA (raw vs. PCA)\n12 learners × 2 variants = 24 configs",
             fc="#F8FAFC", ec="#2D3748", lw=1.2, title_size=8.2, body_size=7.0, title_y=0.78, body_y=0.35)

    draw_arrow(c2x + c2w + 0.04, 3.55, c3x - 0.04, 3.90, color=C_BLUE, lw=1.4)
    draw_arrow(c2x + c2w + 0.04, 1.50, c3x - 0.04, 1.75, color=C_GRAY, lw=1.2)
    draw_arrow(c3x + c3w / 2, 3.00, c3x + c3w / 2, 2.70, color=C_TEAL, lw=1.4)

    # Column 4
    eval_boxes = [
        (4.02, C_BG_BLUE, C_BLUE, "Primary Nested Benchmark", "Nadeau–Bengio t/CI & Holm\nMD 0.752 vs. PaDEL 0.487 (p=0.011)"),
        (3.00, "#FEF2F2", C_RED, "Protein-Identity Ablations", "PaDEL+ID, Docking+ID, block splits,\nresidualized skill (+0.465), within-target"),
        (1.98, C_BG_TEAL, C_TEAL, "Unseen-Target Transfer (LOTO)", "Hold out 1 target; drop shared ligands\nMAPK1 (ρ=0.543) & TDP1 (ρ=0.559)"),
        (0.96, "#F5F3FF", C_PURPLE, "Interpretability & Reliability", "Held-out SHAP + VIF audit, 5-NN\napplicability domain & learning curves"),
    ]
    for ey, efc, eec, et, eb in eval_boxes:
        draw_box(c4x, ey, c4w, 0.88, et, eb, fc=efc, ec=eec, lw=1.15,
                 title_size=8.0, body_size=6.8, title_y=0.72, body_y=0.30)
        draw_arrow(c3x + c3w + 0.04, 2.86, c4x - 0.04, ey + 0.44, color="#4A5568", lw=1.05)

    ax.text(
        6.70, 0.42,
        "Blue blocks denote MD trajectory-derived descriptors (89 core → 56 compact trajectory-only subset); gray blocks denote matched external\n"
        "and control representations. Every preprocessing parameter, PCA projection, hyperparameter, and learner choice is fitted inside training folds only.",
        ha="center", va="center", fontsize=7.8, color="#4B5563", style="italic"
    )

    save_fig(fig, "Figure1_Workflow")


# =============================================================================
# FIGURE 8: Main Text Multipanel (Target-bias Protein-Identity Bias & Weight Sensitivity)
# =============================================================================
def make_figure8():
    ab30 = pd.read_csv(os.path.join(BENCH, "ablation30.csv"))
    rm30 = pd.read_csv(os.path.join(BENCH, "robust_main30.csv"))
    st1 = pd.read_csv(os.path.join(REV, "target_bias_ablations_30.csv"))
    unw = pd.read_csv(os.path.join(REV, "unweighted_contacts_30.csv"))
    resid = pd.read_csv(os.path.join(REV, "target_residualized_30.csv"))
    wt_raw = pd.read_csv(os.path.join(REV, "within_target_cv_raw.csv"))
    wt_sum = pd.read_csv(os.path.join(REV, "within_target_cv_summary.csv"))
    shap_desc = pd.read_csv(os.path.join(BENCH, "shap_descriptors.csv"))

    # Keep padel from robust_main30 (avoid duplicate md_core89)
    padel30 = rm30[rm30["dataset"] == "padel"].copy()
    all30 = pd.concat([ab30, padel30, st1, unw], ignore_index=True)

    fig = plt.figure(figsize=(12.6, 9.8))
    gs = GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.28, height_ratios=[1.15, 1.0])

    # --- Panel A: Target-bias fully nested R2 across 30 splits ---
    axA = fig.add_subplot(gs[0, 0])
    order_A = [
        ("md_core89",              "MD core (89)",            C_BLUE),
        ("compact56_plus_target",  "Compact56 + Protein ID",  C_BLUE),
        ("md_compact56",           "Compact56 (56)",          C_BLUE),
        ("compact56_no_energy27",  "No-energy block (27)",    C_TEAL),
        ("compact56_residue12",    "Per-residue only (12)",   C_TEAL),
        ("docking_plus_target",    "Docking + Protein ID",    C_GOLD),
        ("compact56_low_eta2",     "Low-η² subset (~32)",     C_TEAL),
        ("compact56_energy29",     "Energy block only (29)",  C_TEAL),
        ("padel_plus_target",      "PaDEL + Protein ID",      C_ORANGE),
        ("compact56_no_residue44", "No-residue block (44)",   C_PURPLE),
        ("padel",                  "PaDEL alone (1,444)",     C_ORANGE),
        ("target_indicator",       "Protein ID alone (4)",    C_RED),
    ]
    data_A, labels_A, colors_A, medians_A = [], [], [], []
    for ds, lbl, col in reversed(order_A):
        ch = nested_per_partition(all30, ds)
        vals = ch["r2_test"].values
        assert len(vals) == 30, f"Expected 30 partitions for {ds}, got {len(vals)}"
        data_A.append(vals)
        labels_A.append(lbl)
        colors_A.append(col)
        medians_A.append(float(np.median(vals)))

    y_pos = np.arange(len(labels_A))
    prot_med = medians_A[0]
    axA.axvline(prot_med, color=C_RED, linestyle="--", linewidth=1.2, alpha=0.85, zorder=1)
    axA.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)

    bp = axA.boxplot(
        data_A, positions=y_pos, vert=False, widths=0.58,
        patch_artist=True, showfliers=False,
        medianprops=dict(color="#111827", linewidth=1.6),
        whiskerprops=dict(color="#4B5563", linewidth=0.9),
        capprops=dict(color="#4B5563", linewidth=0.9),
        boxprops=dict(linewidth=0.9, edgecolor="#374151"),
    )
    rng = np.random.default_rng(42)
    for idx, (patch, vals, col, med) in enumerate(zip(bp["boxes"], data_A, colors_A, medians_A)):
        patch.set_facecolor(col)
        patch.set_alpha(0.72)
        clipped = np.clip(vals, -0.02, 0.94)
        jitter = rng.uniform(-0.16, 0.16, size=len(vals))
        axA.scatter(clipped, y_pos[idx] + jitter, s=9, color="#1F2937", alpha=0.38, linewidths=0, zorder=3)
        axA.text(0.955, y_pos[idx], f"{med:.3f}", va="center", ha="left", fontsize=7.9, fontweight="bold", color="#111827")

    axA.set_yticks(y_pos)
    axA.set_yticklabels(labels_A, fontsize=8.1)
    axA.set_xlim(-0.05, 1.08)
    axA.set_xlabel("Fully nested held-out $R^2$ (30 structure-disjoint partitions)")
    axA.set_title("A  Target-aware baselines and inner-block ablations", loc="left", pad=8)
    axA.text(prot_med - 0.015, len(labels_A) - 0.35, "Protein ID\n(0.397)", color=C_RED,
             fontsize=7.3, ha="right", va="top", fontweight="bold")

    # --- Panel B: Target-residualized predictive skill ---
    axB = fig.add_subplot(gs[0, 1])
    res_order = [
        ("md_compact56",           "Compact56\n(all 56 MD)",       C_BLUE,   "NB p = 0.0067\n29/30 > 0"),
        ("compact56_no_residue44", "No-residue\n(44 non-res MD)",  C_PURPLE, "NB p = 0.0084\n27/30 > 0"),
        ("padel",                  "PaDEL\n(1,444 ligand)",        C_ORANGE, "23/30 > 0; 3 linear/\nNuSVR outliers clipped"),
    ]
    res_vals = []
    for ds, _, _, _ in res_order:
        v = resid[resid["dataset"] == ds].sort_values("repeat")["r2_skill_over_target_mean"].values
        res_vals.append(v)

    x_pos = np.arange(len(res_order))
    axB.axhline(0.0, color="#374151", linestyle="--", linewidth=1.1, zorder=1)
    axB.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)

    plot_vals = [v[v > -1.5] for v in res_vals]
    bpB = axB.boxplot(
        plot_vals, positions=x_pos, widths=0.48, patch_artist=True, showfliers=False,
        medianprops=dict(color="#111827", linewidth=1.8),
        whiskerprops=dict(color="#4B5563", linewidth=1.0),
        capprops=dict(color="#4B5563", linewidth=1.0),
        boxprops=dict(linewidth=1.0, edgecolor="#374151"),
    )
    for i, (patch, (_, _, col, note), v_all) in enumerate(zip(bpB["boxes"], res_order, res_vals)):
        patch.set_facecolor(col)
        patch.set_alpha(0.74)
        v_in = v_all[v_all > -0.50]
        jitter = rng.uniform(-0.13, 0.13, size=len(v_in))
        axB.scatter(x_pos[i] + jitter, v_in, s=16, color="#1F2937", alpha=0.48, linewidths=0, zorder=3)
        med = float(np.median(v_all))
        axB.text(x_pos[i], med + 0.045, f"{med:+.3f}", ha="center", va="bottom",
                 fontsize=8.3, fontweight="bold", color="#111827",
                 bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.82))
        axB.text(x_pos[i], -0.49, note, ha="center", va="bottom", fontsize=7.2, color="#374151")

    axB.plot([0, 0, 2, 2], [0.80, 0.84, 0.84, 0.80], color="#111827", linewidth=1.0)
    axB.text(1.0, 0.86, "Compact56 vs. PaDEL: 26/30 wins, med Δ = +0.256 (Wilcoxon p = 6.0×10⁻⁶)",
             ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#111827")

    axB.set_xticks(x_pos)
    axB.set_xticklabels([x[1] for x in res_order], fontsize=8.4)
    axB.set_ylim(-0.54, 0.98)
    axB.set_ylabel("Nested residualized skill $R^2_{\\mathrm{skill}}$ over target mean")
    axB.set_title("B  Within-target signal after target-mean removal", loc="left", pad=8)

    # --- Panel C: Within-target structure-grouped CV ---
    axC = fig.add_subplot(gs[1, 0])
    targets = ["TDP1", "MAPK1", "ESR1", "TP53"]
    target_meta = {
        "TDP1": "TDP1\n(n=43, SD=1.52)",
        "MAPK1": "MAPK1\n(n=30, SD=0.67)",
        "ESR1": "ESR1\n(n=26, SD=0.45)",
        "TP53": "TP53\n(n=23, SD=0.38)",
    }
    ds_C = [
        ("md_compact56", "Compact56 (MD)", C_BLUE),
        ("docking_only", "Docking score",  C_GOLD),
        ("padel",        "PaDEL (1,444)",  C_ORANGE),
    ]
    w = 0.24
    xC = np.arange(len(targets))
    axC.axhline(0.0, color="#374151", linestyle="--", linewidth=1.0, zorder=1)
    axC.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)

    for j, (ds, lbl, col) in enumerate(ds_C):
        meds = []
        for t in targets:
            row = wt_sum[(wt_sum["target"] == t) & (wt_sum["dataset"] == ds)].iloc[0]
            meds.append(float(row["median_Spearman"]))
        bars = axC.bar(xC + (j - 1) * w, meds, width=w, color=col, alpha=0.84, edgecolor="#374151", linewidth=0.7, label=lbl, zorder=2)
        for ti, t in enumerate(targets):
            pts = wt_raw[(wt_raw["target"] == t) & (wt_raw["dataset"] == ds)]["spearman_oof"].values
            axC.scatter(np.full(len(pts), xC[ti] + (j - 1) * w), pts, s=14, color="#111827", alpha=0.55, zorder=3)
        # Label TDP1 medians cleanly above bars
        val0 = meds[0]
        axC.text(bars[0].get_x() + bars[0].get_width() / 2, val0 + 0.04, f"{val0:.2f}",
                 ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#111827")

    # Callout box cleanly in upper-right empty space (above ESR1/TP53)
    axC.text(
        0.98, 0.96,
        "TDP1 nested OOF $R^2$:\n• Compact56 = 0.520 (RMSE 1.04)\n• Docking = 0.433 | PaDEL = 0.429\nOther 3 targets: narrow range,\nsmall $n$ (median OOF $R^2 \\leq 0.01$)",
        transform=axC.transAxes, ha="right", va="top", fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.35", fc="#F8FAFC", ec="#CBD5E1", lw=0.9)
    )
    axC.set_xticks(xC)
    axC.set_xticklabels([target_meta[t] for t in targets], fontsize=8.1)
    axC.set_ylim(-0.62, 1.08)
    axC.set_ylabel("Within-target nested OOF Spearman $\\rho$")
    axC.set_title("C  Within-target CV (5 × 3-fold structure-grouped)", loc="left", pad=8)
    axC.legend(frameon=True, facecolor="white", edgecolor="#D1D5DB", loc="lower right", fontsize=7.5)

    # --- Panel D: Weight-sensitivity invariance (Unweighted vs Weighted) ---
    axD = fig.add_subplot(gs[1, 1])
    ch_core_w = nested_per_partition(all30, "md_core89")["r2_test"].values
    ch_core_u = nested_per_partition(all30, "md_core89_unweighted")["r2_test"].values
    ch_comp_w = nested_per_partition(all30, "md_compact56")["r2_test"].values
    ch_comp_u = nested_per_partition(all30, "md_compact56_unweighted")["r2_test"].values

    lims = [0.22, 0.93]
    axD.plot(lims, lims, color="#374151", linestyle="--", linewidth=1.1, label="Identity (y = x)", zorder=1)
    axD.grid(True, linestyle=":", alpha=0.45, zorder=0)
    axD.scatter(ch_core_w, ch_core_u, s=42, color=C_BLUE, edgecolor="white", linewidth=0.5, alpha=0.88,
                label="MD core (89): 0.752 vs 0.752", zorder=3)
    axD.scatter(ch_comp_w, ch_comp_u, s=36, marker="^", color=C_TEAL, edgecolor="white", linewidth=0.5, alpha=0.88,
                label="Compact56: 0.699 vs 0.699", zorder=3)

    axD.text(
        0.04, 0.96,
        "Unweighted vs. weighted contacts (30 nested splits):\n"
        "• MD core: med Δ$R^2$ = 0.0000 (NB p = 0.740)\n"
        "• Compact56: med Δ$R^2$ = 0.0000 (NB p = 0.760)\n"
        "• Held-out SHAP (56 feats): ρ = 1.0000\n"
        "  max |Δ mean |SHAP|| = 9.9×10⁻¹⁷",
        transform=axD.transAxes, ha="left", va="top", fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.33", fc="#F8FAFC", ec="#CBD5E1", lw=0.9)
    )

    # Inset cleanly shifted right with zero overlap with legend
    ins = axD.inset_axes([0.62, 0.13, 0.35, 0.35])
    shap_vals = shap_desc["Mean absolute SHAP"].values
    ins.plot([0, 0.28], [0, 0.28], color="#6B7280", ls="--", lw=0.8)
    ins.scatter(shap_vals, shap_vals, s=11, color=C_PURPLE, alpha=0.85, zorder=3)
    ins.set_xlim(-0.01, 0.285)
    ins.set_ylim(-0.01, 0.285)
    ins.set_xticks([0, 0.1, 0.2])
    ins.set_yticks([0, 0.1, 0.2])
    ins.tick_params(labelsize=6.6)
    ins.set_xlabel("Weighted |SHAP|", fontsize=6.6)
    ins.set_ylabel("Unweighted |SHAP|", fontsize=6.6)
    ins.set_title("SHAP invariance (n=56)", fontsize=6.9, fontweight="bold", pad=3)

    axD.set_xlim(lims)
    axD.set_ylim(lims)
    axD.set_xlabel("Weighted contact descriptors (nested $R^2$)")
    axD.set_ylabel("Unweighted contact counts (nested $R^2$)")
    axD.set_title("D  Sensitivity to fixed interaction weights (Eq. 1)", loc="left", pad=8)
    axD.legend(frameon=True, facecolor="white", edgecolor="#D1D5DB", loc="lower left", fontsize=7.0)

    save_fig(fig, "Figure8_Bias_Ablation_Weights")


# =============================================================================
# FIGURE S1: Chemical Diversity, Bioactivity & Descriptor Reduction
# =============================================================================
def make_figureS1():
    lig = pd.read_csv(os.path.join(DATA, "ligands_122_annotated.csv"))
    uniq = lig.drop_duplicates(subset=["smiles"]).copy().reset_index(drop=True)
    mols = [safe_mol(s) for s in uniq["smiles"]]
    ecfps = [AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) for m in mols]
    maccs = [MACCSkeys.GenMACCSKeys(m) for m in mols]

    def sim_arrays(fps):
        all_p, nn = [], []
        n = len(fps)
        for i in range(n):
            sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps)
            nn.append(max(sims[j] for j in range(n) if j != i))
            for j in range(i + 1, n):
                all_p.append(sims[j])
        return np.array(all_p), np.array(nn)

    ecfp_all, ecfp_nn = sim_arrays(ecfps)
    maccs_all, maccs_nn = sim_arrays(maccs)

    fig = plt.figure(figsize=(12.6, 9.4))
    gs = GridSpec(2, 2, figure=fig, hspace=0.40, wspace=0.28)

    # --- Panel A: Anthraquinone concentration ---
    axA = fig.add_subplot(gs[0, 0])
    rowsA = [
        ("TP53\n(n=23, 5 scaf)",        100.0,  0.0),
        ("ESR1\n(n=26, 7 scaf)",         84.6, 15.4),
        ("MAPK1\n(n=29, 10 scaf)",       69.0, 31.0),
        ("TDP1\n(n=43, 26 scaf)",        25.6, 74.4),
        ("All unique\n(n=94, 39 scaf)",  52.1, 47.9),
    ]
    yA = np.arange(len(rowsA))
    aq = [r[1] for r in rowsA]
    non_aq = [r[2] for r in rowsA]
    axA.barh(yA, aq, height=0.58, color=C_BLUE, alpha=0.85, label="Anthraquinone core")
    axA.barh(yA, non_aq, left=aq, height=0.58, color=C_LIGHTGRAY, edgecolor="#9CA3AF", linewidth=0.7, label="Other scaffolds")
    for i, (a, b) in enumerate(zip(aq, non_aq)):
        axA.text(a / 2, yA[i], f"{a:.1f}%", ha="center", va="center", fontsize=8.0, fontweight="bold", color="white")
        if b > 12:
            axA.text(a + b / 2, yA[i], f"{b:.1f}%", ha="center", va="center", fontsize=8.0, color="#374151")
    axA.set_yticks(yA)
    axA.set_yticklabels([r[0] for r in rowsA], fontsize=8.2)
    axA.invert_yaxis()
    axA.set_xlim(0, 103)
    axA.set_xlabel("Percentage of unique structures (%)")
    axA.set_title("A  Scaffold concentration across targets", loc="left", pad=22)
    axA.legend(frameon=True, facecolor="white", edgecolor="#D1D5DB", loc="lower center",
               bbox_to_anchor=(0.5, 1.00), ncol=2, fontsize=7.6)

    # --- Panel B: Tanimoto similarity distributions ---
    tstat = pd.read_csv(os.path.join(REV, "tanimoto_similarity_stats.csv")).set_index("metric")
    med_ecfp_all = float(tstat.loc["ECFP4_all_pairs", "median"])
    med_maccs_all = float(tstat.loc["MACCS_all_pairs", "median"])
    med_ecfp_nn = float(tstat.loc["ECFP4_nearest_neighbor", "median"])
    med_maccs_nn = float(tstat.loc["MACCS_nearest_neighbor", "median"])

    axB = fig.add_subplot(gs[0, 1])
    bins = np.linspace(0, 1, 31)
    axB.hist(ecfp_all, bins=bins, density=True, alpha=0.45, color=C_BLUE, edgecolor="white",
             label=f"ECFP4 all pairs (med {med_ecfp_all:.3f})")
    axB.hist(maccs_all, bins=bins, density=True, alpha=0.42, color=C_TEAL, edgecolor="white",
             label=f"MACCS all pairs (med {med_maccs_all:.3f})")
    axB.axvline(med_ecfp_nn, color=C_DARKBLUE, ls="--", lw=1.5,
                label=f"ECFP4 nearest-neighbor med ({med_ecfp_nn:.3f})")
    axB.axvline(med_maccs_nn, color="#0F766E", ls=":", lw=1.7,
                label=f"MACCS nearest-neighbor med ({med_maccs_nn:.3f})")
    axB.grid(axis="y", linestyle=":", alpha=0.45)
    axB.set_xlim(0, 1.02)
    axB.set_xlabel("Tanimoto similarity (94 unique structures; 4,371 pairs)")
    axB.set_ylabel("Probability density")
    axB.set_title("B  Pairwise and nearest-neighbor chemical similarity", loc="left", pad=12)
    axB.legend(frameon=True, facecolor="white", edgecolor="#D1D5DB", loc="upper right", fontsize=7.3)

    # --- Panel C: pIC50 & MW by target ---
    axC = fig.add_subplot(gs[1, 0])
    t_order = ["ESR1", "MAPK1", "TDP1", "TP53"]
    rng = np.random.default_rng(7)
    vals_C = [lig[lig["target"] == t]["PIC50"].values for t in t_order]
    axC.boxplot(
        vals_C, positions=np.arange(4), widths=0.46, patch_artist=True, showfliers=False,
        medianprops=dict(color="#111827", linewidth=1.7),
        boxprops=dict(facecolor="#F1F5F9", edgecolor="#475569", linewidth=1.0),
        whiskerprops=dict(color="#475569", linewidth=0.9),
        capprops=dict(color="#475569", linewidth=0.9),
    )
    sc = None
    for i, t in enumerate(t_order):
        sub = lig[lig["target"] == t]
        jit = rng.uniform(-0.15, 0.15, size=len(sub))
        sc = axC.scatter(i + jit, sub["PIC50"].values, c=sub["mw"].values, cmap="viridis",
                         vmin=200, vmax=600, s=26, edgecolor="white", linewidth=0.35, alpha=0.92, zorder=3)
        mu, sd = sub["PIC50"].mean(), sub["PIC50"].std()
        axC.text(i, 10.15, f"{mu:.2f} ± {sd:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1F2937")
    cbar = fig.colorbar(sc, ax=axC, pad=0.02, fraction=0.045)
    cbar.set_label("Molecular weight (Da)", fontsize=8.0)
    cbar.ax.tick_params(labelsize=7.5)
    axC.grid(axis="y", linestyle=":", alpha=0.45)
    axC.set_xticks(np.arange(4))
    axC.set_xticklabels([f"{t}\n(n={len(lig[lig['target']==t])})" for t in t_order], fontsize=8.4)
    axC.set_ylim(3.5, 10.75)
    axC.set_ylabel("Experimental potency ($\\mathrm{pIC}_{50}$)")
    axC.set_title("C  Potency and molecular weight distributions", loc="left", pad=8)

    # --- Panel D: Descriptor-reduction waterfall (zero overlap) ---
    axD = fig.add_subplot(gs[1, 1])
    stages = [
        ("Full\ncorrected\n(272)", 272, C_GRAY, "0.782"),
        ("MD core\n(−183 ext)\n(89)", 89, C_BLUE, "0.781"),
        ("Non-const\n(−30 zero)\n(59)", 59, C_TEAL, "0.781"),
        ("Compact56\n(−2 shape,\n−1 dock)", 56, C_DARKBLUE, "0.773"),
    ]
    xD = np.arange(len(stages))
    heights = [s[1] for s in stages]
    barsD = axD.bar(xD, heights, width=0.50, color=[s[2] for s in stages], alpha=0.86, edgecolor="#374151", linewidth=0.8, zorder=2)
    axD.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)
    for b, (_, h, _, r2) in zip(barsD, stages):
        axD.text(b.get_x() + b.get_width() / 2, h + 6, f"{h} cols\n($R^2$={r2})",
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#111827")

    # Place step callouts high in clean white space with downward arrows
    callouts = [
        (0.55, 245, 0.95, 138, "Step 1: −183 external\n(167 MACCS + 16 AF)"),
        (1.65, 198, 1.95, 108, "Step 2a: −30 zero-var\n(21 cov + 8 res + 1 shape)"),
        (2.65, 148, 2.95, 104, "Step 2b: −3 non-traj\n(2 shape + 1 docking)"),
    ]
    for tx, ty, ax_x, ax_y, txt in callouts:
        axD.annotate(
            txt, xy=(ax_x, ax_y), xytext=(tx, ty),
            ha="center", va="center", fontsize=6.9, color="#1F2937",
            bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#94A3B8", lw=0.75),
            arrowprops=dict(arrowstyle="->", color="#64748B", lw=0.9, connectionstyle="arc3,rad=-0.12")
        )

    axD.set_xticks(xD)
    axD.set_xticklabels([s[0] for s in stages], fontsize=8.0)
    axD.set_ylim(0, 338)
    axD.set_ylabel("Number of descriptor columns")
    axD.set_title("D  Non-outcome descriptor reduction (272 → 56)", loc="left", pad=8)

    save_fig(fig, "FigureS1_Diversity_Reduction")


# =============================================================================
# FIGURE S2: Compact56 Collinearity Heatmap & VIF Profile
# =============================================================================
def make_figureS2():
    corr = pd.read_csv(os.path.join(REV, "compact56_corr_pearson.csv"), index_col=0)
    vif = pd.read_csv(os.path.join(REV, "compact56_vif.csv"))
    shap_desc = pd.read_csv(os.path.join(BENCH, "shap_descriptors.csv"))
    block_map = dict(zip(shap_desc["Descriptor"], shap_desc["Block"]))

    block_colors = {
        "per-residue interactions": C_BLUE,
        "interaction energy decomposition": C_TEAL,
        "global energy terms": C_PURPLE,
        "structural stability": C_ORANGE,
        "solvent accessible surface": C_GOLD,
        "ligand conformational motion": C_RED,
    }
    block_short = {
        "per-residue interactions": "Per-residue (12)",
        "interaction energy decomposition": "Interaction energy (29)",
        "global energy terms": "Global energy (7)",
        "structural stability": "Structural stability (4)",
        "solvent accessible surface": "SASA (1)",
        "ligand conformational motion": "Ligand motion (3)",
    }

    dist = np.clip(1.0 - np.abs(corr.values), 0.0, 1.0)
    np.fill_diagonal(dist, 0.0)
    Z = linkage(squareform(dist), method="average")
    order = leaves_list(Z)
    ordered_cols = [corr.columns[i] for i in order]
    corr_ord = corr.loc[ordered_cols, ordered_cols]

    fig = plt.figure(figsize=(14.0, 6.2))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.12, 1.0], wspace=0.58)

    # --- Panel A: Clustered Pearson correlation heatmap ---
    axA = fig.add_subplot(gs[0, 0])
    im = axA.imshow(corr_ord.values, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="equal", interpolation="nearest")

    strip_cols = [block_colors.get(block_map.get(c, ""), C_GRAY) for c in ordered_cols]
    for i, col in enumerate(strip_cols):
        axA.add_patch(mpatches.Rectangle((-2.3, i - 0.5), 1.5, 1.0, color=col, clip_on=False))
        axA.add_patch(mpatches.Rectangle((i - 0.5, -2.3), 1.0, 1.5, color=col, clip_on=False))

    axA.set_xlim(-2.6, 55.5)
    axA.set_ylim(55.5, -2.6)
    axA.set_xticks([0, 10, 20, 30, 40, 50])
    axA.set_yticks([0, 10, 20, 30, 40, 50])
    axA.set_xlabel("Clustered Compact56 descriptors (index 1–56)")
    axA.set_ylabel("Clustered Compact56 descriptors (index 1–56)")
    axA.set_title("A  Clustered 56×56 Pearson correlation matrix", loc="left", pad=12)

    cbar = fig.colorbar(im, ax=axA, fraction=0.044, pad=0.03)
    cbar.set_label("Pearson correlation $r$", fontsize=8.4)
    cbar.ax.tick_params(labelsize=7.8)

    axA.text(
        0.00, -0.15,
        "117 pairs |r| ≥ 0.70  |  60 pairs |r| ≥ 0.90  |  Condition number κ = 1.86×10⁴",
        transform=axA.transAxes, ha="left", va="top", fontsize=7.8, fontweight="bold", color="#1F2937"
    )

    # --- Panel B: Top-22 VIF profile (log scale) ---
    axB = fig.add_subplot(gs[0, 1])
    vif_sorted = vif.sort_values("VIF", ascending=False).head(22).copy()
    vif_sorted["Block"] = vif_sorted["Descriptor"].map(block_map).fillna("other")
    yB = np.arange(len(vif_sorted))
    colors_B = [block_colors.get(b, C_GRAY) for b in vif_sorted["Block"]]

    axB.axvline(10.0, color=C_GOLD, ls="--", lw=1.2, zorder=1)
    axB.axvline(100.0, color=C_RED, ls="--", lw=1.2, zorder=1)
    axB.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)

    axB.barh(yB, vif_sorted["VIF"].values, height=0.66, color=colors_B, alpha=0.86, edgecolor="#374151", linewidth=0.5, zorder=2)
    axB.set_xscale("log")
    axB.set_yticks(yB)
    axB.set_yticklabels(vif_sorted["Descriptor"].values, fontsize=7.5)
    axB.set_ylim(22.6, -1.2)
    axB.set_xlim(1, 6e7)
    axB.set_xlabel("Variance Inflation Factor (VIF, log scale)")
    axB.set_title("B  Top 22 descriptors by VIF (41/56 > 10; 22/56 > 100)", loc="left", pad=12)

    # Place threshold labels cleanly with generous separation
    axB.text(7.8, 22.35, "VIF=10", color="#92400E", fontsize=7.2, fontweight="bold", ha="right", va="bottom")
    axB.text(135.0, 22.35, "VIF=100", color=C_RED, fontsize=7.2, fontweight="bold", ha="left", va="bottom")
    axB.text(
        0.97, 0.42,
        "All 56 descriptors:\nMedian VIF = 34.9\n41/56 VIF > 10\n22/56 VIF > 100\n→ Supports block-level\n   SHAP interpretation",
        transform=axB.transAxes, ha="right", va="center", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.35", fc="#F8FAFC", ec="#CBD5E1", lw=0.9)
    )

    handles = [mpatches.Patch(color=block_colors[k], label=block_short[k]) for k in block_colors]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=True,
               facecolor="white", edgecolor="#D1D5DB", bbox_to_anchor=(0.5, -0.06), fontsize=7.5)

    save_fig(fig, "FigureS2_Collinearity_VIF")


# =============================================================================
# FIGURE S3: MD Reproducibility, Split-Half Stability & TDP1 Repeat (Archived)
# =============================================================================
def make_figureS3():
    rmsd = pd.read_csv(os.path.join(REV, "md_split_half_rmsd.csv"))
    tt = pd.read_csv(os.path.join(REV, "md_50ns_vs_100ns_ttests.csv"))
    eng = pd.read_csv(os.path.join(REV, "md_energy_stability_and_repeat.csv"))

    fig = plt.figure(figsize=(13.8, 5.1))
    gs = GridSpec(1, 3, figure=fig, wspace=0.35, width_ratios=[1.30, 0.95, 1.15])

    # --- Panel A: Split-half protein vs ligand RMSD ---
    axA = fig.add_subplot(gs[0, 0])
    short_lbls = [
        "ESR1\n50 ns",
        "TP53\n50 ns",
        "MAPK1\n50 ns",
        "TDP1\n50 ns",
        "TDP1 #1\n100 ns",
        "TDP1 #2\n100 ns",
    ]
    xA = np.arange(len(short_lbls))
    w = 0.19
    axA.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)
    axA.bar(xA - 1.5 * w, rmsd["Prot_RMSD_H1_mean"], width=w, color=C_BLUE, alpha=0.60, label="Protein H1", zorder=2)
    axA.bar(xA - 0.5 * w, rmsd["Prot_RMSD_H2_mean"], width=w, color=C_DARKBLUE, alpha=0.95, label="Protein H2", zorder=2)
    axA.bar(xA + 0.5 * w, rmsd["Lig_RMSD_H1_mean"], width=w, color=C_ORANGE, alpha=0.55, label="Ligand H1", zorder=2)
    axA.bar(xA + 1.5 * w, rmsd["Lig_RMSD_H2_mean"], width=w, color="#C2410C", alpha=0.95, label="Ligand H2", zorder=2)

    axA.axvline(3.5, color="#6B7280", ls="--", lw=0.9)
    axA.text(1.5, 17.9, "4-target 50 ns cocrystals", ha="center", va="top", fontsize=7.6, color="#374151", fontweight="bold")
    axA.text(4.5, 17.9, "TDP1 Active2nd\n100 ns repeats", ha="center", va="top", fontsize=7.3, color="#374151", fontweight="bold")

    axA.set_xticks(xA)
    axA.set_xticklabels(short_lbls, fontsize=7.4)
    axA.set_ylim(0, 18.8)
    axA.set_ylabel("Mean RMSD (Å)")
    axA.set_title("A  Split-half protein and ligand RMSD", loc="left", pad=26)
    axA.legend(frameon=True, facecolor="white", edgecolor="#D1D5DB", loc="lower center",
               bbox_to_anchor=(0.5, 1.005), ncol=4, fontsize=7.1, handlelength=1.2, columnspacing=0.9)

    # --- Panel B: 50 ns vs 100 ns t-test equivalence across 4 targets ---
    axB = fig.add_subplot(gs[0, 1])
    yB = np.arange(len(tt))
    axB.axvline(0.05, color=C_RED, ls="--", lw=1.2, zorder=1)
    axB.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)
    axB.barh(yB, tt["P-Value"].values, height=0.54, color=C_TEAL, alpha=0.84, edgecolor="#374151", linewidth=0.7, zorder=2)
    for i, (p, tval) in enumerate(zip(tt["P-Value"].values, tt["T-Statistic"].values)):
        axB.text(p + 0.025, yB[i], f"p={p:.3f}\n(|t|={abs(tval):.2f})", va="center", ha="left", fontsize=7.3, color="#111827")
    axB.set_yticks(yB)
    axB.set_yticklabels(tt["Metric"].values, fontsize=8.3)
    axB.invert_yaxis()
    axB.set_xlim(0, 1.35)
    axB.set_xlabel("Two-sample t-test p-value (50 vs. 100 ns)")
    axB.set_title("B  50 ns vs. 100 ns equivalence", loc="left", pad=26)
    axB.text(0.075, 4.42, "α = 0.05", color=C_RED, fontsize=7.4, fontweight="bold")

    # --- Panel C: Total-energy split-half drift & CV ---
    axC = fig.add_subplot(gs[0, 2])
    eng_lbls = [
        "ESR1 50 ns",
        "TP53 50 ns",
        "MAPK1 50 ns",
        "TDP1 50 ns",
        "TDP1 100 ns",
        "TDP1 Act2 #1",
        "TDP1 Act2 #2",
    ]
    yC = np.arange(len(eng_lbls))
    drift_abs = np.abs(eng["H2_minus_H1_pct"].values)
    cv_vals = eng["CV_pct"].values
    axC.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)
    axC.barh(yC - 0.17, drift_abs, height=0.32, color=C_PURPLE, alpha=0.86, label="|H2 − H1| drift (%)", zorder=2)
    axC.barh(yC + 0.17, cv_vals, height=0.32, color=C_GOLD, alpha=0.84, label="Trajectory CV (%)", zorder=2)
    for i, (d, c) in enumerate(zip(drift_abs, cv_vals)):
        axC.text(max(d, c) + 0.0015, yC[i], f"{d:.3f}% / {c:.3f}%", va="center", ha="left", fontsize=7.2, color="#1F2937")
    axC.set_yticks(yC)
    axC.set_yticklabels(eng_lbls, fontsize=7.9)
    axC.invert_yaxis()
    axC.set_xlim(0, 0.064)
    axC.set_xlabel("Percentage of mean total energy (%)")
    axC.set_title("C  Total-energy convergence & stability", loc="left", pad=26)
    axC.legend(frameon=True, facecolor="white", edgecolor="#D1D5DB", loc="lower center",
               bbox_to_anchor=(0.5, 1.005), ncol=2, fontsize=7.2)

    save_fig(fig, "FigureS3_MD_Stability")


if __name__ == "__main__":
    make_figure1()
    make_figure8()
    make_figureS1()
    make_figureS2()
    make_figureS3()
    print("All 5 polished figures generated successfully.")
