# Quantifying Protein–Ligand Interactions from Molecular Dynamics for Machine-Learning Potency Prediction Across Four Cancer Targets

Ligand potency is almost always predicted from descriptors of the isolated molecule.
That is a practical choice, not a physical one: potency is a property of a complex,
and a molecule that is potent against one protein may be inactive against another,
yet a ligand-only description assigns it one vector and therefore one prediction.

This repository accompanies the *Journal of Molecular Graphics and Modelling* manuscript
benchmarking molecular dynamics (MD)-derived
descriptors of the **bound complex** across 122 protein–ligand complexes (94 unique
canonical structures) spanning four cancer targets (**ESR1**, **MAPK1**, **TDP1**, and
**TP53**), under repeated structure-disjoint fully nested validation.

## The comparison

| representation | descriptors | median held-out R2 |
| --- | ---: | ---: |
| Simulation derived | 89 | **0.781** |
| PaDEL | 1 444 | 0.579 |
| **Protein identity alone** | **4** | **0.475** |
| PyDescriptor | 62 571 | 0.250 |
| Quantum chemical | 109 | 0.149 |

Ten structure-disjoint partitions, hyperparameters chosen by grouped cross
validation inside each training partition, twelve learners in two preprocessing
variants, 960 fits. The simulation-derived set ranks first in all 24 learner
configurations.

**The four-column protein-identity baseline is the reference point that makes the
rest readable.** It knows only which of the four proteins a row belongs to and
nothing about the molecule. Two of the three comparison families score below it, so
they provide no predictive information beyond knowing the target.

The simulation-derived set and PaDEL were taken to **thirty** structure-disjoint
partitions, the original ten being the first ten of the thirty and reproducing their
earlier values exactly. Everything below that reports thirty partitions says so.

## Choosing the learner honestly

The median above belongs to the configuration that scores best across the
partitions, which is chosen in the knowledge of every held-out score. The quantity a
practitioner obtains is the performance of the **whole procedure**, grid search
included. In the fully nested estimate the configuration is chosen inside each
training partition, on that partition's inner group-disjoint folds alone, and then
scored on the held-out rows, so nothing outside the training partition takes part in
the choice.

| representation | chosen on held-out scores | chosen inside the training partition | cost of honesty | inner against held-out rank agreement |
| --- | ---: | ---: | ---: | ---: |
| Simulation derived | 0.775 | **0.752** | 0.023 | **0.42** |
| PaDEL | 0.575 | **0.487** | 0.088 | 0.21 |

**Removing the selection advantage widens the gap rather than narrowing it.** On the
nested values the simulation-derived set is ahead on **30 of 30** partitions, mean
paired difference **+0.304**, corrected interval **0.075 to 0.534**, corrected
**p = 0.011**, against p = 0.064 for the same thirty partitions when each
representation keeps the configuration that suits it best.

The reason is in the last column. Inner cross-validation identifies a good
configuration for the simulation-derived set and much less well for PaDEL, so a
practitioner configuring PaDEL without sight of held-out data is more likely to
choose badly. Of the 1 440 fits in the thirty-partition grid, the 14 whose held-out
value falls below minus ten all belong to PaDEL and all to linear or kernel learners;
inner cross-validation selects none of them.

The verdict rests on no single partition: removing any one of the thirty leaves the
corrected p between 0.0015 and 0.0132, and resolving ties on the inner score in the
least favorable direction changes nothing. This compares procedures rather than
best configurations, which is the comparison a practitioner faces.

Nothing is refitted for this estimate. The inner and held-out scores of all 24
configurations on every partition were recorded when the resampling ran, so it is a
different reading of the same fits.

## Representation reduction

Each step asks whether the previous representation carried anything the next one
does not. Verdicts come from the Nadeau and Bengio corrected interval on the paired
difference against a margin of 0.05 fixed in advance, not from significance alone.
The table reports thirty partitions.

| step | paired difference | corrected interval | conclusion |
| --- | ---: | --- | --- |
| Core (89) against full corrected set (272) | +0.0028 | -0.049 to 0.054 | consistent with equivalence, not established |
| Core plus recomputed MACCS (256) against core (89) | +0.0042 | **-0.015 to 0.024** | **equivalent within the margin** |
| Compact trajectory subset (56) against core (89) | +0.0018 | -0.089 to 0.092 | consistent with equivalence, not established |
| Compact subset (56) against protein identity (4) | +0.3278 | 0.117 to 0.539 | improvement supported, 30 of 30 partitions |
| Core (89) against protein identity (4) | +0.3261 | 0.139 to 0.513 | improvement supported, 30 of 30 partitions |

Adding a verified structural fingerprint to the core is **equivalent within the
margin** on thirty partitions, so the conclusion is **redundancy and parsimony, not
interference**. The compact subset drops 37 percent of the columns for a difference
the data cannot resolve in either direction, which points to predictive signal being
concentrated rather than spread evenly.

Descriptor count is a poor guide to quality throughout: the largest family here is
among the weakest, and four indicator columns beat two of the four families.

## Where the predictions can be trusted

For every held-out prediction, the mean Euclidean distance to the five nearest
training compounds is computed in the space the model actually receives, after
imputation, after the variance gate and after standardization on that partition's
training rows. The domain boundary is the 95th percentile of the training set's own
distances, each training compound measured against the others and never against
itself, so the threshold is fixed before any error is examined.

| representation | inside the domain | R2 overall | R2 inside | RMSE inside | RMSE outside | error ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Simulation derived | **93.6 %** | 0.755 | **0.783** | 0.625 | 0.990 | **1.58** |
| PaDEL | 92.1 % | 0.550 | 0.575 | 0.881 | 0.953 | 1.08 |

Both admit close to the 95 percent the threshold was set to admit on training
compounds, so a boundary drawn on the training set transfers to compounds the models
have not seen. **The boundary is informative for the simulation-derived space and
barely informative for PaDEL**, whose 1 444-column geometry separates predictions of
almost equal quality. Usable triage is a property of the representation, not of the
method of drawing the boundary.

Two honest qualifications. The domain works as a **boundary**, not as a graded score:
within a partition the rank agreement between distance and absolute error is 0.11.
And coverage is even across the four targets while error is not, TDP1 carrying a root
mean squared error near 0.90 against about 0.46 for the other three.

## Would more systems help?

Training systems are withheld by canonical structure, so each subsample stays
structure-disjoint from an unchanged held-out set. Subsamples are nested and
hyperparameters are re-selected by the inner folds at every size, with the learner
family held fixed.

| training systems | 21 | 32 | 42 | 52 | 63 | 70 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Simulation derived | 0.604 | 0.669 | 0.715 | 0.740 | 0.746 | **0.775** |
| PaDEL | 0.215 | 0.305 | 0.465 | 0.516 | 0.541 | 0.575 |

**PaDEL with all 70 training systems stays below the simulation-derived set with
21.** The ordering is not an artifact of the sample size at which the comparison is
made.

Both curves are still rising where there is power to see it. Over the upper quarter
of the range the simulation-derived set gains 0.034 on 25 of 30 partitions
(p = 0.0011) and PaDEL 0.062 on 22 of 30 (p = 0.0003). The final step adds about a
tenth to the training data and cannot resolve a gain of that size, which is a limit
on what the step can show rather than a plateau. The fitted ceiling carries an
interval wide enough that the headroom below it indicates an unfinished curve rather
than an amount still to be gained. **What limits this benchmark is the number of
ligand-protein systems, and more sharply the number of distinct protein targets, not
the number of partitions drawn from them.**

The largest training size withholds nothing, so it must reproduce the benchmark's own
held-out value for that configuration. It does, to **0.00e+00 across all 60
partitions**, which verifies the whole subsampling path as an identity rather than to
a tolerance.

## What the compact representation uses

Shapley attribution for the 56-column subset, computed **only on rows the models did
not see**. For each of the thirty partitions the selected configuration is refitted
on that partition's training rows with the hyperparameters its own inner
cross-validation chose, and the refit reproduces the recorded held-out R2 to 5.6e-17,
so the attributions belong to the models reported above. Interventional Shapley
values are used, and block totals are the primary result, because the interaction
energy block is strongly collinear and a sum over a correlated group is stable where
the split within it is not. 925 attributions over 122 systems, 7.6 per system.

- The **twelve per-residue interaction descriptors take 51 percent** of the total
  attribution while making up a fifth of the matrix, a threefold per-descriptor
  concentration over the interaction energy terms.
- Within that block, **apolar amino-acid chemistry takes 81 percent**. Leucine leads
  the whole representation at 0.261, then alanine at 0.151 and methionine at 0.089,
  all used in the direction in which more frame-averaged apolar contact raises the
  predicted potency.
- The leading term outside the block is the protein-ligand van der Waals energy, used
  in the physically expected direction.
- The ranking is stable: ten partitions against thirty agree at a rank correlation of
  0.969.

**The diagnostic that governs how far this can be read.** The descriptors carrying the
largest attributions are also the ones whose variation lies mostly between proteins
rather than within them, 75 percent for the leucine term and 77 percent for
methionine. A model leaning on them is partly reading protein context, which four
indicator columns alone predict at 0.475. The descriptors whose variation is mostly
within a target rank immediately below, glutamate among them, with the ligand angle
and dihedral energies and the protein-ligand electrostatic term. The representation
carries both, and the terms that distinguish compounds against one protein are
present but smaller.

Because the descriptor sums interaction types before aggregating by amino-acid
identity, an attribution to a residue type identifies an **amino-acid chemistry**,
never a sequence position or an interaction type. The protein-metal van der Waals
term refers to the metal ions added to the simulated systems rather than to any
protein-bound cofactor, so it reports dispersive contact with the ionic content of
the solvated box.

## Transfer to an unseen protein

The hardest test holds out a whole target, trains on the other three, and removes
from training every structure that also occurs in the held-out target. The learner
for each held-out target is chosen on the other three, so no target contributes to
choosing its own model. Transfer is three separate questions with different answers.

Simulation-derived representation, target by target:

| held-out target | R2 | R2 with the offset known | rank correlation | p after Holm |
| --- | ---: | ---: | ---: | ---: |
| MAPK1 | **+0.353** | +0.478 | **0.543** | **0.006** |
| TDP1 | -1.141 | +0.178 | **0.559** | **<0.001** |
| ESR1 | -4.789 | -1.054 | 0.333 | 0.19 |
| TP53 | -2.646 | -1.797 | -0.279 | 0.20 |

Absolute prediction is strongly target dependent, with MAPK1 the exception. Part of
the shortfall elsewhere is **calibration**: supplying the between-target offset
returns TDP1 to positive, and improves ESR1 and TP53 without accounting for them.
Because the offset is computed from the held-out potencies it locates where
information is retained rather than supplying a correction available in advance.
**Ranking** within the unseen target survives best.

Across representations, by median rank correlation on an unseen target:

| representation | median rank correlation | targets ordered significantly after Holm | targets beating the training mean |
| --- | ---: | --- | --- |
| Simulation derived | **0.438** | **2 of 4** | 4 of 4 |
| PaDEL | 0.272 | 0 of 4 | 2 of 4 |
| Quantum chemical | 0.121 | 0 of 4 | 3 of 4 |
| PyDescriptor | -0.083 | 0 of 4 | 3 of 4 |

Only the representation computed from the bound complex carries information that
demonstrably reaches a protein it was not trained on. The bottom two exchange places
relative to the resampling ranking: a representation can rank third on interpolation
and carry nothing to a new target.

**Prioritizing compounds and predicting their potencies are different problems.**
This work supports the first and not the second.

## Descriptor variable lists

`data/descriptors/` gives the exact membership of every representation, so the
reduction can be checked rather than taken on trust.

| file | contents |
| --- | --- |
| `full_272_variables.csv` | all 272 columns with their block |
| `core_89_variables.csv` | the 89 simulation-derived columns, block, range, and whether each survives into the compact subset with the reason for removal |
| `compact_56_variables.csv` | the 56 purely trajectory-derived columns |
| `representation_summary.csv` | one row per representation |

The 56-column subset is 89 minus 30 constant columns, minus 2 array-shape artifacts,
minus the docking score. **Every criterion is a property of the feature or its
provenance; none uses the outcome**, so the subset needs no correction for selection.

## Descriptor computation

The per-residue interaction block is the part of the representation with no
ligand-only counterpart. For every simulation frame, each contact between the ligand
and a protein residue is classified into one of five types, weighted by a
representative energy for that type, and accumulated by the amino-acid identity of
the residue:

```
F(r) = (1/N) * sum over frames f, sum over interaction types k of  e(k) * n(r,k,f)
```

with N the number of frames, k running over hydrogen bonds, cation pi contacts,
hydrophobic contacts, ionic interactions and water bridges, e(k) the adopted energy
in kcal per mole, and n(r,k,f) the number of distinct residues of type r making a
contact of type k in frame f. Counting distinct residues rather than atom pairs
stops one contact involving several nearby atoms from being counted several times.
The adopted energies are descriptive weights set from approximate literature values
for each interaction type, not measured binding energies, and they are applied as
fixed constants that are never fitted. Geometric criteria, adopted energies and the
published value behind each weight are in `docs/INTERACTION_ENERGY_REFERENCES.md`;
the extraction is `src/feature_extraction/ligand_protein_interaction_forces.py`.

Structural keys are computed with `src/maccs_fix.py`, which reads each molecule from
its mol2 file, falls back through a documented parse chain for structures that resist
full sanitization, and verifies that the keys are identical for every pair of rows
holding the same canonical structure before returning. The verified block is in
`results/benchmark/maccs_recomputed.csv` and is the block used in every analysis
here.

## Reproducing

```bash
pip install -r requirements.txt

python src/robust.py --datasets md_core89 padel mol2desc dft --inner group --out grouped/robust.csv
python src/ablation.py                 # the representation progression and baselines
python src/loto.py --share drop        # transfer to an unseen target
python src/ceiling.py                  # the bound imposed by recurring structures
python src/permute.py                  # y scrambling with the pipeline held fixed
python src/descriptor_lists.py         # the variable lists in data/descriptors
python src/validate_final.py           # completeness, pairing, leakage, determinism

# the thirty-partition extension and the three reliability analyses
python src/reanalysis_v7.py            # thirty partitions, corrected intervals, equivalence
python src/nested_v7.py                # fully nested selection, from the stored fits
python src/applicability_v7.py         # applicability domain, per held-out prediction
python src/learning_curve_v7.py        # learning curves and the fitted ceiling
python src/shap_compact56.py           # held-out attribution for the 56-column subset

# Extended analyses: target-bias ablations, weight sensitivity, diversity, MD stability, equations, and figures
python src/target_bias_and_weight_sensitivity.py   # Target-bias ablations, residualized skill, within-target CV & unweighted contact sensitivity
python src/chemical_diversity_and_collinearity.py  # Murcko/ECFP4/MACCS chemical diversity, Compact56 VIF/collinearity, Table S1 counts & saved 30 splits
python src/md_trajectory_stability.py              # 50 vs. 100 ns t-tests, 4-target split-half RMSD & total-energy/TDP1 repeat stability
python src/worked_equations.py                     # Worked numerical calculations & companion CSVs for Equations 1-6 (Appendix S1)
python src/generate_figures.py                     # Publication-quality 600 dpi multipanel PNG + vector PDF figures (Figs. 1, 8, S1-S3)
```

## Supplementary Analyses (`results/supplementary/`, `docs/desmond_protocol/`)

| Component | Repository Path | Key Findings |
| --- | --- | --- |
| Unweighted Contact-Count Sensitivity | `results/supplementary/unweighted_contacts_*.csv` | Setting `ε(k) = 1.0` uniformly yields identical nested `R²` (`0.7522` vs `0.7522`, NB `p = 0.740`; Compact56 `0.6987` vs `0.6987`, `p = 0.760`) and rank-invariant SHAP (`ρ = 1.0000`). |
| Chemical & Scaffold Diversity | `results/supplementary/chemical_diversity_summary.csv`, `murcko_scaffolds.csv`, `tanimoto_similarity_stats.csv` | 39 Bemis–Murcko scaffolds (30 singletons); 52.1% anthraquinone core (100% TP53, 84.6% ESR1, 69.0% MAPK1, 25.6% TDP1); median pairwise ECFP4 `0.133`, MACCS `0.383`. |
| Protein-Identity Bias Ablations | `results/supplementary/target_bias_ablations_*.csv` | `md_core89` (`0.752`) & `Compact56` (`0.699`) beat `PaDEL + ID` (`0.625`) on 26/30 & 24/30 splits; `residue12` (`0.686`) beats `Protein ID` (`0.397`, NB `p = 0.0202`). |
| Target Residualization & Within-Target CV | `results/supplementary/target_residualized_*.csv`, `within_target_cv_*.csv` | Leakage-free residualized skill over target mean: `Compact56` `+0.465` (NB `p = 0.0067`, 29/30 > 0), `no_residue44` `+0.423` (`p = 0.0084`), `PaDEL` `+0.226` (Wilcoxon `p = 6.0×10⁻⁶`). Within-target TDP1 OOF `R² = 0.520` (`ρ = 0.660`). |
| Verified MD Protocol & Stability | `docs/desmond_protocol/*.{msj,cfg}`, `results/supplementary/md_*.csv` | Schrödinger 2023-3 (`DESMOND/G 7.5.125`), `OPLS_2005`/`TIP3P`, 5-stage NPT relaxation, 50 ns NPT (300 K / 1.01325 bar); 50 vs. 100 ns `p ≥ 0.483`; split-half energy drift `≤ 0.015%`. |
| Compact56 Collinearity & VIF | `results/supplementary/compact56_*.csv` | Condition number `κ = 1.86×10⁴`, 117 pairs `|r| ≥ 0.70`, 41/56 VIF > 10 (median `34.9`), supporting non-causal block-level SHAP interpretation. |
| Saved 30-Partition Validation Splits | `results/supplementary/validation_splits_30.{json,csv}` | Exact train/test row and canonical-structure IDs for all 30 structure-disjoint outer partitions. |
| Worked Equation Calculations (Appendix S1) | `results/supplementary/worked_equations/` | `WORKED_EQUATIONS_SUMMARY.md` + 8 full-precision companion CSVs verifying `pIC50`, Eqs. 1–6, 5-NN AD, and learning-curve fits. |
| Publication Figure Generator | `src/generate_figures.py` | Regenerates all 600 dpi multipanel PNG and vector PDF figures (`Figure1_Workflow`, `Figure8_Bias_Ablation_Weights`, `FigureS1_Diversity_Reduction`, `FigureS2_Collinearity_VIF`, `FigureS3_MD_Stability`). |

`src/validate_final.py` is the gate: it checks that every cell is present exactly
once, that partitions are identical across representations, that grouped inner folds
leak zero rows, and that repeated runs reproduce exactly. Run it before believing any
number.

`src/nested_v7.py` refits nothing; it reads the inner and held-out scores already
recorded for every configuration and partition. `src/applicability_v7.py` and
`src/learning_curve_v7.py` assert that their refits reproduce the stored held-out
values before using them, and `src/learning_curve_v7.py --summarize-only` recomputes
the curve, the ceiling and the verdict from the stored fits without paying for them
again.

## Evaluation notes

- Partitions are disjoint by canonical structure at **every** level, including the
  inner folds used for hyperparameter selection. With ungrouped inner folds, 26 to 31
  validation rows per partition shared a structure with their own training fold.
- 122 rows contain only 94 distinct structures; 19 molecules were simulated against
  more than one target.
- Learner selection is made outside the data being scored at every level: on the
  inner folds of each training partition in the nested analysis, and on three targets
  of four in the transfer analysis.
- Medians are reported throughout. Of the 1 440 fits in the thirty-partition grid, 14
  diverged below minus ten, all from PaDEL and all from linear or kernel learners,
  none from tree ensembles.
- Paired comparisons use the Wilcoxon signed-rank test with Holm correction, and the
  Nadeau and Bengio correction for the dependence between overlapping partitions. The
  ratio of held-out to training rows contributes a term to the corrected standard
  error that does not fall as partitions are added, so added partitions sharpen the
  estimate of the difference without substituting for more systems.
- The permutation test holds the pipeline fixed at its selected hyperparameters;
  learner selection is not inside the null, which is stated rather than implied.
- Attribution is computed on held-out rows only, with each refit verified against the
  recorded held-out value before its attributions are used.

## Limitations

122 rows, 94 structures, four targets, one dominant chemical series. The design varies
representation and information together, since the simulation-derived set has access
to the protein and the comparison sets do not; each is evaluated as its authors
deliver it, which is the choice a practitioner faces. Claims are limited to
interpolation among these four systems and to relative ranking within a target. The
learning curves indicate that the binding constraint is the number of distinct
protein targets, so the experiment this work points to is a factorial design varying
protein access and dynamics independently across a wider panel of targets and
chemotypes.
