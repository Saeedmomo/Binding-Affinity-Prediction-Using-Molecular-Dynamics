# Worked Numerical Calculations for Manuscript Equations

## Eq. 1 — Per-Residue Descriptor (Row 0: `1SJ0-anthra-Active10th`, ESR1)

| Residue   |   Weighted F(r) (kcal/mol) |   Adopted weight e(k) |   Implied mean contacts/frame |
|:----------|---------------------------:|----------------------:|------------------------------:|
| LEU       |                      18.71 |                   1.5 |                       12.4733 |
| VAL       |                      17.1  |                   1.5 |                       11.4    |
| ASP       |                      11.29 |                   4   |                        2.8225 |
| GLU       |                      10.76 |                   4   |                        2.69   |
| PHE       |                       2.13 |                   1.5 |                        1.42   |
| TRP       |                       1.9  |                   1.5 |                        1.2667 |
| ARG       |                       1.15 |                   4   |                        0.2875 |

## pIC50 Conversion Example (`1SJ0-anthra-Active10th`)

- Measured IC50 ≈ 2.4337 uM = 2.433700e-06 M → pIC50 = -log10(2.433700e-06) = **5.613733**.

## Eq. 2 — Held-Out R² (Partition 0, `md_core89`, nested choice `raw gbr`, n_test=33)

- Partition mean $\bar{y} = 5.683784$, $SSE = 12.685701$, $SST = 59.030730$, $R^2 = 1 - 12.685701/59.030730 = \mathbf{0.785100}$ (stored: 0.785100).

## Eq. 4 — Nadeau–Bengio Corrected t-Statistic & 95% CI (30 Nested Splits: MD vs. PaDEL)

- $n = 30$, $df = 29$, realized median $n_{\text{test}}/n_{\text{train}} = 0.340659$

- $\bar{d} = 0.304373$, $s_d^2 = 0.033644$, $SE_{\text{NB}} = \sqrt{(1/30 + 0.340659) \cdot 0.033644} = 0.112172$

- $t = 0.304373 / 0.112172 = \mathbf{2.7134}$, $p = \mathbf{0.011087}$, $t_{0.975,29} = 2.0452$, 95% CI = **[`0.0750`, `0.5338`]**.

## Eq. 3 — Holm Step-Down Correction (Table 7 LOTO Targets)

| Target   |   Spearman_rho |   raw_p |   rank_i |   multiplier_m_minus_i_plus_1 |   step_p |   holm_p |
|:---------|---------------:|--------:|---------:|------------------------------:|---------:|---------:|
| TDP1     |          0.559 |  0.0001 |        1 |                             4 |   0.0004 |   0.0004 |
| MAPK1    |          0.543 |  0.002  |        2 |                             3 |   0.006  |   0.006  |
| ESR1     |          0.333 |  0.0964 |        3 |                             2 |   0.1928 |   0.1928 |
| TP53     |         -0.279 |  0.1972 |        4 |                             1 |   0.1972 |   0.1972 |

## Eq. 5 & 6 — Analytical Structure-Constant Ceiling & Within-Structure Variance Null

- $SS_{\text{total}} = 219.840909$, $SS_{\text{within}} = 24.741814$ across $r = 19$ recurring structures ($m = 47$ rows).

- Pooled ceiling $R^2_{\max} = 1 - 24.741814/219.840909 = \mathbf{0.887456}$, RMSE floor $= \sqrt{24.741814/122} = \mathbf{0.4503}$.

- Unrelated-column null $\rho_0 = (m - r)/(n - 1) = (47 - 19) / 121 = \mathbf{0.231405}$.

## Applicability Domain (5-NN Euclidean) & Learning Curve Supporting Examples

- Saved worked 5-NN applicability-domain rows to `eq7_applicability_domain_example.csv` (from `ad_per_compound.csv`, n_total=244).

- Saved inverse power-law learning-curve points & fitted parameters to `eq8_learning_curve_points.csv` and `eq8_learning_curve_fit.csv`.
