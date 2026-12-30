# Held-out confirmation (pre-registered: PREREGISTRATION.md)

Held-out groups: bbh_holdout, arc_easy, piqa, winogrande. Reference: the mean of 3 plain replicates (baseline_r1, baseline_r2, baseline_r3).

## Primary: all held-out questions

| candidate | replicates | n | ref | candidate | Δ pp | 95% CI (pp) | p | Holm p | confirmed |
|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| `block_anchor_k2_g0.5_L14-17` | 2 | 8742 | 75.33 | 75.07 | -0.27 | [-0.82, +0.27] | 0.342 | 0.684 | no |
| `block_naive_k2_L12-15` | 2 | 8742 | 75.33 | 75.25 | -0.08 | [-0.64, +0.48] | 0.775 | 0.775 | no |

## Secondary: reasoning (BBH-14) and knowledge (ARC-Easy, PIQA, WinoGrande)

| candidate | scope | n | Δ pp | 95% CI (pp) | p | Holm p |
|---|---|---:|---:|---|---:|---:|
| `block_anchor_k2_g0.5_L14-17` | reasoning | 3261 | -0.96 | [-1.98, -0.02] | 0.0578 | 0.173 |
| `block_anchor_k2_g0.5_L14-17` | knowledge | 5481 | +0.15 | [-0.49, +0.79] | 0.657 | 0.657 |
| `block_naive_k2_L12-15` | reasoning | 3261 | -1.11 | [-2.19, -0.04] | 0.0373 | 0.149 |
| `block_naive_k2_L12-15` | knowledge | 5481 | +0.53 | [-0.10, +1.15] | 0.108 | 0.215 |

## Per task (exploratory, uncorrected)

| candidate | task | n | Δ pp | 95% CI (pp) | p |
|---|---|---:|---:|---|---:|
| `block_anchor_k2_g0.5_L14-17` | bbh_holdout | 3261 | -0.96 | [-1.98, -0.02] | 0.0578 |
| `block_anchor_k2_g0.5_L14-17` | arc_easy | 2376 | +1.19 | [+0.34, +2.02] | 0.00354 |
| `block_anchor_k2_g0.5_L14-17` | piqa | 1838 | +0.15 | [-0.90, +1.18] | 0.786 |
| `block_anchor_k2_g0.5_L14-17` | winogrande | 1267 | -1.80 | [-3.50, -0.05] | 0.0485 |
| `block_naive_k2_L12-15` | bbh_holdout | 3261 | -1.11 | [-2.19, -0.04] | 0.0373 |
| `block_naive_k2_L12-15` | arc_easy | 2376 | +1.27 | [+0.49, +2.05] | 0.0017 |
| `block_naive_k2_L12-15` | piqa | 1838 | -0.18 | [-1.25, +0.86] | 0.738 |
| `block_naive_k2_L12-15` | winogrande | 1267 | +0.17 | [-1.58, +1.91] | 0.851 |

## Calibration: plain runs against the other plain replicates

These should look like noise. `baseline` is the first run after the model loaded.

| run | n | Δ pp | 95% CI (pp) | p |
|---|---:|---:|---|---:|
| `baseline_r1` | 8742 | -0.08 | [-0.67, +0.54] | 0.802 |
| `baseline_r2` | 8742 | -0.23 | [-0.89, +0.38] | 0.46 |
| `baseline_r3` | 8742 | +0.31 | [-0.27, +0.94] | 0.318 |
| `baseline` | 8742 | -0.27 | [-0.83, +0.30] | 0.369 |

Smallest true effect this design detects 80% of the time (all held-out questions): `block_anchor_k2_g0.5_L14-17` 0.86 pp, `block_naive_k2_L12-15` 0.88 pp.
