# Reasoning check (pre-registered: PREREGISTRATION.md)

Held-out groups: musr, agieval_lsat, mmlu_pro_fresh, agieval_math, mathqa, anli. Reference: the mean of 2 plain replicates (baseline_r1, baseline_r2).

## Primary: all held-out questions

| candidate | replicates | n | ref | candidate | Δ pp | 95% CI (pp) | p | Holm p | confirmed |
|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| `block_anchor_k2_g0.5_L14-17_pp` | 2 | 13646 | 49.85 | 50.16 | +0.32 | [-0.17, +0.79] | 0.195 | 0.195 | no |
| `block_naive_k2_L12-15_pp` | 2 | 13646 | 49.85 | 48.90 | -0.95 | [-1.47, -0.46] | 0.000176 | 0.000351 | no |

## Per task (exploratory, uncorrected)

| candidate | task | n | Δ pp | 95% CI (pp) | p |
|---|---|---:|---:|---|---:|
| `block_anchor_k2_g0.5_L14-17_pp` | musr | 756 | +0.46 | [-1.72, +2.58] | 0.663 |
| `block_anchor_k2_g0.5_L14-17_pp` | agieval_lsat | 1009 | +0.84 | [-1.04, +2.63] | 0.39 |
| `block_anchor_k2_g0.5_L14-17_pp` | mmlu_pro_fresh | 5222 | -0.94 | [-1.68, -0.26] | 0.00972 |
| `block_anchor_k2_g0.5_L14-17_pp` | agieval_math | 474 | +0.32 | [-2.95, +3.48] | 0.856 |
| `block_anchor_k2_g0.5_L14-17_pp` | mathqa | 2985 | +1.41 | [+0.28, +2.53] | 0.0125 |
| `block_anchor_k2_g0.5_L14-17_pp` | anli | 3200 | +1.14 | [+0.19, +2.08] | 0.0158 |
| `block_naive_k2_L12-15_pp` | musr | 756 | +0.86 | [-1.32, +3.17] | 0.449 |
| `block_naive_k2_L12-15_pp` | agieval_lsat | 1009 | -1.14 | [-3.17, +0.94] | 0.289 |
| `block_naive_k2_L12-15_pp` | mmlu_pro_fresh | 5222 | -0.23 | [-0.97, +0.48] | 0.531 |
| `block_naive_k2_L12-15_pp` | agieval_math | 474 | -1.37 | [-4.96, +1.90] | 0.445 |
| `block_naive_k2_L12-15_pp` | mathqa | 2985 | +0.54 | [-0.57, +1.66] | 0.344 |
| `block_naive_k2_L12-15_pp` | anli | 3200 | -3.80 | [-4.78, -2.81] | 6.95e-14 |

## Calibration: plain runs against the other plain replicates

These should look like noise. `baseline` is the first run after the model loaded.

| run | n | Δ pp | 95% CI (pp) | p |
|---|---:|---:|---|---:|
| `baseline_r1` | 13646 | -0.09 | [-0.66, +0.50] | 0.765 |
| `baseline_r2` | 13646 | +0.09 | [-0.50, +0.66] | 0.765 |
| `baseline` | 13646 | +0.17 | [-0.32, +0.65] | 0.502 |

Smallest true effect this design detects 80% of the time (all held-out questions): `block_anchor_k2_g0.5_L14-17_pp` 0.75 pp, `block_naive_k2_L12-15_pp` 0.78 pp.
