# ARC check (pre-registered: PREREGISTRATION.md)

Held-out groups: arc_easy_train, arc_easy_val, arc_challenge_train, arc_challenge_val. Reference: the mean of 8 plain replicates (baseline_r1, baseline_r2, baseline_r3, baseline_r4, baseline_r5, baseline_r6, baseline_r7, baseline_r8).

## Primary: all held-out questions

| candidate | replicates | n | ref | candidate | Δ pp | 95% CI (pp) | p | Holm p | confirmed |
|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| `block_anchor_k2_g0.5_L14-17` | 8 | 4239 | 72.55 | 74.51 | +1.96 | [+1.51, +2.40] | 5.84e-17 | 5.84e-17 | **yes** |
| `block_naive_k2_L12-15` | 8 | 4239 | 72.55 | 74.65 | +2.10 | [+1.65, +2.55] | 8.53e-19 | 1.71e-18 | **yes** |

## Per task (exploratory, uncorrected)

| candidate | task | n | Δ pp | 95% CI (pp) | p |
|---|---|---:|---:|---|---:|
| `block_anchor_k2_g0.5_L14-17` | arc_easy_train | 2251 | +1.62 | [+1.07, +2.20] | 1.95e-08 |
| `block_anchor_k2_g0.5_L14-17` | arc_easy_val | 570 | +2.02 | [+0.81, +3.18] | 0.00107 |
| `block_anchor_k2_g0.5_L14-17` | arc_challenge_train | 1119 | +1.95 | [+0.99, +2.97] | 0.000114 |
| `block_anchor_k2_g0.5_L14-17` | arc_challenge_val | 299 | +4.39 | [+2.17, +6.73] | 0.000109 |
| `block_naive_k2_L12-15` | arc_easy_train | 2251 | +1.34 | [+0.80, +1.90] | 1.63e-06 |
| `block_naive_k2_L12-15` | arc_easy_val | 570 | +3.07 | [+1.89, +4.32] | 8.56e-07 |
| `block_naive_k2_L12-15` | arc_challenge_train | 1119 | +2.46 | [+1.41, +3.54] | 5.59e-06 |
| `block_naive_k2_L12-15` | arc_challenge_val | 299 | +4.64 | [+2.38, +6.94] | 5.95e-05 |

## Calibration: plain runs against the other plain replicates

These should look like noise. `baseline` is the first run after the model loaded.

| run | n | Δ pp | 95% CI (pp) | p |
|---|---:|---:|---|---:|
| `baseline_r1` | 4239 | +0.85 | [+0.19, +1.53] | 0.0167 |
| `baseline_r2` | 4239 | -0.07 | [-0.78, +0.61] | 0.854 |
| `baseline_r3` | 4239 | +0.01 | [-0.71, +0.71] | 0.97 |
| `baseline_r4` | 4239 | -0.20 | [-0.91, +0.52] | 0.582 |
| `baseline_r5` | 4239 | -0.07 | [-0.74, +0.66] | 0.853 |
| `baseline_r6` | 4239 | -0.04 | [-0.73, +0.63] | 0.909 |
| `baseline_r7` | 4239 | -0.42 | [-1.14, +0.32] | 0.251 |
| `baseline_r8` | 4239 | -0.07 | [-0.75, +0.60] | 0.849 |
| `baseline` | 4239 | -0.51 | [-1.21, +0.18] | 0.16 |

Smallest true effect this design detects 80% of the time (all held-out questions): `block_anchor_k2_g0.5_L14-17` 0.72 pp, `block_naive_k2_L12-15` 0.73 pp.
