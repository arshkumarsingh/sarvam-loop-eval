# SciQ check (pre-registered: PREREGISTRATION.md)

Held-out groups: sciq_q_test, sciq_q_val, sciq_q_train. Reference: the mean of 6 plain replicates (baseline_r1, baseline_r2, baseline_r3, baseline_r4, baseline_r5, baseline_r6).

## Primary: all held-out questions

| candidate | replicates | n | ref | candidate | Δ pp | 95% CI (pp) | p | Holm p | confirmed |
|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| `block_anchor_k2_g0.5_L14-17` | 5 | 13679 | 90.14 | 90.92 | +0.77 | [+0.59, +0.95] | 1.02e-16 | 2.05e-16 | **yes** |
| `block_naive_k2_L12-15` | 5 | 13679 | 90.14 | 90.65 | +0.51 | [+0.33, +0.69] | 6.43e-08 | 6.43e-08 | **yes** |

## Per task (exploratory, uncorrected)

| candidate | task | n | Δ pp | 95% CI (pp) | p |
|---|---|---:|---:|---|---:|
| `block_anchor_k2_g0.5_L14-17` | sciq_q_test | 1000 | +0.42 | [-0.23, +1.06] | 0.214 |
| `block_anchor_k2_g0.5_L14-17` | sciq_q_val | 1000 | +0.37 | [-0.32, +1.03] | 0.282 |
| `block_anchor_k2_g0.5_L14-17` | sciq_q_train | 11679 | +0.84 | [+0.64, +1.04] | 1.03e-16 |
| `block_naive_k2_L12-15` | sciq_q_test | 1000 | +0.52 | [-0.17, +1.29] | 0.171 |
| `block_naive_k2_L12-15` | sciq_q_val | 1000 | +0.53 | [-0.09, +1.17] | 0.101 |
| `block_naive_k2_L12-15` | sciq_q_train | 11679 | +0.50 | [+0.31, +0.70] | 6.39e-07 |

## Calibration: plain runs against the other plain replicates

These should look like noise. `baseline` is the first run after the model loaded.

| run | n | Δ pp | 95% CI (pp) | p |
|---|---:|---:|---|---:|
| `baseline_r1` | 13679 | +0.19 | [-0.03, +0.44] | 0.111 |
| `baseline_r2` | 13679 | -0.02 | [-0.26, +0.23] | 0.84 |
| `baseline_r3` | 13679 | +0.03 | [-0.22, +0.27] | 0.821 |
| `baseline_r4` | 13679 | -0.17 | [-0.43, +0.07] | 0.164 |
| `baseline_r5` | 13679 | +0.17 | [-0.07, +0.42] | 0.171 |
| `baseline_r6` | 13679 | -0.19 | [-0.44, +0.05] | 0.125 |
| `baseline` | 13679 | +0.05 | [-0.20, +0.28] | 0.715 |

Smallest true effect this design detects 80% of the time (all held-out questions): `block_anchor_k2_g0.5_L14-17` 0.29 pp, `block_naive_k2_L12-15` 0.29 pp.
