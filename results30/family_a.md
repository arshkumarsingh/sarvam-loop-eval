# Sarvam-30B family A (likelihood) (pre-registered: PREREGISTRATION.md)

Held-out groups: arc_easy_train, arc_easy_val, arc_challenge_train, arc_challenge_val, sciq_q_test, sciq_q_val, sciq_q_train. Reference: the mean of 3 plain replicates (baseline_r1, baseline_r2, baseline_r3).

## Primary: all held-out questions

| candidate | replicates | n | ref | candidate | Δ pp | 95% CI (pp) | p | Holm p | confirmed |
|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| `block_anchor_k2_g0.5_L8-10` | 2 | 17918 | 78.30 | 74.47 | -3.82 | [-4.21, -3.44] | 1.42e-85 | 1.42e-85 | no |
| `block_naive_k2_L7-9` | 2 | 17918 | 78.30 | 70.02 | -8.27 | [-8.77, -7.81] | 4.5e-251 | 9e-251 | no |

## Per task (exploratory, uncorrected)

| candidate | task | n | Δ pp | 95% CI (pp) | p |
|---|---|---:|---:|---|---:|
| `block_anchor_k2_g0.5_L8-10` | arc_easy_train | 2251 | -5.11 | [-6.35, -3.86] | 3.39e-15 |
| `block_anchor_k2_g0.5_L8-10` | arc_easy_val | 570 | -5.79 | [-8.07, -3.51] | 1.55e-06 |
| `block_anchor_k2_g0.5_L8-10` | arc_challenge_train | 1119 | -3.31 | [-5.18, -1.34] | 0.000526 |
| `block_anchor_k2_g0.5_L8-10` | arc_challenge_val | 299 | -2.34 | [-6.02, +1.67] | 0.223 |
| `block_anchor_k2_g0.5_L8-10` | sciq_q_test | 1000 | -3.30 | [-4.80, -1.90] | 4.7e-06 |
| `block_anchor_k2_g0.5_L8-10` | sciq_q_val | 1000 | -3.70 | [-5.20, -2.30] | 4.42e-07 |
| `block_anchor_k2_g0.5_L8-10` | sciq_q_train | 11679 | -3.62 | [-4.04, -3.19] | 6.31e-57 |
| `block_naive_k2_L7-9` | arc_easy_train | 2251 | -9.06 | [-10.48, -7.60] | 4.17e-33 |
| `block_naive_k2_L7-9` | arc_easy_val | 570 | -11.40 | [-14.21, -8.42] | 3.72e-14 |
| `block_naive_k2_L7-9` | arc_challenge_train | 1119 | -5.63 | [-7.69, -3.57] | 6.28e-08 |
| `block_naive_k2_L7-9` | arc_challenge_val | 299 | -6.02 | [-9.70, -2.01] | 0.00236 |
| `block_naive_k2_L7-9` | sciq_q_test | 1000 | -7.20 | [-9.00, -5.50] | 2.62e-15 |
| `block_naive_k2_L7-9` | sciq_q_val | 1000 | -9.00 | [-11.00, -7.00] | 5.05e-19 |
| `block_naive_k2_L7-9` | sciq_q_train | 11679 | -8.31 | [-8.87, -7.71] | 6.96e-173 |

## Calibration: plain runs against the other plain replicates

These should look like noise. `baseline` is the first run after the model loaded.

| run | n | Δ pp | 95% CI (pp) | p |
|---|---:|---:|---|---:|
| `baseline_r1` | 17918 | +0.00 | [+0.00, +0.00] | 1 |
| `baseline_r2` | 17918 | +0.00 | [+0.00, +0.00] | 1 |
| `baseline_r3` | 17918 | +0.00 | [+0.00, +0.00] | 1 |
| `baseline` | 17918 | +0.00 | [+0.00, +0.00] | 1 |

Smallest true effect this design detects 80% of the time (all held-out questions): `block_anchor_k2_g0.5_L8-10` 0.60 pp, `block_naive_k2_L7-9` 0.75 pp.
