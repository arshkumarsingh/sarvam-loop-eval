# Chat-format check (pre-registered: PREREGISTRATION.md)

Held-out groups: arc_chat, sciq_chat. Reference: the mean of 5 plain replicates (baseline_r1, baseline_r2, baseline_r3, baseline_r4, baseline_r5).

## Primary: all held-out questions

| candidate | replicates | n | ref | candidate | Δ pp | 95% CI (pp) | p | Holm p | confirmed |
|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| `block_anchor_k2_g0.5_L14-17_pp` | 5 | 17918 | 94.78 | 94.86 | +0.08 | [-0.06, +0.23] | 0.301 | 0.602 | no |
| `block_naive_k2_L12-15_pp` | 5 | 17918 | 94.78 | 94.80 | +0.02 | [-0.13, +0.18] | 0.819 | 0.819 | no |

## Per task (exploratory, uncorrected)

| candidate | task | n | Δ pp | 95% CI (pp) | p |
|---|---|---:|---:|---|---:|
| `block_anchor_k2_g0.5_L14-17_pp` | arc_chat | 4239 | +0.28 | [-0.05, +0.60] | 0.095 |
| `block_anchor_k2_g0.5_L14-17_pp` | sciq_chat | 13679 | +0.02 | [-0.15, +0.18] | 0.838 |
| `block_naive_k2_L12-15_pp` | arc_chat | 4239 | +0.12 | [-0.22, +0.45] | 0.493 |
| `block_naive_k2_L12-15_pp` | sciq_chat | 13679 | -0.01 | [-0.18, +0.16] | 0.88 |

## Calibration: plain runs against the other plain replicates

These should look like noise. `baseline` is the first run after the model loaded.

| run | n | Δ pp | 95% CI (pp) | p |
|---|---:|---:|---|---:|
| `baseline_r1` | 17918 | +0.09 | [-0.04, +0.22] | 0.196 |
| `baseline_r2` | 17918 | -0.06 | [-0.19, +0.08] | 0.384 |
| `baseline_r3` | 17918 | +0.04 | [-0.08, +0.16] | 0.545 |
| `baseline_r4` | 17918 | -0.07 | [-0.20, +0.07] | 0.327 |
| `baseline_r5` | 17918 | -0.00 | [-0.14, +0.13] | 0.967 |
| `baseline` | 17918 | -0.05 | [-0.18, +0.08] | 0.431 |

Smallest true effect this design detects 80% of the time (all held-out questions): `block_anchor_k2_g0.5_L14-17_pp` 0.24 pp, `block_naive_k2_L12-15_pp` 0.24 pp.
