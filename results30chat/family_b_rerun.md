# Sarvam-30B chat-format rerun (amendment 10) (pre-registered: PREREGISTRATION.md)

Held-out groups: arc_chat, sciq_chat. Reference: the mean of 4 plain replicates (baseline_r1, baseline_r2, baseline_r3, baseline_r4).

## Primary: all held-out questions

| candidate | replicates | n | ref | candidate | Δ pp | 95% CI (pp) | p | Holm p | confirmed |
|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| `block_anchor_k2_g0.5_L8-10_pp` | 4 | 17918 | 92.21 | 92.44 | +0.23 | [+0.01, +0.46] | 0.0504 | 0.098 | no |
| `block_naive_k2_L7-9_pp` | 3 | 17918 | 92.21 | 91.95 | -0.26 | [-0.51, +0.00] | 0.049 | 0.098 | no |

## Per task (exploratory, uncorrected)

| candidate | task | n | Δ pp | 95% CI (pp) | p |
|---|---|---:|---:|---|---:|
| `block_anchor_k2_g0.5_L8-10_pp` | arc_chat | 4239 | +0.57 | [+0.07, +1.06] | 0.0258 |
| `block_anchor_k2_g0.5_L8-10_pp` | sciq_chat | 13679 | +0.12 | [-0.14, +0.37] | 0.344 |
| `block_naive_k2_L7-9_pp` | arc_chat | 4239 | -0.26 | [-0.83, +0.31] | 0.374 |
| `block_naive_k2_L7-9_pp` | sciq_chat | 13679 | -0.26 | [-0.53, +0.02] | 0.0775 |

## Calibration: plain runs against the other plain replicates

These should look like noise. `baseline` is the first run after the model loaded.

| run | n | Δ pp | 95% CI (pp) | p |
|---|---:|---:|---|---:|
| `baseline_r1` | 17918 | +0.00 | [+0.00, +0.00] | 1 |
| `baseline_r2` | 17918 | +0.00 | [+0.00, +0.00] | 1 |
| `baseline_r3` | 17918 | +0.00 | [+0.00, +0.00] | 1 |
| `baseline_r4` | 17918 | +0.00 | [+0.00, +0.00] | 1 |
| `baseline` | 17918 | +0.00 | [+0.00, +0.00] | 1 |

Smallest true effect this design detects 80% of the time (all held-out questions): `block_anchor_k2_g0.5_L8-10_pp` 0.36 pp, `block_naive_k2_L7-9_pp` 0.40 pp.
