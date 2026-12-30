# Sarvam-30B family B (chat format, CUDA graphs) (pre-registered: PREREGISTRATION.md)

Held-out groups: arc_chat, sciq_chat. Reference: the mean of 4 plain replicates (baseline_r1, baseline_r2, baseline_r3, baseline_r4).

## Primary: all held-out questions

| candidate | replicates | n | ref | candidate | Δ pp | 95% CI (pp) | p | Holm p | confirmed |
|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| `block_anchor_k2_g0.5_L8-10_pp` | 3 | 17918 | 16.24 | 18.48 | +2.24 | [+1.95, +2.52] | 1.83e-52 | 1.83e-52 | **yes** |
| `block_naive_k2_L7-9_pp` | 3 | 17918 | 16.24 | 18.93 | +2.69 | [+2.37, +3.00] | 1.72e-67 | 3.44e-67 | **yes** |

## Per task (exploratory, uncorrected)

| candidate | task | n | Δ pp | 95% CI (pp) | p |
|---|---|---:|---:|---|---:|
| `block_anchor_k2_g0.5_L8-10_pp` | arc_chat | 4239 | +1.60 | [+1.04, +2.19] | 4.69e-08 |
| `block_anchor_k2_g0.5_L8-10_pp` | sciq_chat | 13679 | +2.43 | [+2.11, +2.78] | 7.88e-47 |
| `block_naive_k2_L7-9_pp` | arc_chat | 4239 | +2.81 | [+2.19, +3.47] | 4.38e-19 |
| `block_naive_k2_L7-9_pp` | sciq_chat | 13679 | +2.65 | [+2.29, +3.00] | 3.22e-50 |

## Calibration: plain runs against the other plain replicates

These should look like noise. `baseline` is the first run after the model loaded.

| run | n | Δ pp | 95% CI (pp) | p |
|---|---:|---:|---|---:|
| `baseline_r1` | 17918 | +0.00 | [+0.00, +0.00] | 1 |
| `baseline_r2` | 17918 | +0.00 | [+0.00, +0.00] | 1 |
| `baseline_r3` | 17918 | +0.00 | [+0.00, +0.00] | 1 |
| `baseline_r4` | 17918 | +0.00 | [+0.00, +0.00] | 1 |
| `baseline` | 17918 | +0.00 | [+0.00, +0.00] | 1 |

Smallest true effect this design detects 80% of the time (all held-out questions): `block_anchor_k2_g0.5_L8-10_pp` 0.45 pp, `block_naive_k2_L7-9_pp` 0.48 pp.
