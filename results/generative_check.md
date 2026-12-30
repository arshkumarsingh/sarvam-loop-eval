# Generative check (pre-registered: PREREGISTRATION.md)

Held-out groups: gsm8k_platinum_cot_zeroshot, minerva_math500, ifeval. Reference: the mean of 2 plain replicates (baseline_r1, baseline_r2).

## Primary: all held-out questions

| candidate | replicates | n | ref | candidate | Δ pp | 95% CI (pp) | p | Holm p | confirmed |
|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| `block_anchor_k2_g0.5_L14-17_pp` | 2 | 2250 | 86.29 | 85.24 | -1.04 | [-1.91, -0.20] | 0.0194 | 0.0388 | no |
| `block_naive_k2_L12-15_pp` | 2 | 2250 | 86.29 | 85.58 | -0.71 | [-1.58, +0.16] | 0.101 | 0.101 | no |

## Per task (exploratory, uncorrected)

| candidate | task | n | Δ pp | 95% CI (pp) | p |
|---|---|---:|---:|---|---:|
| `block_anchor_k2_g0.5_L14-17_pp` | gsm8k_platinum_cot_zeroshot | 1209 | -1.45 | [-2.61, -0.37] | 0.0103 |
| `block_anchor_k2_g0.5_L14-17_pp` | minerva_math500 | 500 | -0.90 | [-3.10, +1.40] | 0.452 |
| `block_anchor_k2_g0.5_L14-17_pp` | ifeval | 541 | -0.28 | [-1.85, +1.39] | 0.729 |
| `block_naive_k2_L12-15_pp` | gsm8k_platinum_cot_zeroshot | 1209 | -0.17 | [-1.24, +0.95] | 0.763 |
| `block_naive_k2_L12-15_pp` | minerva_math500 | 500 | -2.30 | [-4.60, -0.10] | 0.0504 |
| `block_naive_k2_L12-15_pp` | ifeval | 541 | -0.46 | [-1.94, +1.02] | 0.535 |

## Calibration: plain runs against the other plain replicates

These should look like noise. `baseline` is the first run after the model loaded.

| run | n | Δ pp | 95% CI (pp) | p |
|---|---:|---:|---|---:|
| `baseline_r1` | 2250 | -0.31 | [-1.42, +0.84] | 0.595 |
| `baseline_r2` | 2250 | +0.31 | [-0.84, +1.42] | 0.595 |
| `baseline` | 2250 | -0.02 | [-0.98, +0.96] | 0.964 |

Smallest true effect this design detects 80% of the time (all held-out questions): `block_anchor_k2_g0.5_L14-17_pp` 1.38 pp, `block_naive_k2_L12-15_pp` 1.34 pp.
