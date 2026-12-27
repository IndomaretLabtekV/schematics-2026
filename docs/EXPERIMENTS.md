# Experiment Log

This document condenses the 45 experiment families run during **NPC DSC 2026 (Schematics ITS — Bird Chirp Open-Set Classification)** into the core findings, ablations, rejected branches, and a post-mortem of the Public-to-Private leaderboard gap.

## 1. Data Forensics & Constraints

| Finding | Evidence | Design Impact |
| --- | --- | --- |
| Only 14 independent recording sources | Duplicate-call audit merged Kutilang sources `81b28e` and `0d9c30` (15 raw groups → 14 components). Random split F1 `0.882` vs source-grouped `0.798`. | All cross-validation and LOGO distance references split by source component. |
| Severe class imbalance (13.5×) | 1,124 Bondol Jawa, 619 Kutilang, 83 Cendrawasih (only 4 sources). | Balanced class weights in logistic regression + Cendrawasih prior offset `β = -3.25`. |
| Weak Cendrawasih SNR | Median proxy SNR `7.5 dB` and `91%` silent frames (vs `10.3–10.8 dB` for Bondol/Kutilang). | Cendrawasih is the dominant error mode; dedicated veto/recovery checks tested. |
| Perch rarely predicts target species directly | Exact target top-1 rate: `0.0%` Bondol Jawa (`Lonchura leucogastroides`), `7.2%` Cendrawasih, `42.5%` Kutilang. | Use the full 9,706-species bird logit vector `R` as a similarity fingerprint, plus genus proxy for `Lonchura`. |
| Content shift rather than recording-condition shift | Adversarial validation AUC `0.80` on spectral content vs `0.51` on recording conditions; `<500 Hz` rumble appears evenly (`20–29%`) across all classes and test. | Reject unseen species via distance in Perch label space rather than acoustic denoising. |

## 2. Validation Protocol

Every configuration was evaluated on a **source-grouped nested cross-validation** protocol:

- **Splits**: 3 seeds × 4 source-grouped folds per class.
- **Scenarios**: 1 closed-set **Known** scenario (all 3 species active) + 3 **Leave-One-Class-Out (LOCO)** open-set proxy scenarios (one species held out from training and relabeled `Unknown` only at scoring time) = **48 contexts**.
- **Leakage controls**: `C_LR`, Cendrawasih offset `β`, LOGO distance references, graph radius `τ`, pseudo-label seeds, and student heads are all refit inside each outer training partition. Evaluation clips are used without labels, matching test-time inference.
- **Uncertainty**: Paired 95% bootstrap confidence intervals over the 14 independent source components (2,000 resamples).

## 3. Component Progression & Ablation

| Stage | Configuration | Nested Known F1 | Open-Set Proxy F1 | Public LB |
| --- | --- | ---: | ---: | ---: |
| 1 | kNN on Perch embeddings `E` | — | — | 0.67902 |
| 2 | kNN on Perch bird-logit space `R` | — | — | 0.75469 |
| 3 | Logistic head on `H = [E, R]` + LOGO margin + offset + genus proxy (`v5`) | — | — | 0.75349 |
| 4 | + Test kNN-5 neighbor consistency (`v6`, clean baseline) | 0.9230 | 0.7954 | 0.77339 |
| 5 | + Per-class rejection thresholds `α_B / α_C / α_K` (`v10`) | 0.9256 | 0.7817 | 0.77614 |
| 6 | + Student `Q` Cendrawasih veto + parrot-genus veto (`v11`) | 0.9263 | **0.8246** | 0.87513 |
| 7 | + Restore `α_B = 0.05` (`v12`) | 0.9235 | 0.8136 | 0.87729 |
| 8 | + Cendrawasih distance-corroborated recovery (`v15` → `v17`) | 0.9261 | 0.8139 | 0.90253 |
| 9 | + Source-balanced student veto `Q_s` (`v19`) | 0.9260 | 0.8137 | 0.90822 |
| 10 | + Dual-view `R` & `E` acceptance (`v23`) | 0.9263 | 0.8126 | 0.91126 |
| 11 | + Uniform Unknown-seed weighting `Q_u` (`v27`) | 0.9263 | 0.8124 | 0.91429 |
| **12** | **PRISMA (`v30`): + restricted genus proxy (`L. striata` → `Unknown`)** | **0.9263** | **0.8124** | **0.91429** |

**Final Private LB (PRISMA):** `0.71164`.

## 4. Alternatives Tested & Rejected

### Alternative Backbones & Classifiers
- **MLP head on `E`**: `0.855` closed-set F1 vs `0.893` for regularized logistic regression on `E` (overfits 14 sources).
- **BirdSet ConvNeXt-Base (XCL)**: `0.789` LOCO F1 vs `0.900` for Perch 2.0 on the same protocol; adding BirdSet features to `H` gave only `+0.005` closed-set F1.
- **BirdNET v2.4 (ONNX, 48 kHz)**: `0.695` LOCO F1 vs `0.813` for Perch 2.0.
- **Novelty space comparison**: kNN distance in bird-logit space `R` reached `0.964` LOCO novelty AUROC vs `0.836` in embedding space `E`.

### Audio Preprocessing & Representation Perturbations
All preprocessing alternatives were evaluated under the same nested protocol and verified against the full PRISMA chain:

| Variant | Nested Known Δ [95% CI] | Open-Set Proxy Δ [95% CI] | Full-Chain Public LB | Decision |
| --- | --- | --- | ---: | --- |
| All 5 s windows (control) | `0.9256` (baseline) | `0.7963` (baseline) | **0.91429** | Kept |
| Drop silent windows (energy) | `−0.0064 [−0.0161, −0.0014]` | `−0.0056 [−0.0141, +0.0032]` | — | Rejected |
| Perch bird-presence window gate | `−0.0044 [−0.0138, +0.0009]` | `−0.0081 [−0.0170, +0.0048]` | — | Rejected |
| Single most-active window crop | `−0.0020 [−0.0073, +0.0194]` | `−0.0178 [−0.0351, −0.0027]` | — | Rejected |
| 400 Hz high-pass filter (`v34`) | `+0.0009 [−0.0105, +0.0056]` | `+0.0063 [−0.0007, +0.0128]` | `0.87404` | Rejected |
| Two-view avg: raw + high-pass (`v31`) | `+0.0008 [−0.0114, +0.0056]` | `+0.0057 [+0.0008, +0.0099]` | `0.88045` | Rejected |
| Shifted-window TTA (`v33`) | `−0.0009 [−0.0105, +0.0013]` | `+0.0200 [+0.0057, +0.0326]` | `0.88489` | Rejected |
| Spectral gating / INLP denoising | Worse on early log-mel (`0.778` vs `0.798`) | — | — | Rejected |

### Outlier Exposure & Threshold Variants
- **Speed-perturbed Outlier Exposure (`v9`)**: Creating synthetic `Unknown` negatives via 3/2× and 2/3× time-stretching boosted the nested open-set proxy to `0.8575`, but rejected 79 additional test clips and dropped Public LB to `0.71146`.
- **Broad Bondol student veto (`v14`)**: Dropped Public LB from `0.87729` to `0.85223`.
- **Loose Bondol recovery (`v18` / `v32`)**: Improved nested proxy (`+0.0107`), but dropped Public LB (`0.89985` / `0.91157`).

## 5. Post-Mortem: Public (`0.91429`) vs. Private (`0.71164`)

The large gap between Public LB (`0.91429`) and Private LB (`0.71164`) is consistent with three structural risks that were already flagged during validation:

1. **Leaderboard-informed overfitting (`+0.104` Public jump).** Before LB-guided rules (`v6`), local open-set validation (`0.7954`) tracked Public LB (`0.77339`) closely. Only Stage 6 (Cendrawasih student veto) improved both local proxy (`+0.043`) and Public LB (`+0.099`) simultaneously. Stages 8–11 modified 1–3 clips at a time with negligible local gain (`<0.003`), calibrating tightly to the 30% public subset without transferring to the 70% private split.
2. **Private-only taxonomic block (`Lonchura striata`, 56 clips).** Fifty-six test clips formed a single tight cluster predicted as `Lonchura striata` by Perch (and corroborated by BirdSet and BirdNET). All 56 clips fell inside the private split (`v27` and `v30` produced identical `0.91429` Public LB). Pre-close sensitivity simulations estimated a `±0.08` private Macro F1 swing from this single source block alone.
3. **Source-level domain shift & representation fragility.** With only 14 independent training sources (and only 4 for Cendrawasih, giving a local Cendrawasih F1 confidence interval of `[0.15, 0.95]`), unseen private recording sources dominate error. Every minor representation perturbation (`v31`, `v33`, `v34`) also dropped Public LB by `0.029–0.040`, confirming that the late-stage rule thresholds were brittle under domain shift.

## 6. Files Excluded from This Repository

This is a curated portfolio version of the competition workspace. Raw competition audio, Perch feature caches (`.npz`), bulky OOF/round audit dumps, local execution snapshots, leaderboard probing scripts, intermediate notebooks (`v1`–`v34`), and internal session handoff notes are intentionally excluded.
