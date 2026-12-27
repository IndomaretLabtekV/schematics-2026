# NPC DSC 2026 (Schematics ITS) — Open-Set Bird Audio Classification

Solution by team **IndomaretLabtekV** for the [NPC Data Science Competition (Schematics 2026)](https://www.kaggle.com/competitions/schematics-2026), organized by ITS (Institut Teknologi Sepuluh Nopember).

The task is four-class open-set bird audio classification from field recordings: distinguish **Bondol Jawa**, **Cendrawasih**, and **Kutilang**, while rejecting unseen species as **`Unknown`** despite having zero labeled `Unknown` training clips. Our submitted method, **PRISMA** (*Perch-label Representation with Iterative Self-training and Margin-based Abstention*), pairs a frozen **Google Perch 2.0** bioacoustic encoder with source-calibrated distance abstention, neighbor consistency, and gated iterative self-training.

| Evaluation | Metric | Score |
| --- | --- | ---: |
| Nested Source-Grouped CV (Known, 3-class) | Macro F1 ↑ | **0.9263** ± 0.0078 |
| Nested Source-Grouped CV (Open-Set Proxy / LOCO) | Macro F1 ↑ | **0.8124** ± 0.0178 |
| Public Leaderboard (~30% test) | 4-class Macro F1 ↑ | **0.91429** |
| Private Leaderboard (~70% test) | 4-class Macro F1 ↑ | **0.71164** |

Hardware: CPU only (Kaggle Python 3.13, TensorFlow 2.20, scikit-learn 1.6.1). With cached Perch features, the entire pipeline runs in ~1 minute with deterministic seed `42`.

---

## Architecture

![PRISMA Architecture](assets/architecture.svg)

---

## Problem

- **Data.** 1,826 labeled training clips (`Bondol Jawa`: 1,124; `Kutilang`: 619; `Cendrawasih`: 83) and 814 unlabeled test clips in 48 kHz stereo FLAC format (5.3–14.9 s).
- **Open-set constraint.** The evaluation metric is four-class **Macro F1** including `Unknown`, but no `Unknown` examples appear in the training set.
- **Source structure.** Training clips carry a `source_group` hash (15 raw groups); test clips have neither labels nor source IDs.
- **Rules.** Official competition data only; public pretrained models permitted. See [`docs/context.md`](docs/context.md).

## Key Findings

- **14 independent sources behind 1,826 clips.** Duplicate-call auditing revealed identical vocalizations across Kutilang sources `81b28e` and `0d9c30`, leaving only 14 independent recording components (7 Bondol, 4 Cendrawasih, 3 Kutilang). Random splits inflated F1 (`0.882` vs `0.798` source-grouped), so all CV splits and calibration references are grouped by source component.
- **Perch bird-logit space `R` is the primary lever.** Rather than fine-tuning on 14 sources, pooling Perch 2.0's 9,706 eBird species logits (max across windows, clip-centered, L2-normalized) raised LOCO novelty AUROC from `0.836` (embeddings `E`) to **`0.964`**, and lifted Public LB by `+0.076`.
- **Direct species naming fails on target species.** Perch predicted the exact target species as top-1 on `0.0%` of Bondol Jawa clips (`Lonchura leucogastroides`), `7.2%` of Cendrawasih, and `42.5%` of Kutilang. `R` therefore works as a relative species-similarity fingerprint, complemented by a genus proxy for `Lonchura`.
- **Minimal front-end outperforms audio cleaning.** Dropping silent windows (`−0.0064` Known F1), active-window cropping (`−0.0178` Open-Set Proxy), spectral gating (`0.778` vs `0.798`), 400 Hz high-pass filtering (`0.87404` Public), two-view averaging (`0.88045`), and shifted-window TTA (`0.88489`) all degraded either validation or full-chain performance.

## Approach: PRISMA

1. **Minimal audio front-end.** Downmix to mono, resample 48 → 32 kHz, slice into 5 s windows (2.5 s hop plus a tail-aligned final window), remove DC offset, and peak-normalize to `0.25`.
2. **Perch-label representation (`H = [E, R]`).** Run frozen `perch_v2_cpu/1` per window. Average embeddings into `E ∈ ℝ^1,536`, max-pool and center the 9,706 bird logits into `R ∈ ℝ^9,706`, L2-normalize both blocks, and concatenate into `H ∈ ℝ^11,242`.
3. **Balanced classifier + LOGO margin abstention.** Fit a strongly regularized logistic head (`C = 0.003`, balanced class weights) on standardized `H` with a Cendrawasih prior offset (`β = −3.25`). Measure cosine kNN-3 distance `d_R` against a leave-one-group-out (LOGO) empirical tail `p_R(x)` and abstain to `Unknown` when `p_R(x) < α_c` (`α_B = 0.05`, `α_C = 0.05`, `α_K = 0.025`).
4. **Genus proxy & test neighbor consistency (`Teacher T`).** Map `Lonchura` top-1 clips to Bondol Jawa, then apply synchronous kNN-5 majority voting on unlabeled test clips inside the training cross-source 95th-percentile radius (`τ ≈ 0.131`), updating 54 clips.
5. **Selective 6-stage self-training.** Train three student heads (`Q`, source-balanced `Q_s`, uniform-Unknown-seed `Q_u`) and an embedding-only head (`f_E`) using high-confidence test seeds (`102 Unknown`, `186 Known`). Students never replace the teacher wholesale; they act only through explicit veto/recovery gates (Cendrawasih veto, tie recovery, source-balanced veto, dual-view consensus).
6. **Restricted genus proxy.** At output, restrict the `Lonchura` proxy to species actually observed as top-1 in training Bondol (`L. punctulata`), rejecting a tight 56-clip cluster of unseen `Lonchura striata` to `Unknown`.

### Component Ablation

| Stage | Configuration | Nested Known | Open-Set Proxy | Public LB |
| --- | --- | ---: | ---: | ---: |
| Baseline | kNN on Perch embeddings `E` | — | — | 0.67902 |
| + Label space | kNN on bird logits `R` | — | — | 0.75469 |
| + Classifier & LOGO | Logistic head on `H` + LOGO margin + offset + proxy | — | — | 0.75349 |
| + Graph smoothing | + Test kNN-5 consistency (`v6` clean baseline) | 0.9230 | 0.7954 | 0.77339 |
| + Student veto | + Per-class `α` + Student `Q` Cendrawasih/parrot veto | 0.9263 | **0.8246** | 0.87513 |
| + Gated stages 2–5 | + Recovery, source-balanced `Q_s`, dual-view `f_E`, `Q_u` | 0.9263 | 0.8124 | 0.91429 |
| **PRISMA (final)** | **+ Restricted genus proxy (`L. striata` → `Unknown`)** | **0.9263** | **0.8124** | **0.91429** |

Full experiment history, alternative backbones (BirdSet ConvNeXt, BirdNET v2.4), and preprocessing ablations are documented in [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) and [`report/DatSci_IndomaretLabtekV_Laporan.pdf`](report/DatSci_IndomaretLabtekV_Laporan.pdf).

## Lessons Learned: Public vs. Private Gap

The drop from **0.91429 Public** to **0.71164 Private** reflects three factors analyzed in [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md):

- **LB-informed overhang.** Before leaderboard-guided tuning (`v6`), local open-set validation (`0.7954`) tracked Public LB (`0.77339`) closely. Only the Cendrawasih student veto improved both local validation (`+0.043`) and Public LB (`+0.099`); later 1–3 clip stages added `<0.003` locally while calibrating tightly to the 30% public subset.
- **Single-block private sensitivity.** The 56-clip `Lonchura striata` cluster sat entirely in the private split (`0.00000` Public difference between unrestricted and restricted proxy), carrying an estimated `±0.08` private Macro F1 swing on its own.
- **Source diversity bottleneck.** With only 14 independent training sources (4 for Cendrawasih, giving a `[0.15, 0.95]` Cendrawasih F1 confidence interval), unseen recording sources dominate generalization error, and late-stage thresholds proved sensitive to small representation shifts (`−0.029` to `−0.040` under high-pass or TTA perturbations).

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── assets/
│   └── architecture.svg                         # PRISMA pipeline diagram
├── data/
│   └── README.md                                # Dataset download & schema guide
├── docs/
│   ├── EXPERIMENTS.md                           # Condensed ablations & Public/Private post-mortem
│   └── context.md                               # Competition overview, metric, and rules
├── notebooks/
│   └── DatSci_IndomaretLabtekV_Notebook.ipynb   # Final reproducible PRISMA submission notebook
└── report/
    ├── DatSci_IndomaretLabtekV_Laporan.pdf      # Final IEEE technical report (Indonesian, 15 pages)
    ├── laporan.tex                              # LaTeX source
    ├── IEEEtran.cls                             # IEEE conference class
    ├── pipeline_prisma.png                      # Report pipeline figure
    ├── figures/                                 # Report figures
    └── tables/                                  # Generated LaTeX table fragments
```

Raw audio, Perch feature caches, intermediate notebooks, leaderboard probe scripts, and local execution dumps are excluded from this portfolio repository.

## Reproducing

### 1. Environment & Data

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Download the competition files into `data/` following [`data/README.md`](data/README.md):

```bash
kaggle competitions download -c schematics-2026 -p data
unzip data/schematics-2026.zip -d data
```

### 2. Running the Final Notebook

Open [`notebooks/DatSci_IndomaretLabtekV_Notebook.ipynb`](notebooks/DatSci_IndomaretLabtekV_Notebook.ipynb) on Kaggle (CPU, no GPU or access token required) with:
- Competition data: `schematics-2026`
- Public model input: `google/bird-vocalization-classifier/tensorFlow2/perch_v2_cpu/1`

Run all cells top-to-bottom. Feature extraction caches `perch_train.npz` and `perch_test.npz` into the output directory so subsequent runs complete in ~1 minute. Local execution reads `../data` and writes to `../outputs/notebook_v30`.

### 3. Building the Report (Optional)

```bash
cd report && tectonic -X compile laporan.tex
```

## Team

**IndomaretLabtekV** (Institut Teknologi Bandung):
- [Riantama Putra](https://github.com/veinsan)
- [Athilla Zaidan Zidna Fann](https://github.com/AthillaZaidan)
- [Nicholas Wise Saragih Sumbayak](https://github.com/nicholaswisee)
