# Data Setup

Raw competition audio and metadata are not redistributed in this repository.

Download the official **NPC DSC 2026 (Schematics ITS — Bird Chirp Open-Set Classification)** dataset from Kaggle and place it under `data/` using the following structure:

```text
data/
├── train/
│   ├── audio/
│   │   └── <file_id>.flac      # 1,826 labeled FLAC clips (48 kHz, stereo, 5.3–14.9 s)
│   └── metadata.csv            # file_id, audio_path, label, source_group
├── test/
│   └── audio/
│       └── <file_id>.flac      # 814 unlabeled FLAC clips (includes unseen Unknown species)
└── sample_submission.csv       # 814 test file_ids
```

## Download via Kaggle CLI

```bash
kaggle competitions download -c schematics-2026 -p data
unzip data/schematics-2026.zip -d data
```

## Schema Summary

- **`train/metadata.csv`**
  - `file_id`: SHA-256 clip identifier matching the `.flac` filename.
  - `audio_path`: relative path to the audio clip (e.g., `train/audio/<file_id>.flac`).
  - `label`: one of `Bondol Jawa` (1,124), `Kutilang` (619), or `Cendrawasih` (83).
  - `source_group`: recording-source hash (15 raw groups; `81b28e` and `0d9c30` share identical calls and are merged into 14 independent components in the pipeline).
- **`sample_submission.csv`**: target submission schema (`file_id,label`), where `label` is one of `Bondol Jawa`, `Cendrawasih`, `Kutilang`, or `Unknown`.

## Pretrained Backbone

The notebook uses the public, non-gated **Google Perch 2.0** CPU model from Kaggle Models:

```text
google/bird-vocalization-classifier/tensorFlow2/perch_v2_cpu/1
```

On Kaggle, attach both the `schematics-2026` competition dataset and the `perch_v2_cpu/1` model as notebook inputs. No Hugging Face or gated access token is required.
