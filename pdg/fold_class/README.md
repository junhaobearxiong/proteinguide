# CATH Fold Class Guidance with ESM3 + ProteinGuide

This module implements the **interpolative fold class** experiment from the paper (Supplementary Fig. S6), where ProteinGuide is used to guide ESM3 structure token generation toward specific CATH fold classes.

## Overview

The goal is to generate backbone structures that:
1. Are **correctly classified** to their target fold class by a fold classifier
2. Are **designable** (self-consistency RMSD <= 2A via ProteinMPNN + ESMFold)

ESM3's structure token track is guided using a noisy fold classifier trained on ESM3 structure tokens with CATH labels. Conditioning is performed at the Architecture (A) and Topology (T) levels of the CATH hierarchy, evaluated on 10 common + 10 random classes per level.

## Methods Compared

- **ESM3 (Unguided)**: Default ESM3 structure sampling (temp=0.7)
- **ESM3 (Keyword conditioning)**: ESM3's built-in function annotation prompting via CATH-to-InterPro-to-keyword mapping
- **Fine-tuning (SFT)**: LoRA fine-tuning of ESM3 separately for each target class (structure output head)
- **ProteinGuide**: TAG guidance with noisy fold classifier (gamma=100, temp=0.3, dt=0.005, eta=20)

## Installation

1. Run the commands in `install_test.sh` in a new conda environment to install packages for the fold class experiment.
2. Install the `pdg` package: `pip install -e .` in the repository root directory.
3. Install the `proteinfoundation` package: `pip install -e .` in the `proteina/` submodule directory.

## Data Preparation

Download `fold_class.tar.gz` from [Zenodo](https://zenodo.org/records/15635061) and place the unpacked `data/` and `pretrained_weights/` folders under `pdg/fold_class/`.

### Data Contents
- `data/metric_factory/features/D_FS_afdb_cath_codes.pth`: CATH code distribution by protein length, used to sample conditioning lengths
- `data/cath_code_frequency_groups.pkl`: Frequency of each CATH code in AFDB, used to group codes into "common" and "random" sets following [Geffner et al.](https://openreview.net/forum?id=TVQLu34bdw)

### Pretrained Weights
- `pretrained_weights/fold_classifier.ckpt`: Clean fold classifier (used for evaluation and noisy classifier initialization)
- `pretrained_weights/noisy_fold_classifier.ckpt`: Noisy fold classifier (used for guidance)

### ProteinMPNN Weights (for designability)
```bash
bash pdg/fold_class/proteina/script_utils/download_pmpnn_weights.sh
```

## Reproducing Paper Results

### Guided Generation (ProteinGuide)

```bash
python pdg/fold_class/generation/fold_class_guidance.py \
    --config pdg/fold_class/configs/generation_configs/generation_config-fig_2.yaml
```

### Unguided ESM3 Baseline

```bash
python pdg/fold_class/generation/fold_class_guidance.py \
    --config pdg/fold_class/configs/generation_configs/esm_generation_config-fig_2.yaml
```

### Fine-Tuning (SFT) Baseline

Train LoRA adapters for each target CATH class:
```bash
python pdg/fold_class/models/train_esm3_fold_class_sft.py \
    --config pdg/fold_class/configs/esm3_cath_sft_config.yaml
```

Then generate with the fine-tuned models:
```bash
python pdg/fold_class/generation/fold_class_guidance.py \
    --config pdg/fold_class/configs/esm_sft_generation_config.yaml
```

SFT uses LoRA (rank 16, alpha 32, dropout 0.05) on ESM3's attention layers and structure output head. Each class is fine-tuned separately with early stopping (min 500, max 5000 steps).

### Computing Designability

After generation, compute designability of generated structures:
```bash
python pdg/fold_class/generation/designability.py \
    --output_dirs outputs/generated/guided/gen_dir/sub_dir \
    --subset_to_reclass_correct_samples
```

Using `--subset_to_reclass_correct_samples` only evaluates designability on correctly classified samples, reducing runtime.

### Computing Combined Metrics

```python
from pdg.fold_class.generation.metrics import process_generation_metrics

results_df = process_generation_metrics(
    sampler_name="guided",
    output_parent_dir="outputs/generated/guided/",
    compute_designability=True,
    experiment_names=["gen_dir1", "gen_dir2"],
)
```

### Generating Figures

```bash
python pdg/fold_class/figures/make_figures.py
```

## Custom Generation

Specify target CATH codes in a config file:
```yaml
generation:
  - level: "custom"
    codes: ["1.10", "2.60.40", "3.40.50"]
    samples_per_code: 100
```

Then run guided generation:
```bash
python pdg/fold_class/generation/fold_class_guidance.py \
    --config your_config.yaml --output_dir outputs/your_experiment/
```

## Fold Classifier Training

To train the fold classifiers from scratch:

### 1. Download Training Data

Follow the [proteina repo](https://github.com/NVIDIA-Digital-Bio/proteina) setup to download PDB datasets:
```bash
python pdg/fold_class/datasets/proteina_dataset.py
```

### 2. Cache ESM3 Structure Tokens

```bash
python pdg/fold_class/datasets/cath_dataset.py
```

### 3. Train Clean Fold Classifier

```bash
python pdg/fold_class/models/train_fold_classifier.py \
    --config pdg/fold_class/configs/model_configs/fold_classifier_config.yaml
```

The classifier is a transformer (hidden dim 512, 16 heads, 5 layers, ~19M params) that predicts CATH labels at C/A/T levels from ESM3 structure tokens.

### 4. Train Noisy Fold Classifier

Initialize from the clean classifier and train on partially masked inputs:
```bash
python pdg/fold_class/models/train_fold_classifier.py \
    --config pdg/fold_class/configs/model_configs/noisy_fold_classifier_config.yaml
```

## Key Parameters

- **Guidance strength** (gamma): 100
- **Sampling temperature**: 0.3
- **Euler integration step**: dt = 0.005
- **Sampling stochasticity** (eta): 20
- **Guidance method**: TAG

## Evaluation Metrics

- **Classification accuracy**: fraction of generated structures classified to the target CATH code by the fold oracle
- **Designability**: fraction with self-consistency RMSD <= 2A (8 ProteinMPNN sequences per backbone, best RMSD via ESMFold)
- **Success rate**: classification correct AND designable
- Results are aggregated within frequency groups ("Common": 10 most frequent classes; "Random": 10 randomly selected)

## Repository Structure

```
pdg/fold_class/
├── configs/
│   ├── generation_configs/             # Generation configs for paper figures
│   │   ├── generation_config-fig_2.yaml    # ProteinGuide (main figure)
│   │   └── esm_generation_config-fig_2.yaml # Unguided ESM3 (main figure)
│   ├── model_configs/                  # Classifier training configs
│   ├── esm3_cath_sft_config.yaml       # SFT training config
│   └── esm_sft_generation_config.yaml  # SFT generation config
├── generation/
│   ├── fold_class_guidance.py          # Main generation script
│   ├── generation_utils.py             # Sampling utilities
│   ├── metrics.py                      # Combined metrics processing
│   ├── designability.py                # Designability computation
│   └── compute_metrics.py             # Reclassification metrics
├── models/
│   ├── train_fold_classifier.py        # Classifier training
│   └── train_esm3_fold_class_sft.py    # ESM3 LoRA SFT training
├── datasets/
│   ├── cath_dataset.py                 # CATH dataset and ESM3 token caching
│   └── proteina_dataset.py            # Data download/processing pipeline
├── figures/
│   └── make_figures.py                 # Paper figure generation
├── utils/
│   ├── globals.py                      # Global constants
│   └── io.py                           # I/O utilities
└── proteina/                           # Submodule (ProteinMPNN, OpenFold, etc.)
```
