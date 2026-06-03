# Fitness-Guided Generation with ProteinGuide

This module implements the **extrapolative** experiments from the paper, where ProteinGuide is used to guide ESM3 to generate protein sequences with property values exceeding those in the training data.

## Experiments

### Single-Property Extrapolative (Fig. 3)

Guides ESM3 unconditionally with a joint likelihood composed of:
1. A **property predictor** encouraging high predicted fitness
2. An **in-family classifier** encouraging membership in the target protein family

Three proteins are used, each with a distinct measured property:
- **CreiLOV**: fluorescence intensity (~167k variants, up to 15 mutations)
- **UBE4B**: E3 ubiquitin ligase activity (~32k variants, up to 6 mutations)
- **PABP**: in vivo functional complementation (~38k variants, up to 2 mutations)

For each protein, 2,000 randomly sampled labeled sequences are used to train the predictor (matching the in vivo experimental budget). An oracle model trained on the full dataset serves as the in silico evaluation proxy.

## Data Requirements

To reproduce the experiments, download the bundle (`fitness.tar.gz`) from
[Zenodo](https://zenodo.org/records/15635061) and extract it under `pdg/fitness/`.
The bundle preserves the directory layout the configs expect; nothing else needs
to be moved.

### Experimental Data (`data/`)
- `creilov_processed.csv` — CreiLOV fluorescence dataset
- `ube4b_processed.csv` — UBE4B ubiquitination activity dataset
- `pabp_processed.csv` — PABP functional complementation dataset

### Structures for ESMFold evaluation (`data/structures/`)
- `creilov_af3.cif`, `ube4b_af3.cif`, `pabp_af3.cif`

### Oracle models (ensembles trained on the full assay-labeled dataset)
- **CreiLOV**: 10-MLP ensemble from Yang et al., at `checkpoints/creilov/oracle/model{0..9}.pth`
- **PABP**: 5-MLP ensemble at `outputs/predictors_pabp/20251118_172956_predictor_pabp_mlp_clean_mean_only/`
- **UBE4B**: 5-MLP ensemble at `outputs/predictors_ube4b/20251103_123014_predictor_ube4b_mlp_clean_mean_only/`

These default locations are baked into `load_oracle_model_{creilov,pabp,ube4b}` in
[`utils.py`](utils.py), so the guided/unguided pipeline finds them automatically.

### Joint predictors for guided generation (`outputs/predictors_*/`)
Trained on 2,000 randomly sampled labeled sequences with noisy (partially masked)
inputs, paired with an in-family classifier:
- `outputs/predictors_creilov/20251214_130550_holdout_0.000-0.999_joint_predictor_creilov_mlp_noisy/`
- `outputs/predictors_pabp/20251215_132243_holdout_0.000-0.995_joint_predictor_pabp_ntrain_2000_mlp_noisy/`
- `outputs/predictors_ube4b/20251215_131907_holdout_0.000-0.995_joint_predictor_ube4b_ntrain_2000_mlp_noisy/`

Referenced by `sampling.predictor_run_dir` in each `generate_*_guided.yaml`.

### Pre-trained SFT LoRA adapters (`outputs/fitness_sft_*/`)
ESM3 LoRA adapters fine-tuned on the top 5% of each labeled dataset, at the
specific step selected for the figure runs:
- `outputs/fitness_sft_creilov/20251214_125106_lora_holdout_0.000-0.999_sftp_0.95-1.00_creilov_large/lora_adapters/step_1652/`
- `outputs/fitness_sft_pabp/20251215_121104_lora_holdout_0.000-0.995_sftp_0.95-1.00_pabp/lora_adapters/step_714/`
- `outputs/fitness_sft_ube4b/20251215_121226_lora_holdout_0.000-0.995_sftp_0.95-1.00_ube4b/lora_adapters/step_684/`

Referenced by `sft.run_dir` + `sft.adapter_step` in each `generate_*_sft.yaml`.
Required only for the SFT baseline; if you skip these, you must retrain via
Step 3 below.

### Unguided ESM3 generations used as OOD negatives (optional)
Only needed if you retrain the joint predictors via Step 2. Each file is 2,048
unguided sequences from ESM3, used as out-of-family negatives for the in-family
classifier:
- `outputs/generated/default/20251107_105449_creilov_large/sequences_mf_1_00.fasta`
- `outputs/generated/default/20251104_120603_pabp_large/sequences_mf_1_00.fasta`
- `outputs/generated/default/20251106_112114_ube4b_large/sequences_mf_1_00.fasta`

Referenced by `data.ood_fasta_path` in each `train_joint_predictor_*.yaml`.

## Reproducing the Experiments

### Step 1: Train the Oracle (Optional)

If not using pre-trained oracle weights:
```bash
python pdg/fitness/train_predictor.py --config pdg/fitness/configs/train_oracle/train_oracle_ube4b.yaml
python pdg/fitness/train_predictor.py --config pdg/fitness/configs/train_oracle/train_oracle_pabp.yaml
```

### Step 2: Train the Predictor

Train a joint predictor (regression + in-family classification) on 2,000 samples with noisy inputs:
```bash
python pdg/fitness/train_joint_predictor.py --config pdg/fitness/configs/train_predictor/train_joint_predictor_creilov.yaml
python pdg/fitness/train_joint_predictor.py --config pdg/fitness/configs/train_predictor/train_joint_predictor_ube4b.yaml
python pdg/fitness/train_joint_predictor.py --config pdg/fitness/configs/train_predictor/train_joint_predictor_pabp.yaml
```

### Step 3: Train the SFT Baseline (Optional)

Fine-tune ESM3 with LoRA on top-scoring variants:
```bash
python pdg/fitness/train_sft.py --config pdg/fitness/configs/train_sft/train_sft_creilov_large.yaml
python pdg/fitness/train_sft.py --config pdg/fitness/configs/train_sft/train_sft_ube4b.yaml
python pdg/fitness/train_sft.py --config pdg/fitness/configs/train_sft/train_sft_pabp.yaml
```

### Step 4: Generate Sequences

Generate sequences with each method:
```bash
# Unguided ESM3
python pdg/fitness/generation.py --config pdg/fitness/configs/generation/generate_creilov_default.yaml

# ProteinGuide (guided)
python pdg/fitness/generation.py --config pdg/fitness/configs/generation/generate_creilov_guided.yaml

# Fine-tuned ESM3
python pdg/fitness/generation.py --config pdg/fitness/configs/generation/generate_creilov_sft.yaml
```

Replace `creilov` with `ube4b` or `pabp` for other proteins.

### Step 5: Compute Metrics and Generate Figures

The plotting pipeline reads a single labeled-set cache per dataset:
`outputs/cache/<dataset>_oracle_fitness.csv`. After the oracle is trained
(or its checkpoint changes) you must (re)build that cache once before
running the figure script:

```python
from pdg.fitness.metrics import compute_and_cache_oracle_fitness
compute_and_cache_oracle_fitness("creilov")  # / "ube4b" / "pabp"
```

Then generate the figures:

```bash
python pdg/fitness/analyses/make_metrics_figure.py --config pdg/fitness/configs/metrics/creilov_large.yaml
```

Thresholds, the labeled reference distribution, and per-sequence novelty
are all (re)derived from this cache at plot time, so on-disk values from
prior runs cannot drift.

## Configuration

### Generation Config (e.g., `generate_creilov_guided.yaml`)

Key parameters:
- `sampler_name`: method identifier (`guided`, `default`, `sft`)
- `dataset_name`: protein dataset (`creilov`, `ube4b`, `pabp`)
- `sampling.x1_temp`: sampling temperature (default 0.7)
- `sampling.dt`: Euler integration step size (0.01)
- `sampling.guide_temp`: guidance temperature for TAG
- `sampling.use_tag`: whether to use TAG (true) or DEG (false)
- `sampling.y_star`: property threshold for guidance signal
- `sampling.predictor_run_dir`: path to trained predictor checkpoint
- `sampling.joint_predictor_schedule`: scheduling for regression/classification guidance terms

### Predictor Config (e.g., `train_joint_predictor_creilov.yaml`)

Key parameters:
- `splits.train_max_samples`: number of training samples (2,000)
- `splits.holdout`: whether to hold out top variants for evaluation
- `training.noisy_input`: train on partially masked sequences (required for guidance)
- `training.loss_weight_mse/ce`: relative weights for regression/classification losses
- `data.ood_fasta_path`: OOD sequences for in-family classifier training

## Evaluation Metrics

Generated sequences are evaluated on:
- **Success rate**: fraction with oracle-predicted fitness above threshold AND not present in the labeled dataset; the figure additionally overlays the subset that also has pLDDT >= 0.8 as a structural-confidence check
- **Novelty**: minimum Hamming distance to labeled dataset
- **Diversity**: average pairwise Hamming distance among generated sequences
- **Oracle fitness**: distribution of oracle-predicted property values

## Repository Structure

```
pdg/fitness/
├── generation.py              # Main generation script
├── models.py                  # Predictor/oracle architectures (ensemble MLPs)
├── train_predictor.py         # Train single-task predictor (legacy)
├── train_joint_predictor.py   # Train joint predictor (regression + classification)
├── train_sft.py               # LoRA fine-tuning for ESM3
├── metrics.py                 # Evaluation metrics computation
├── utils.py                   # Data loading, evaluation utilities
├── data.py                    # Dataset definitions
├── datamodule.py              # PyTorch Lightning datamodule
├── model_utils.py             # Model loading helpers
├── constants.py               # Dataset constants
├── configs/
│   ├── generation/            # Sampling configs (per protein x method)
│   ├── train_predictor/       # Predictor training configs
│   ├── train_oracle/          # Oracle training configs
│   ├── train_sft/             # SFT training configs
│   └── metrics/               # Evaluation/figure configs
├── analyses/
│   ├── benchmark.py           # Wall-clock timing of unguided/guided/sft per protein
│   └── make_metrics_figure.py # Generate paper figures (reads outputs/cache/<ds>_oracle_fitness.csv)
├── outputs/cache/             # Per-dataset oracle-fitness caches (rebuild via metrics.compute_and_cache_oracle_fitness)
└── data/                      # Experimental data and structures
```
