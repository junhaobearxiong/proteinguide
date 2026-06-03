# PbrR: Guided Protein Design for Lead-Selective Transcription Factors

This module implements discrete guided protein design applied to the PbrR transcription factor, aiming to shift its metal selectivity toward lead (Pb) and away from zinc (Zn). It includes data processing, predictive model training, sequence generation via multiple methods, and evaluation/analysis code.

## Directory Structure

```
pbrr/
├── constants.py              # Paths to data, checkpoints, and outputs
├── src/
│   ├── models.py             # KernelPredictorWSoftplus (oracle/predictor) and ESMC_LoRA (SFT model)
│   └── data.py               # NoisySequenceDataset for masked-language-model finetuning
├── scripts/
│   ├── prepare_data_and_train_predictors.py  # Data loading, splits, oracle & predictor training
│   ├── train_sft.py           # Train LoRA-finetuned ESMC model on successful variants
│   ├── generate_unconditional.py  # Generate sequences from base ESMC (no guidance)
│   ├── generate_sft.py        # Generate sequences from LoRA-finetuned ESMC
│   ├── generate_guidance.py   # Generate sequences with ProteinGuide
├── notebooks/
│   ├── train_moce.ipynb             # Train and generate with MOCE baseline
│   └── score_and_eval.ipynb         # Score generations with oracle, produce figures
└── outputs/                   # Generated figures and cached results (not tracked by git)
```

## Prerequisites

- Python 3.10+
- PyTorch with CUDA support
- [ESM](https://github.com/evolutionaryscale/esm) (`esm` package, for ESMC 300M)
- [PEFT](https://github.com/huggingface/peft) (for LoRA finetuning)
- [Weights & Biases](https://wandb.ai) (`wandb`, used by SFT training)
- [fire](https://github.com/google/python-fire) (CLI for training script)
- [multiobjective_controlled_extrapolation](https://github.com/) (for MOCE baseline)
- Standard scientific Python: numpy, matplotlib, scipy, scikit-learn, tqdm, pandas

The `pdg` package must be installed (e.g. `pip install -e .` from the repo root) so that `from pdg.pbrr...` imports work.

## Data Setup

All data files are expected under `PBRR_DATA_DIR`. If the variable is not set, `constants.py` falls back to `pdg/pbrr/data/`.

```bash
export PBRR_DATA_DIR=/path/to/pbrr_data
```

Required files are in the PbrR data archive on Zenodo.

| File | Description |
|------|-------------|
| `PbrR_Pb_Zn_FC.csv` | Raw mutation-phenotype CSV (variant, Pb FC, Zn FC, sequence) |
| `tokens.pt` | Tokenized sequences (created by `scripts/prepare_data_and_train_predictors.py`) |
| `X_tensor.pt` | One-hot encoded feature matrix |
| `Y_tensor.pt` | Inverse-softplus-transformed log fold-change labels |
| `splits_dict.pt` | Train/val/hard split indices |

## Step-by-Step Workflow

### 1. Prepare Data and Train Predictive Models

Run `scripts/prepare_data_and_train_predictors.py`. This will:

- Load the raw CSV of PbrR variants with Pb and Zn fold-change measurements
- Tokenize sequences and create train/validation splits
- Train the **oracle** (degree-3 kernel predictor on all data) and **predictor** (degree-2 kernel predictor on training data only)
- Save all processed tensors and model checkpoints to `DATA_FOLDER`

### 2. Generate Sequences

There are four generation methods. Each saves its output to `DATA_FOLDER`.

#### Unconditional (base ESMC)

```bash
python -m pdg.pbrr.scripts.generate_unconditional
```

Generates 1000 sequences by iterative unmasking from the masked WT template using the base ESMC 300M model. Saves `unconditional_generations.pt`. Use `--total-sequences`, `--batch-size`, and `--output-path` to override defaults.

#### SFT (LoRA-finetuned ESMC)

First train the SFT model:

```bash
python -m pdg.pbrr.scripts.train_sft --epochs 200 --batch_size 8 --lr 1e-3 --rank 16
```

This finetunes ESMC with LoRA on the successful training variants and saves checkpoints to `DATA_FOLDER/checkpoints/run_<wandb_id>/`. Note the wandb run ID.

Then generate:

```bash
python -m pdg.pbrr.scripts.generate_sft --wandb-run-id <wandb_id>
```

Generates 500 sequences from `DATA_FOLDER/checkpoints/run_<wandb_id>/best_model.pt`. Saves `sft_generations_<run_id>.pt`. Use `--checkpoint` to point at an explicit checkpoint path.

#### Guided (Training-Free Bayesian Guidance)

```bash
python -m pdg.pbrr.scripts.generate_guidance --wandb-run-id <wandb_id>
```

Generates sequences using the predictor to provide Bayesian guidance at each unmasking step. Use `--threshold-pb`, `--threshold-zn`, `--total-sequences`, `--n-samples-per-mutant`, and `--use-sft-basemodel` / `--no-use-sft-basemodel` to configure the run. Saves generations, decode orders, log-probabilities, and predictor probability traces.

#### MOCE Baseline

Run `notebooks/train_moce.ipynb`. This uses the `multiobjective_controlled_extrapolation` package to:

1. Generate paired training data from the mutation CSV
2. Train a ProtT5-based seq2seq model with LoRA
3. Generate new sequences from seed variants

Saves `generations_moce.pt`.

### 3. Evaluate and Analyze

#### Oracle Scoring and Figures

Run `notebooks/score_and_eval.ipynb`. This:

- Scores all generated sequences through the oracle model
- Computes success rates (% in target region: Pb log-FC >= 2.0, Zn log-FC <= -0.6)
- Produces scatter plots, bar charts, and Pareto front visualizations
- Saves figures to `outputs/`

## Key Concepts

- **Oracle**: Kernel ridge regression model trained on *all* data; used as a ground-truth surrogate for evaluation only
- **Predictor**: Kernel ridge regression model trained on *training* data only; used during guided generation to estimate P(y|x)
- **Guided generation**: At each unmasking step, the predictor estimates P(y|amino acid, context) for each candidate token, and Bayes' rule combines this with the base model's P(token|context) to produce a guided sampling distribution
- **SFT**: Supervised finetuning of ESMC via LoRA on successful variants (those in the target region of Pb/Zn space)
- **MOCE**: Multi-Objective Controlled Extrapolation, a seq2seq baseline using ProtT5
