# ProteinGuide - Developer Reference

## Overview

This is the codebase for "ProteinGuide: On-the-fly property guidance for protein sequence generative models" (arXiv:2505.04823). ProteinGuide enables conditioning pre-trained protein generative models on user-specified properties without retraining the generative model. It works by modulating the sampling process using Bayes' Rule with a separate predictive model.

The method applies to four model classes unified under a single framework:
- Masked Language Models (MLMs, e.g. ESM3)
- Any-order autoregressive models (AO-ARMs, e.g. ProteinMPNN)
- Discrete diffusion models (DDMs)
- Discrete flow matching models (DFMs)

Two guidance algorithms are available:
- **TAG (Taylor-Approximate Guidance)**: fast, approximate; used in most experiments
- **DEG (Discrete-time Exact Guidance)**: slower but exact; used for enzyme class experiments

## Repository Structure

```
pdg/
├── utils/                     # Core sampling utilities (guidance algorithms, plotting)
├── esm_utils/                 # ESM3 sampling helpers
├── inverse_folding/           # Shared FMIF / ProteinMPNN utilities
├── pmpnn_stability/           # Stability-guided inverse folding (ProteinMPNN)
├── fitness/                   # Fitness-guided generation (ESM3)
├── fold_class/                # CATH fold class guidance (ESM3 structure tokens)
├── esm_ec/                    # Enzyme class guidance (ESM3)
├── pbrr/                      # Multi-property PbrR guidance (ESM C)
└── tadA/                      # Adenine base editor guidance (FMIF + ESM3)
```

## Paper Experiments

| Experiment | Design Setting | Pre-trained Model | Property | Module |
|---|---|---|---|---|
| Stability inverse folding | Interpolative | ProteinMPNN | ddG stability | `pmpnn_stability/` |
| CreiLOV/UBE4B/PABP fitness | Extrapolative | ESM3 | Fluorescence/activity/complementation | `fitness/` |
| Fold class | Interpolative | ESM3 (structure) | CATH labels | `fold_class/` |
| Enzyme class | Interpolative | ESM3 | EC labels | `esm_ec/` |
| PbrR (Pb/Zn) | Pareto-extrapolative | ESM C | Multi-property binding | `pbrr/` |
| ABE in vivo | Extrapolative | FMIF + ESM3 | Base editing activity | `tadA/` |

## Key Modules

### `pdg/utils/`
- `constrained_sampling.py` - Core discrete guidance implementation (TAG + DEG algorithms)
- `fm_utils.py` - Flow matching utilities for sampling via Euler integration
- `model_utils.py` - Model loading and inference helpers
- `digress_utils.py` - Utilities adapted from DiGress
- `plotting_config.py` - Publication-quality figure defaults

### `pdg/fitness/`
- `generation.py` - Main generation script for fitness-guided sampling
- `models.py` - Predictor/oracle model architectures
- `train_predictor.py` / `train_joint_predictor.py` - Train noisy predictors for guidance
- `train_sft.py` - LoRA fine-tuning baseline for ESM3/ESM C
- `metrics.py` - Comprehensive evaluation metrics
- `utils.py` - Data loading, evaluation utilities
- `data.py` / `datamodule.py` - Dataset handling
- `analyses/make_metrics_figure.py` - Generate paper figures

### `pdg/fold_class/`
- `generation/fold_class_guidance.py` - Main generation script
- `generation/metrics.py` - Reclassification + designability metrics
- `generation/designability.py` - Compute designability via ProteinMPNN + ESMFold
- `models/train_fold_classifier.py` - Train clean/noisy fold classifiers
- `models/train_esm3_fold_class_sft.py` - LoRA fine-tuning baseline
- `figures/make_figures.py` - Generate paper figures

### `pdg/pmpnn_stability/`
- `experiment/stability_guidance_experiment.py` - Main experiment runner
- `guidance_utils/stability_guidance.py` - Stability guidance implementation
- `models/train_noisy_classifier_iterative.py` - Train noisy stability classifier
- `models/train_pmpnn_sft.py` - ProteinMPNN fine-tuning baseline
- `figures/make_figures.py` - Generate paper figures

### `pdg/tadA/`
- `sampling/tadA_round{1,2}_fmif.py` - FMIF sampling for unguided (R1) and ProteinGuide (R2) libraries
- `sampling/tadA_esm3_sampling.py` - ESM3 sampling (inverse-folding mode)
- `sampling/predictor.py` - Potts classifier + guidance log-prob
- `train_fmif_no_ABE.py` - Train the FMIF backbone used for sampling
- `release/reproduce_figures.py` - Single-script regeneration of public figures from `release/data/`

### `pdg/pbrr/`
- `scripts/prepare_data_and_train_predictors.py` - Data loading, splits, oracle + predictor training
- `scripts/generate_{unconditional,sft,guidance}.py` - Three generation paths
- `scripts/train_sft.py` - LoRA fine-tuning of ESMC
- `src/models.py`, `src/data.py` - Predictor architectures + masked sequence dataset
- `notebooks/score_and_eval.ipynb`, `notebooks/train_moce.ipynb` - Evaluation and MOCE baseline

## Plotting Configuration

All publication figures use `pdg.utils.plotting_config`:
- `apply_pub_rcparams()` - sets matplotlib defaults for publication
- `figsize_from_full_width(width_frac, aspect)` - computes figure dimensions
- `save_pdf_png(fig, path, dpi_png)` - saves both PDF and PNG

### Color Palette
- `"teal"` = unguided / pre-trained model
- `"hotpink"` = ProteinGuide (guided)
- `"slateblue"` = Fine-tuning (FT/SFT)
- `"orange"` = Post hoc filtered
- Methods configs use internal keys mapped to `display_name` for legends

### Key Plotting Functions
- `pdg.pmpnn_stability.figures.make_figures.make_inverse_folding_barplot` - Stability success rates
- `pdg.fitness.analyses.make_metrics_figure.plot_all_metrics_cross_dataset` - Multi-panel fitness figures
- `pdg.fold_class.figures.make_figures` - Fold class bar plots and per-class breakdowns

## Data Formats

### Stability experiment
DataFrame CSV: `Cluster, Method, Success, Stability_Success`
- Cluster: protein cluster ID
- Method: display name (e.g., "ProteinMPNN", "ProteinGuide")
- Success/Stability_Success: percentage values (0-100)

### Fitness experiment
Multiple DataFrames produced by `_collect_cross_dataset_data`:
- `df_fitness.csv`: columns [dataset, sampler, value]
- `df_novelty.csv`: columns [dataset, sampler, value]
- `df_diversity.csv`: columns [dataset, sampler, median]
- `df_success.csv`: columns [dataset, sampler, threshold, total, with_plddt]
- `df_refhold_fitness.csv`: columns [dataset, group, value]
- `metadata.yaml`: sample_counts, ref_thresholds, ref_diversity dicts

## Environment

- Python 3.10, conda environment `pdg`
- Key deps: torch, esm, matplotlib, seaborn, pandas, numpy, loguru, biopython
- Install: `conda create -n pdg python=3.10 && ./install.sh pdg`
- Additional deps for fold_class: see `pdg/fold_class/install_test.sh`

## Conventions

- Figures are saved as both PDF and PNG via `save_pdf_png`
- Configs are YAML files under each module's `configs/` directory
- Pretrained weights and data are on Zenodo (see README.md for link)
- Paper LaTeX source is in `paper/arXiv-2505.04823v4/`

## Notes for Development

- The `fitness/` module previously had configs for GFP and AAV experiments which are now removed (outdated)
- The `fold_class/` experiment includes SFT baseline but no longer includes supplementary diversity or all-temperature figures
- `pdg/pbrr/AGENTS.md` contains working notes specific to the PbrR module
