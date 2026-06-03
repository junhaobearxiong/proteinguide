# ProteinGuide

This repo contains the code for the experiments in the paper: **"ProteinGuide: On-the-fly property guidance for protein sequence generative models"** ([arXiv:2505.04823](https://arxiv.org/abs/2505.04823)). 

> If you are interested in applying guidance to your design problems or in building on the method itself, we recommend you check out [ProteinGen](https://ishangaur.com/proteingen/) — a cleaner, more general, and more educational implementation that better reflects the core spirit of the method, and is a much better starting point whether you are tackling a new use case or extending the method. It supports a variety of library design workflows, including but not limited to ProteinGuide with popular generative and predictive models.
>
> This repo, by contrast, is the production codebase for the paper's experiments. Multiple refactors over the course of paper revisions left some historical artifacts and rough edges, so we recommend digging in here mainly if you want to reproduce or build directly on the paper's specific experiments. Issues and pull requests are welcome — we'll do our best to help.

## Method Overview

ProteinGuide enables conditioning pre-trained protein generative models on user-specified properties *without retraining the generative model*. It works by modulating the sampling process of a pre-trained unconditional model with information from one or more property predictive models, using Bayes' Rule at each sampling step.

ProteinGuide unifies four classes of discrete-space generative models under a single statistical framework:
- **Masked Language Models** (MLMs, e.g. ESM3, ESM C)
- **Any-order autoregressive models** (AO-ARMs, e.g. ProteinMPNN)
- **Discrete diffusion models** (DDMs)
- **Discrete flow matching models** (DFMs)

By establishing equivalences in training objectives and sampling distributions across these classes, ProteinGuide enables guidance on any of these models using either:
- **TAG** (Taylor-Approximate Guidance): fast approximate guidance requiring one forward + backward pass of the predictor
- **DEG** (Discrete-time Exact Guidance): exact guidance via the derived AO-ARM sampling equivalence

## Repository Structure

| Directory | Description | Paper Section |
|---|---|---|
| `pdg/pmpnn_stability/` | Guiding ProteinMPNN with experimental stability data | Interpolative (Fig. 2) |
| `pdg/fitness/` | Guiding ESM3 with assay-informed predictive models | Extrapolative (Fig. 3) |
| `pdg/pbrr/` | Multi-property guidance with ESM C (Pb/Zn binding) | Pareto (Fig. 4) |
| `pdg/fold_class/` | Guiding ESM3 to generate structures with CATH fold annotations | Interpolative (Fig. S6) |
| `pdg/esm_ec/` | Guiding ESM3 for enzyme class annotations | Interpolative (Fig. S5) |
| `pdg/tadA/` | Engineering adenine base editors with ProteinGuide (in vivo) | In vivo (Fig. 5) |
| `pdg/utils/` | Core guidance algorithms and shared utilities | Methods |
| `pdg/esm_utils/` | ESM3 sampling helpers | - |
| `pdg/inverse_folding/` | Shared ProteinMPNN/FMIF utilities (featurization, structure I/O, dataset loaders) consumed by `pmpnn_stability`, `tadA`, `fitness`, and `esm_utils` | - |

## Data and Model Weights

All data and pre-trained model weights are available on [Zenodo](https://zenodo.org/records/18423115).

Each experiment module has a README describing where to place the downloaded data and weights.

## Installation

1. Create a new conda environment:
```bash
conda create -n pdg python=3.10
conda activate pdg
```

2. Run the installation script:
```bash
./install.sh pdg
```

This installs core dependencies (PyTorch, ESM, numpy, matplotlib, etc.) and the `pdg` package in editable mode. Some experiment modules require additional dependencies -- see their respective READMEs.

## Experiments

### Stability-Guided Inverse Folding (Interpolative)

Guides ProteinMPNN to generate sequences with improved thermodynamic stability, using a predictive model trained on large-scale experimental folding stability measurements. See [`pdg/pmpnn_stability/README.md`](pdg/pmpnn_stability/README.md).

**Key result**: ProteinGuide consistently yields the highest success rates across eight proteins, generating sequences that fold correctly (RMSD <= 2A) and are more stable than wild-type (ddG <= 0).

### Fitness-Guided Generation (Extrapolative)

Guides ESM3 to generate sequences with property values exceeding those in the training data, using assay-labeled datasets for three proteins:
- **CreiLOV**: fluorescence intensity
- **UBE4B**: E3 ubiquitin ligase activity
- **PABP**: in vivo functional complementation

See [`pdg/fitness/README.md`](pdg/fitness/README.md).

**Key result**: ProteinGuide generates sequences with higher oracle-predicted fitness, greater diversity, and higher novelty compared to fine-tuning and post hoc filtering.

### Guided Design for On- and Off-Target Binding of PbrR (Multi-Property Pareto-Extrapolative)

Guides ESM C to simultaneously increase Pb (lead) binding and decrease off-target Zn (zinc) binding for the PbrR transcription factor, pushing beyond the Pareto frontier of the experimental data. See [`pdg/pbrr/`](pdg/pbrr/).

**Key result**: ProteinGuide enables guided design beyond the Pareto frontier of the measured data.

### Fold Class Guidance (Interpolative)

Guides ESM3 structure token generation toward specific CATH fold classes using a noisy fold classifier. See [`pdg/fold_class/README.md`](pdg/fold_class/README.md).

**Key result**: ProteinGuide substantially enriches for desired fold annotations compared to unguided generation and keyword conditioning, with success rates comparable to class-specific fine-tuning.

### Adenine Base Editor Engineering (In Vivo)

Uses ProteinGuide with FMIF and ESM3 to design adenine base editors with improved editing activity. See [`pdg/tadA/README.md`](pdg/tadA/README.md).

**Key result**: A single round of ProteinGuide generates base editors with activity exceeding seven rounds of directed evolution.

## Citation

```bibtex
@article{xiong2025proteinGuide,
  title={ProteinGuide: On-the-fly property guidance for protein sequence generative models},
  author={Xiong, Junhao and Gaur, Ishan and Lukarska, Maria and Nisonoff, Hunter and Oltrogge, Luke M. and Savage, David F. and Listgarten, Jennifer},
  journal={arXiv preprint arXiv:2505.04823},
  year={2025}
}
```

## License

Please refer to the license terms of the individual pre-trained models used (ESM3, ProteinMPNN, ESM C) for their respective usage restrictions.
