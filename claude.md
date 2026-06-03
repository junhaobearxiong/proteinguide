# ProteinGuide — Developer Reference

Codebase for "ProteinGuide: On-the-fly property guidance for protein sequence generative models" (arXiv:2505.04823).

ProteinGuide conditions pre-trained protein generative models on user-specified properties *without retraining* the generative model, by modulating the sampling process with a separate predictor via Bayes' rule. It unifies four discrete model classes (MLMs, AO-ARMs, discrete diffusion, discrete flow matching) under one framework, with two guidance algorithms: **TAG** (fast, Taylor-approximate; used in most experiments) and **DEG** (exact; used for enzyme class).

## Repository structure

```
pdg/
├── utils/             # Core guidance algorithms (constrained_sampling.py), flow-matching + plotting utils
├── esm_utils/         # ESM3 sampling helpers
├── inverse_folding/   # Shared FMIF / ProteinMPNN utilities
├── pmpnn_stability/   # Stability-guided inverse folding (ProteinMPNN)   — Fig. 2
├── fitness/           # Fitness-guided generation (ESM3)                 — Fig. 3
├── pbrr/              # Multi-property PbrR Pb/Zn guidance (ESM C)        — Fig. 4
├── fold_class/        # CATH fold class guidance (ESM3 structure tokens) — Fig. S6
├── esm_ec/            # Enzyme class guidance (ESM3)                      — Fig. S5
└── tadA/              # Adenine base editor guidance, in vivo (FMIF+ESM3) — Fig. 5
```

Each experiment module has its own README with usage, data placement, and any extra dependencies. Start there for module-specific details.

## Environment

- Python 3.10, conda env `pdg`
- Install: `conda create -n pdg python=3.10 && conda activate pdg && ./install.sh pdg`
- `fold_class/` needs extra deps — see `pdg/fold_class/install_test.sh`
- `pdg/fold_class/proteina` is a git submodule: clone with `--recurse-submodules`

## Conventions

- Data and pre-trained weights are on Zenodo (link in README.md); each module's README says where to unpack them.
- Configs are YAML under each module's `configs/`.
- Figures use `pdg.utils.plotting_config` (`apply_pub_rcparams`, `save_pdf_png`), saved as both PDF and PNG. Palette: teal = unguided, hotpink = ProteinGuide, slateblue = fine-tuning, orange = post-hoc filtered.
- `pdg/pbrr/AGENTS.md` holds working notes specific to the PbrR module.
