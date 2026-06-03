# Stability-Guided Inverse Folding with ProteinGuide

This module implements the **interpolative** experiment from the paper (Fig. 2), where ProteinGuide is used to guide ProteinMPNN (an AO-ARM inverse folding model) with a stability predictive model trained on large-scale experimental folding stability measurements.

## Overview

The goal is to generate sequences that:
1. **Fold correctly** into the desired backbone structure (RMSD <= 2 Angstrom)
2. **Are more stable** than the wild-type sequence (ddG <= 0)

ProteinMPNN is guided using a noisy stability classifier trained on the Mega-scale stability dataset (~669k variants across many mini-proteins). Through the training equivalence between AO-ARMs and masked discrete flow matching, ProteinMPNN can be sampled via Euler integration; this **flow-matching sampler is the default** and the headline ProteinGuide setting. The autoregressive decoder remains available for comparison.

## Methods Compared

- **ProteinGuide (FM)**: TAG guidance applied to the flow-matching sampler — the default.
- **ProteinGuide (AR)**: the same guidance on ProteinMPNN's autoregressive decoder.
- **Unguided**: ProteinMPNN sampling with no guidance (FM or AR).
- **Unguided (filtered)**: unguided samples, top-k filtered by the stability oracle under a wall-clock-matched budget.
- **Fine-tuning (FT/SFT)**: ProteinMPNN fine-tuned on stable sequences, filtered the same way.

## Pretrained Checkpoints

Download `pretrained_weights.tar.gz` from [Zenodo](https://zenodo.org/records/15635061)
and extract it into the module directory (the archive contains a top-level
`pretrained_weights/` folder):

```bash
tar -xzf pretrained_weights.tar.gz -C pdg/pmpnn_stability/
```

The scripts resolve every checkpoint relative to this directory (see `BASE_DIR`
in `pdg/pmpnn_stability/utils/__init__.py`). After extraction the layout is:

```
pdg/pmpnn_stability/pretrained_weights/
├── pmpnn_weights/
│   └── v_48_020.pt                      # base ProteinMPNN (the sampler)
├── stability_regression.pt              # stability oracle (scores ddG for evaluation)
├── pmpnn_sft.pt                         # fine-tuned ProteinMPNN (the FT baseline)
└── noisy_classifier_<cluster>_iter_1.pt # noisy stability classifier for guidance
                                         #   (one per cluster, e.g. _146_iter_1.pt)
```

What loads what:
- **Sampler**: `generate.py` loads `pmpnn_weights/v_48_020.pt`.
- **Guidance predictor**: for `--cluster C`, `generate.py` loads
  `noisy_classifier_C_iter_1.pt`.
- **Oracle** (scores every generated sequence): `stability_regression.pt`.
- **Fine-tuned (FT/SFT) baseline**: pass it explicitly with
  `--sft_weights_path pretrained_weights/pmpnn_sft.pt`.

The bundle ships the 8 plotted clusters' classifiers
(`noisy_classifier_{105,146,89,102,191,107,9,94}_iter_1.pt`).
Additionally, the stability dataset from [Tsuboyama et al. (2023)](https://www.nature.com/articles/s41586-023-06328-6) is required only for training models from scratch.

## Running the Experiment

### Quick start — guided generation

The default sampler is **flow matching** (Euler integration). You choose a name
for the run with `--experiment_name` (reuse the same name when building the
figures). To generate 100 ProteinGuide samples for one protein:

```bash
python pdg/pmpnn_stability/experiment/generate.py \
    --cluster 146 --guided --use_tag --experiment_name my_run
```

This writes `sequences.fa` and `metrics.json` (success rate, ddG, RMSD) under
`outputs/stability_guided_inverse_folding/my_run/146/`. Drop `--guided` for an
unguided baseline; add `--base_sampler ar` to use ProteinMPNN's autoregressive
decoder instead of flow matching.

### Full experiment (all proteins, all methods)

Generate each method for the 8 plotted proteins (clusters
`105 146 89 102 191 107 9 94`) into one shared run name, then build the figures
from that same name. Guided runs use flow matching by default; the filtered
baselines over-generate a pool that `make_figures.py` subsamples to the budget
(see Timing).

```bash
EXP=my_run   # your run name — used for both generation and the figures
C=146        # loop over the 8 clusters
# ProteinGuide (flow matching, the default sampler):
python pdg/pmpnn_stability/experiment/generate.py --cluster $C --guided --use_tag \
    --x1_temp 0.1 --guide_temp 0.01 --num_samples 100 --seed 42 \
    --experiment_name $EXP
# Unguided + FT baseline pools (over-generated for filtering; 500 comfortably
# exceeds the 150/300 filter budgets, so the figures are unchanged):
python pdg/pmpnn_stability/experiment/generate.py --cluster $C \
    --num_samples 500 --seed 42 --experiment_name $EXP
python pdg/pmpnn_stability/experiment/generate.py --cluster $C \
    --sft_weights_path pretrained_weights/pmpnn_sft.pt \
    --num_samples 500 --seed 42 --experiment_name $EXP

# Then build Fig. 2 from the same run:
python pdg/pmpnn_stability/figures/make_figures.py --experiment_name $EXP
```

For the AR comparison set, add `--base_sampler ar` to each command. (`--optimize`
and, for AR guided, `--tag_cache_steps 4` are timing-only flags used for the
wall-clock-matched budget — see Timing; they don't change the metrics.)

**Rough runtime** (single RTX 6000 Ada; wall-clock is dominated by ESM3 refold
scoring of every sample, which scales ~linearly with `--num_samples`):

| step | samples | per run |
| --- | --- | --- |
| guided (FM or AR) | 100 | ~30–40 s |
| unguided / FT pool | 500 | ~1–2 min |
| `make_figures.py` (all 8 clusters) | — | ~5 min |

So one cluster (all 6 methods) is ~7 min and the full 8-cluster sweep is ~1 h on
a single GPU. It parallelizes trivially across GPUs (one or two clusters each),
e.g. ~15 min split over 4. Each run reloads ESM3 (~15 s) and re-skips if its
outputs already exist, so it is safe to resume.

### Training the Noisy Classifier (Optional)

If training from scratch rather than using pretrained weights:
```bash
python pdg/pmpnn_stability/models/train_noisy_classifier_iterative.py
```

The classifier is initialized from the stability oracle and further trained on partially masked sequences.

### Training the SFT Baseline (Optional)

Fine-tune ProteinMPNN on all sequences more stable than wild-type (~100k sequences):
```bash
python pdg/pmpnn_stability/models/train_pmpnn_sft.py --config pdg/pmpnn_stability/models/sft_config.yaml
```

Hyperparameters (learning rate, weight decay) were selected via validation on held-out WT backbone clusters.

## Generating Figures

Pass the same `--experiment_name` you used for generation; figures are written to
`figures/<experiment_name>/`.

```bash
python pdg/pmpnn_stability/figures/make_figures.py --experiment_name my_run
```

This produces Fig. 2 from the paper: success rate bar plots, RMSD distributions, and stability distributions across all eight proteins.

## Timing

All samplers generate 100 sequences in at most ~10 s on a single RTX 6000 Ada
(AR: under 1 s, FM: 4–9 s for the mini-proteins used here), with or without
guidance, so in practice the wall-clock difference is negligible. For a
*controlled* wall-clock comparison, though, the pretrained ProteinMPNN is
already highly optimized — in particular, AR decoding caches prior positions'
per-layer states so only the newly-decoded position is computed each step (the
AO-ARM analog of KV-caching) — so the per-step predictor (TAG) calls can become
the bottleneck. To keep them from dominating, we sped up the predictor calls —
purely for timing; the guided sampling algorithm is unchanged:

- **Numerical** (`--optimize`): TF32 matmuls, `torch.compile` on the predictor
  decoder, and bf16 autocast for the predictor.
- **TAG-gradient reuse for AR** (`--tag_cache_steps N`): a TAG call computes a
  D×S gradient, but AR decoding only uses the S entries at the position being
  decoded. We recompute the gradient every N steps and reuse it in between
  (~N× fewer predictor calls). If the predictor were causal (causal attention),
  this would be exact and further amenable to KV-caching; with our bidirectional
  predictor the gradient at each step technically depends on the full current
  sequence, but reusing it over a small window (e.g. N=4) gives near-identical
  metrics in practice. We treat it as a predictor-side optimization, not a
  change to the guided sampler.

`experiment/benchmark.py --base_sampler {fm,ar}` measures the guided/unguided
wall-clock ratio per cluster; that ratio is the over-generation budget for the
filtered baselines in the figure (currently FM ≈150, AR ≈300 samples per 100
guided).


## Evaluation Criteria

For each of eight proteins, 100 sequences are generated per method:
- **Fold success**: predicted structure RMSD <= 2A (structure predicted by ESM3)
- **Stability success**: oracle-predicted ddG <= 0
- **Overall success**: both criteria satisfied

## Key Parameters

- **Guidance** (ProteinGuide): TAG (Taylor-Approximate Guidance), gamma = 100 (= `guide_temp` 0.01)
- **Sampling temperature** (`x1_temp`): 0.1
- **Default sampler**: flow matching (Euler, dt = 1/L for L Euler steps); AR via `--base_sampler ar`

## Repository Structure

```
pdg/pmpnn_stability/
├── experiment/
│   ├── benchmark.py      # Timing -> wall-clock-matched filter budgets
│   └── generate.py       # Per-protein generation (FM/AR, unguided/FT/guided); contains the AR sampler
├── models/
│   ├── train_noisy_classifier_iterative.py
│   ├── train_pmpnn_sft.py
│   └── sft_config.yaml
├── figures/
│   └── make_figures.py   # Fig. 2 (reads experiment outputs + the budgets above)
└── utils/
    ├── generate_utils.py # Model loading, conditioning inputs, metrics, scoring
    └── analyze_rocklin_dataset.py
```
