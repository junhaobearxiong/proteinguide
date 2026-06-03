# TadA Release: data + reproduction script

This directory contains everything needed to reproduce the experimental and
predictor figures for the TadA ProteinGuide work, plus the model weights and
structure required to run the sampling pipeline under `pdg/tadA/sampling/`.

## Layout

```
release/
├── data/
│   ├── round1_log_enrich.csv         # Round 1 (unguided), 2 replicates, 1965 rows
│   ├── round2_log_enrich.csv         # Round 2 (ProteinGuided), 3 replicates, 1967 rows
│   ├── tadA_alphafold.pdb            # AlphaFold structure used by sampling
│   ├── potts_classifier_clean.pt     # Oracle predictor (round-1 fit)
│   ├── potts_classifier_noisy.pt     # Round-2 guidance predictor
│   └── fmif_no_abe8.pt               # Trained FMIF backbone for sampling
└── reproduce_figures.py              # Single script that regenerates all release figures
```

## CSV schemas

`round1_log_enrich.csv`:
- `name`, `log_enrich_1`, `log_enrich_2`, `log_enrich` (median of the two replicates),
  `sequence` (86 aa, WT region 81:end), `log_prob` (clean predictor),
  `model` (`fmif` / `esm3` / `wt`), `num_muts` (Hamming distance to TadA WT region).

`round2_log_enrich.csv`:
- `name`, `log_enrich_1`, `log_enrich_2`, `log_enrich_3`,
  `median_log_enrichment` (raw R2 median),
  `log_enrich` (R2 median linearly mapped into R1 units via regression on 109 control variants),
  `sequence`, `log_prob`, `model`, `num_muts`.

Both files are already filtered (`pre_counts > 10` across all replicates); raw
counts are not included.

## Reproducing the figures

```bash
python reproduce_figures.py
```

Default paths assume the CWD has access to `pdg/utils/plotting_config.py` and
`pdg/tadA/sampling/predictor.py` (i.e. run from the repo root). With no
arguments, this regenerates the following into `release/figures/`:

| File | Source data |
|------|-------------|
| `01_regression_fit` | R1/R2 median LE on 109 control variants |
| `02_r1_replicates` | R1 replicate scatter (rep1 vs rep2); overlap controls colored by R1 LE |
| `03_r2_replicates` | R2 replicate scatter (3 panels); overlap controls colored by R1 LE |
| `05_r1_colored_by_muts` / `06_r1_colored_by_model` | R1 replicate scatter |
| `07_r2_colored_by_muts` / `08_r2_colored_by_model` | R2 replicate scatter (3 panels) |
| `09_histogram_both_rounds_bootstrap` | Unguided/ProteinGuided histogram + 5th/95th-pct bootstrap mapping |
| `experimental_log_enrich_histogram` | Unguided vs ProteinGuided histogram (publication style) |
| `score_vs_wt_distance_experimental_{fmif,esm3}` | Experimental LE vs Hamming distance, per-model jointplot |
| `score_vs_wt_distance_log_prob_{fmif,esm3}` | Predictor log-prob vs Hamming distance, per-model jointplot |

CLI flags:
- `--out-dir DIR`: where to write figures (default: `./figures/`)
- `--data-dir DIR`: where to read CSVs + checkpoint (default: `./data/`)
- `--n-boot N` / `--bootstrap-seed K`: bootstrap iterations and RNG seed for plot 09 (defaults 1000, 0)
- `--rescore`: recompute the `log_prob` column from sequences using
  `potts_classifier_clean.pt` (requires GPU). Replaces shipped values; the
  recomputed values match the shipped column to float32 precision
  (max abs diff ≈ 1e-6).

## Notes

- `log_prob` is the output of `get_clean_predictor_log_prob_of_sequences()`
  (clean Potts predictor) on each `sequence`. Verified end-to-end against
  `pdg.tadA.figures.make_tadA_figures.score_sequences` to max abs diff 1.1e-6
  across all 1964 R2 rows.
- The overlap set used for the linear mapping is identified by name pattern
  (`fmif-0*`, `esm3-0*`, `wt_2`, `wt_3`) intersected across the two CSVs —
  109 variants in this release.
- The FMIF checkpoint default path in `pdg/tadA/sampling/tadA_round{1,2}_fmif.py`
  points to `model_weights/fmif_no_abe8/model_weights/epoch_last.pt`; for the
  release, override `--ckpt-path` (or whichever flag the sampling scripts use)
  to point at `pdg/tadA/release/data/fmif_no_abe8.pt`.
