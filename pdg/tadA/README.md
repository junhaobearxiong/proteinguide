# TadA: Guided Design of Adenine Base Editors (Fig. 5)

This module uses ProteinGuide with FMIF and ESM3 to design TadA-derived adenine base editors (ABEs) with improved editing activity, guided by a Potts-model classifier trained on experimental enrichment data.

## Module structure

```
pdg/tadA/
├── sampling/
│   ├── tadA_round1_fmif.py     # Round 1 (unguided): FMIF sampling
│   ├── tadA_round2_fmif.py     # Round 2 (guided): FMIF + classifier guidance
│   ├── tadA_esm3_sampling.py   # ESM3 sampling (used as inverse-folding model)
│   └── predictor.py            # Potts classifier + guidance log-prob
├── release/                    # Public release: data + reproduction script
│   ├── data/                   # CSVs, structure, model checkpoints
│   ├── reproduce_figures.py    # Regenerates all release figures
│   └── README.md               # Release contents + reproduction instructions
├── utils/                      # WT sequences, alphabets, FASTA I/O
└── data/                       # Internal enrichment CSVs, PDB structure, sequences
```

## Experimental rounds

| Round | Library | Replicates | Generative model(s) | Data file |
|-------|---------|------------|---------------------|-----------|
| 1 | ESM3 + FMIF (unguided) | 2 | ESM3, FMIF | `release/data/round1_log_enrich.csv` |
| 2 | ESM3 + FMIF (ProteinGuide) | 3 | ESM3, FMIF + guidance | `release/data/round2_log_enrich.csv` |

Round 2 enrichments are mapped into Round 1 units via linear regression on overlapping (control) variants. The release CSVs contain the per-replicate enrichments, the median, the mapped value, the sequence, and the clean-predictor `log_prob`.

## Reproducing the figures

```bash
python pdg/tadA/release/reproduce_figures.py
```

See [`release/README.md`](release/README.md) for full details (CLI flags,
output file inventory, `--rescore` option for end-to-end predictor verification).
