"""
Data loading and preprocessing utilities for protein fitness tasks.

Assumptions:
- All sequences are fixed-length and equal to the wild-type length.
- Raw CSVs may have dataset-specific column names; we standardize to:
  sequence, fitness, optional split, id, num_mutations_from_wt

This module provides:
- Global wild-type sequences for convenience imports
- Dataset loaders for GFP and CreiLOV
- Processing + caching of a standardized dataframe
- Simple split utilities
"""

from __future__ import annotations

import os
from typing import Dict, Optional, Tuple, Tuple as TypingTuple, List

import numpy as np
import pandas as pd

from pdg.fitness.constants import DATA_DIR, get_wt_seq, get_mutated_region
from pathlib import Path


def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize dataset columns to expected names.

    Maps common aliases to: sequence, fitness, split (optional), id (added if absent).
    """
    df = df.copy()

    # Map sequence column
    if "sequence" not in df.columns:
        if "Combo" in df.columns:
            df["sequence"] = df["Combo"]
        elif "seq" in df.columns:
            df["sequence"] = df["seq"]
        else:
            raise ValueError(
                "Could not find sequence column. Expected one of: sequence, Combo, seq"
            )

    # Map fitness column
    if "fitness" not in df.columns:
        for candidate in (
            "score",
            "Score",
            "fitness_score",
            "fitness_value",
            "log_fitness",
        ):
            if candidate in df.columns:
                df["fitness"] = df[candidate]
                break
        if "fitness" not in df.columns:
            raise ValueError(
                "Could not find fitness column. Expected one of: fitness, score, Score, fitness_score, fitness_value, log_fitness"
            )

    # Optional split column passthrough: keep if present
    # Add id if absent
    if "id" not in df.columns:
        df["id"] = np.arange(len(df))

    return df


def _hamming_distance(seq_a: str, seq_b: str) -> int:
    """Compute Hamming distance between two equal-length sequences."""
    if len(seq_a) != len(seq_b):
        raise ValueError(
            f"Sequences must be the same length for Hamming distance (got {len(seq_a)} vs {len(seq_b)})"
        )
    return sum(1 for a, b in zip(seq_a, seq_b) if a != b)


def _assert_fixed_length(
    df: pd.DataFrame, expected_length: int, seq_col: str = "sequence"
) -> None:
    """Ensure all sequences match the expected length (fixed-length requirement)."""
    lengths = df[seq_col].map(len)
    unique_lengths = lengths.unique()
    if len(unique_lengths) != 1 or unique_lengths[0] != expected_length:
        raise ValueError(
            f"All sequences must have fixed length equal to expected length {expected_length}. Found lengths: {sorted(unique_lengths.tolist())}"
        )


def process_df(
    df: pd.DataFrame,
    wt_seq: str,
    expected_length: int,
    seq_col: str = "sequence",
    columns_to_keep: Optional[List[str]] = [
        "sequence",
        "fitness",
        "num_mutations_from_wt",
    ],
) -> pd.DataFrame:
    """Add num_mutations_from_wt and cache processed dataframe.

    - Ensures fixed-length sequences equal to expected_length
    - Adds num_mutations_from_wt via Hamming distance
    - Saves to processed_path (creates directories), reuses if exists and not overwrite
    """
    df = _standardize_columns(df)
    _assert_fixed_length(df, expected_length, seq_col=seq_col)

    # Compute Hamming distance to WT
    df = df.copy()
    df["num_mutations_from_wt"] = df[seq_col].map(
        lambda s: _hamming_distance(s, wt_seq)
    )

    if columns_to_keep is not None:
        df = df[columns_to_keep]

    return df


# ------------------------------
# Dataset loaders
# ------------------------------


def load_dataset(
    dataset_name: str,
    processed_path: Optional[Path] = None,
    overwrite: bool = False,
) -> pd.DataFrame:
    """Load and process fitness data for a given dataset.

    Args:
        dataset_name: Name of the dataset (e.g., "gfp", "creilov", "aav", "ube4b", "pabp")
        processed_path: Path to the processed CSV file. If None, uses default location.
        overwrite: If True, reprocess even if processed file exists.

    Returns:
        Standardized dataframe with columns: sequence, fitness, num_mutations_from_wt

    Note:
        - WT sequences are full-length, but fitness datasets contain only the mutated region.
        - The mutated region is extracted from the full WT using get_mutated_region().
        - Sequences are validated against the mutated region length.
    """
    dataset_name = dataset_name.lower()

    # Set default processed path if not provided
    if processed_path is None:
        processed_path = DATA_DIR / f"{dataset_name}_processed.csv"
    else:
        processed_path = Path(processed_path)

    # Check if processed file exists
    if processed_path.exists() and not overwrite:
        return pd.read_csv(processed_path)

    # Infer raw path and check if it exists
    raw_path = Path(str(processed_path).replace("_processed.csv", "_fitness.csv"))
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Neither processed file '{processed_path}' nor raw file '{raw_path}' found."
        )

    # Load raw data
    df_raw = pd.read_csv(raw_path)
    df_raw = _standardize_columns(df_raw)

    # Get full-length WT and mutated region
    full_wt_seq = get_wt_seq(dataset_name)
    mutated_region = get_mutated_region(dataset_name)

    if not isinstance(mutated_region, list) or len(mutated_region) != 2:
        raise ValueError(
            f"get_mutated_region returned invalid format for {dataset_name}: {mutated_region}"
        )

    start_idx, end_idx = mutated_region[0], mutated_region[1]

    # Extract mutated region from full WT
    wt_seq = full_wt_seq[start_idx:end_idx]
    expected_length = len(wt_seq)

    # Validate that sequences match mutated region length
    if len(df_raw) > 0:
        sample_seq = str(df_raw.iloc[0]["sequence"])
        if len(sample_seq) != expected_length:
            raise ValueError(
                f"Dataset sequences have length {len(sample_seq)}, but mutated region WT has length {expected_length}. "
                f"Mutated region: [{start_idx}:{end_idx}] from full WT of length {len(full_wt_seq)}"
            )

    # Process dataframe
    df_processed = process_df(df_raw, wt_seq, expected_length)

    # Save processed file
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    df_processed.to_csv(processed_path, index=False)
    return df_processed


# ------------------------------
# Holdout split utility
# ------------------------------


def holdout_by_difficulty(
    df: pd.DataFrame,
    fitness_col: str = "fitness",
    percentile: TypingTuple[float, float] = (0.0, 1.0),
    min_mutant_dist: int = 0,
    top_quantile: float = 0.99,
    seq_col: str = "sequence",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Meta-level split into non-holdout (filtered) and holdout (OOD high-fitness).

    - Non-holdout ("filtered"): rows with fitness within [q_low, q_high]
    - Holdout ("test/OOD"): rows with fitness > q_high
    Returns (filtered_df, holdout_df)
    """
    if fitness_col not in df.columns:
        raise ValueError(f"fitness column '{fitness_col}' not in dataframe")
    q_low, q_high = percentile
    lower_value = df[fitness_col].quantile(q_low)
    upper_value = df[fitness_col].quantile(q_high)
    filtered = df[df[fitness_col].between(lower_value, upper_value)].copy()
    holdout = df[df[fitness_col] > upper_value].copy()
    if min_mutant_dist and min_mutant_dist > 0:
        top_thr = df[fitness_col].quantile(top_quantile)
        top_df = df[df[fitness_col] >= top_thr]
        top_seqs: List[str] = top_df[seq_col].astype(str).tolist()
        if len(top_seqs) > 0:

            def min_dist_to_top(s: str) -> int:
                return min(_hamming_distance(s, t) for t in top_seqs)

            filtered = filtered.copy()
            filtered["min_dist_to_top"] = (
                filtered[seq_col].astype(str).map(min_dist_to_top)
            )
            filtered = filtered[filtered["min_dist_to_top"] >= min_mutant_dist]
            filtered = filtered.drop(columns=["min_dist_to_top"])  # cleanup
    return filtered.reset_index(drop=True), holdout.reset_index(drop=True)
