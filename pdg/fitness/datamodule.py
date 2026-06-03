from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, List
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
import pytorch_lightning as pl
from loguru import logger

from pdg.fitness.data import (
    load_dataset,
    holdout_by_difficulty,
)
from pdg.fitness.utils import get_default_alphabet, esm_tokenize_seqs
from pdg.utils.model_utils import load_esm3_pretrained


def split_fitness_dataframe(
    df: pd.DataFrame,
    *,
    dataset_name: str,
    holdout_cfg: HoldoutConfig,
    split_policy: SplitPolicy,
    seed: int,
    splits_cache_dir: str,
    overwrite_cache: bool,
    holdout_val_max_samples: Optional[int] = None,
    train_max_samples: Optional[int] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split a fitness dataframe into train/val/holdout following FitnessDataModule.setup().

    This is factored out so analysis scripts can reuse the exact split logic
    without instantiating a DataModule (and without forcing tokenization/model loads).

    Returns:
        (train_df, val_df, holdout_df, filtered_df)
    """
    total_all = len(df)
    logger.info(f"[split_fitness_dataframe] Total samples: {total_all}")

    # Holdout by difficulty
    if holdout_cfg.enabled and split_policy.task != "oracle":
        ho_low, ho_high = holdout_cfg.percentile
        ho_low = max(0.0, min(1.0, ho_low))
        ho_high = max(0.0, min(1.0, ho_high))
        if ho_high < ho_low:
            ho_low, ho_high = ho_high, ho_low
        holdout_str = f"holdout_{ho_low:.3f}-{ho_high:.3f}"
        min_md = int(holdout_cfg.min_mutant_dist)
        top_q = float(holdout_cfg.top_quantile)
        if min_md > 0 and top_q < 1:
            holdout_str += f"_md{min_md}_topq{top_q:.2f}"

        split_filename = f"{dataset_name}_{holdout_str}.pt"
        split_cache_file = os.path.join(splits_cache_dir, split_filename)

        if os.path.exists(split_cache_file) and not overwrite_cache:
            logger.info(f"Loading cached splits from {split_cache_file}")
            split_indices = torch.load(split_cache_file)
            filtered_idx = split_indices["filtered_idx"]
            holdout_idx = split_indices["holdout_idx"]
            filtered = df.iloc[filtered_idx].reset_index(drop=True)
            holdout = df.iloc[holdout_idx].reset_index(drop=True)
        else:
            df_with_id = df.reset_index().rename(columns={"index": "__id__"})
            filtered_with_id, holdout_with_id = holdout_by_difficulty(
                df_with_id,
                percentile=holdout_cfg.percentile,
                min_mutant_dist=holdout_cfg.min_mutant_dist,
                top_quantile=holdout_cfg.top_quantile,
            )
            filtered_idx = filtered_with_id["__id__"].values
            holdout_idx = holdout_with_id["__id__"].values
            filtered = df.iloc[filtered_idx].reset_index(drop=True)
            holdout = df.iloc[holdout_idx].reset_index(drop=True)

            os.makedirs(os.path.dirname(split_cache_file), exist_ok=True)
            logger.info(f"Caching splits to {split_cache_file}")
            torch.save(
                {"filtered_idx": filtered_idx, "holdout_idx": holdout_idx},
                split_cache_file,
            )

        logger.info(
            f"[split_fitness_dataframe] Holdout by difficulty: non-holdout={len(filtered)}, "
            f"holdout={len(holdout)} (removed={total_all - len(filtered) - len(holdout)})"
        )
    else:
        filtered, holdout = df.copy(), df.iloc[0:0].copy()

    # Task-specific non-holdout splitting (SFT percentile filter)
    if split_policy.task == "sft" and split_policy.sft_threshold is not None:
        pre_thr = len(filtered)
        sft_thr = split_policy.sft_threshold
        if isinstance(sft_thr, (list, tuple)) and len(sft_thr) == 2:
            low_p, high_p = float(sft_thr[0]), float(sft_thr[1])
        else:
            low_p, high_p = float(sft_thr), 1.0

        low_p = max(0.0, min(1.0, low_p))
        high_p = max(0.0, min(1.0, high_p))
        if high_p < low_p:
            low_p, high_p = high_p, low_p

        thr_low = filtered["fitness"].quantile(low_p)
        thr_high = filtered["fitness"].quantile(high_p)
        filtered = filtered[
            (filtered["fitness"] >= thr_low) & (filtered["fitness"] <= thr_high)
        ].reset_index(drop=True)
        logger.info(
            f"[split_fitness_dataframe] SFT percentile range @ p=[{low_p:.2f}, {high_p:.2f}]: "
            f"thresholds=[{thr_low:.6f}, {thr_high:.6f}], kept={len(filtered)}, removed={pre_thr - len(filtered)}"
        )

    # Random split
    rng = np.random.RandomState(seed)
    idx = np.arange(len(filtered))
    rng.shuffle(idx)
    n_train = int(split_policy.train_frac * len(filtered))
    train_idx = idx[:n_train]
    val_idx = idx[n_train:]

    train_df = filtered.iloc[train_idx].reset_index(drop=True)
    val_df = filtered.iloc[val_idx].reset_index(drop=True)

    if train_max_samples is not None and len(train_df) > int(train_max_samples):
        orig_size = len(train_df)
        subsample_idx = np.arange(len(train_df))
        rng.shuffle(subsample_idx)
        train_df = train_df.iloc[subsample_idx[: int(train_max_samples)]].reset_index(
            drop=True
        )
        logger.info(
            f"[split_fitness_dataframe] Subsampled training set from {orig_size} to {len(train_df)} samples (seed={seed})"
        )

    if holdout_val_max_samples is not None and len(holdout) > int(holdout_val_max_samples):
        orig = len(holdout)
        holdout = holdout.sample(
            n=int(holdout_val_max_samples), random_state=42
        ).reset_index(drop=True)
        logger.info(
            f"[split_fitness_dataframe] Subsampled holdout for val: kept={len(holdout)}/{orig}"
        )

    def _log_stats(name: str, frame: pd.DataFrame) -> None:
        n = len(frame)
        if n == 0:
            logger.info(f"[split_fitness_dataframe] {name}: n=0")
            return
        s = frame["fitness"]
        logger.info(
            f"[split_fitness_dataframe] {name}: n={n}, fitness[min={float(s.min()):.6f}, "
            f"max={float(s.max()):.6f}, mean={float(s.mean()):.6f}, median={float(s.median()):.6f}]"
        )

    logger.info(
        f"[split_fitness_dataframe] Split sizes: train={len(train_df)}, val={len(val_df)}, holdout={len(holdout)}"
    )
    _log_stats("train", train_df)
    _log_stats("val", val_df)
    _log_stats("holdout", holdout)

    return train_df, val_df, holdout, filtered


@dataclass
class HoldoutConfig:
    enabled: bool = True
    percentile: Tuple[float, float] = (
        0.0,
        1.0,
    )  # medium/hard difficulty presets provided via config
    min_mutant_dist: int = 0
    top_quantile: float = 0.99


@dataclass
class SplitPolicy:
    # task: 'classifier' (clean/noisy) | 'sft'
    task: str = "classifier"
    # for classifier: random split of non-holdout into train/val
    # for sft: threshold filter on non-holdout before random split
    train_frac: float = 0.9
    val_frac: float = 0.1
    sft_threshold: Optional[Tuple[float, float]] = (
        None  # inclusive percentile range [low, high], e.g., (0.7, 1.0)
    )


class FitnessDataModule(pl.LightningDataModule):
    def __init__(
        self,
        dataset_name: str,
        processed_path: str,
        batch_size: int = 128,
        holdout_cfg: Optional[HoldoutConfig] = None,
        split_policy: Optional[SplitPolicy] = None,
        splits_cache_dir: str = "data/splits/",
        overwrite_cache: bool = False,
        tokenizer: str = "default",  # "default" (GGS/oracle) | "esm3"
        holdout_val_max_samples: Optional[int] = None,
        train_max_samples: Optional[int] = None,
        seed: int = 42,
    ):
        super().__init__()
        self.dataset_name = dataset_name.lower()
        self.processed_path = Path(processed_path)
        self.batch_size = batch_size
        self.holdout_cfg = holdout_cfg or HoldoutConfig()
        self.split_policy = split_policy or SplitPolicy()
        self.splits_cache_dir = splits_cache_dir
        self.overwrite_cache = overwrite_cache
        self.tokenizer = tokenizer
        self.holdout_val_max_samples = holdout_val_max_samples
        self.train_max_samples = train_max_samples
        self.seed = seed

        if self.train_max_samples is not None and self.train_max_samples <= 0:
            raise ValueError(
                f"train_max_samples must be positive, got {self.train_max_samples}"
            )

        self.df_all: Optional[pd.DataFrame] = None
        self.df_filtered: Optional[pd.DataFrame] = None
        self.df_holdout: Optional[pd.DataFrame] = None

        self.train_set = None
        self.val_set = None
        self.holdout_set = None

        self._setup_called = False

        if self.tokenizer == "esm3":
            self.model = load_esm3_pretrained()
        elif self.tokenizer == "default":
            self.alphabet = get_default_alphabet(self.dataset_name)
        else:
            raise ValueError(f"Unknown tokenizer: {self.tokenizer}")

    def prepare_data(self):
        self.df_all = load_dataset(
            dataset_name=self.dataset_name,
            processed_path=self.processed_path,
            overwrite=self.overwrite_cache,
        )

    def setup(self, stage: Optional[str] = None):
        if self._setup_called:
            return
        df = self.df_all
        assert df is not None
        train_df, val_df, holdout, filtered = split_fitness_dataframe(
            df,
            dataset_name=self.dataset_name,
            holdout_cfg=self.holdout_cfg,
            split_policy=self.split_policy,
            seed=self.seed,
            splits_cache_dir=self.splits_cache_dir,
            overwrite_cache=self.overwrite_cache,
            holdout_val_max_samples=self.holdout_val_max_samples,
            train_max_samples=self.train_max_samples,
        )

        # Convert to basic token index tensors if needed; here we keep placeholders
        # Expect external tokenization upstream; for now use dummy integer encoding (A=0..)
        def to_tokens(seqs: List[str]) -> torch.Tensor:
            if self.tokenizer == "esm3":
                tokens = esm_tokenize_seqs(seqs)
            else:
                # default/oracle-style tokenization placeholder
                tokens = torch.stack(
                    [
                        torch.tensor(
                            [self.alphabet.index(ch) for ch in seq], dtype=torch.long
                        )
                        for seq in seqs
                    ],
                    dim=0,
                )
            return tokens

        def df_to_tensorset(df_: pd.DataFrame) -> TensorDataset:
            if len(df_) == 0:
                # Create empty tensors with correct shape/dtype for empty holdout
                # Get sequence length from train_df or val_df
                if len(train_df) > 0:
                    sample_seq = train_df.iloc[0]["sequence"]
                    seq_len = len(sample_seq)
                elif len(val_df) > 0:
                    sample_seq = val_df.iloc[0]["sequence"]
                    seq_len = len(sample_seq)
                else:
                    # Fallback: use alphabet length as dummy (shouldn't happen)
                    seq_len = len(self.alphabet)
                xs = torch.empty((0, seq_len), dtype=torch.long)
                ys = torch.empty((0,), dtype=torch.float)
            else:
                xs = to_tokens(df_["sequence"].tolist())
                ys = torch.tensor(df_["fitness"].values, dtype=torch.float)
            return TensorDataset(xs, ys)

        self.train_set = df_to_tensorset(train_df)
        self.val_set = df_to_tensorset(val_df)

        self.holdout_set = df_to_tensorset(holdout)

        self.df_filtered = filtered
        self.df_holdout = holdout

        self._setup_called = True

    def train_dataloader(self):
        return DataLoader(
            self.train_set,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=0,
        )

    def val_dataloader(self):
        # Return both val and holdout for logging in validation loop
        return [
            DataLoader(
                self.val_set,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=0,
            ),
            DataLoader(
                self.holdout_set,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=0,
            ),
        ]


def _read_fasta_sequences(fasta_path: Path) -> List[str]:
    """Read sequences from a FASTA file."""
    seqs: List[str] = []
    with open(fasta_path, "r") as fh:
        current: List[str] = []
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current:
                    seqs.append("".join(current))
                    current = []
                continue
            current.append(line)
        if current:
            seqs.append("".join(current))
    return seqs


class JointFitnessDataModule(FitnessDataModule):
    """DataModule for joint fitness prediction with OOD sequences."""

    def __init__(
        self,
        dataset_name: str,
        processed_path: str,
        batch_size: int = 128,
        holdout_cfg: Optional[HoldoutConfig] = None,
        split_policy: Optional[SplitPolicy] = None,
        splits_cache_dir: str = "data/splits/",
        overwrite_cache: bool = False,
        tokenizer: str = "default",
        holdout_val_max_samples: Optional[int] = None,
        ood_fasta_path: Optional[str] = None,
        train_ood_fraction: float = 0.5,
        train_max_samples: Optional[int] = None,
        seed: int = 42,
    ):
        super().__init__(
            dataset_name=dataset_name,
            processed_path=processed_path,
            batch_size=batch_size,
            holdout_cfg=holdout_cfg,
            split_policy=split_policy,
            splits_cache_dir=splits_cache_dir,
            overwrite_cache=overwrite_cache,
            tokenizer=tokenizer,
            holdout_val_max_samples=holdout_val_max_samples,
            train_max_samples=train_max_samples,
            seed=seed,
        )
        self.ood_fasta_path = Path(ood_fasta_path) if ood_fasta_path else None
        self.train_ood_fraction = train_ood_fraction

    def setup(self, stage: Optional[str] = None):
        # Call parent setup to get in-family splits
        super().setup(stage)

        # Check if we've already processed OOD sequences (parent's _setup_called might not prevent our code from running multiple times)
        if hasattr(self, "_ood_setup_called") and self._ood_setup_called:
            return

        if self.ood_fasta_path is None:
            logger.warning(
                "[JointFitnessDataModule] No OOD fasta path provided, using in-family only"
            )
            # Still convert holdout to 3-tuple format
            holdout_in_family = self.holdout_set.tensors[0]  # x
            holdout_in_family_y = self.holdout_set.tensors[1]  # y
            holdout_flags = torch.ones(len(holdout_in_family), dtype=torch.long)
            self.holdout_set = TensorDataset(
                holdout_in_family, holdout_in_family_y, holdout_flags
            )

            # Convert train and val to 3-tuple format too
            train_in_family = self.train_set.tensors[0]
            train_in_family_y = self.train_set.tensors[1]
            train_flags = torch.ones(len(train_in_family), dtype=torch.long)
            self.train_set = TensorDataset(
                train_in_family, train_in_family_y, train_flags
            )

            val_in_family = self.val_set.tensors[0]
            val_in_family_y = self.val_set.tensors[1]
            val_flags = torch.ones(len(val_in_family), dtype=torch.long)
            self.val_set = TensorDataset(val_in_family, val_in_family_y, val_flags)

            self._ood_setup_called = True
            return

        if not self.ood_fasta_path.exists():
            raise FileNotFoundError(
                f"[JointFitnessDataModule] OOD FASTA file not found: {self.ood_fasta_path}"
            )

        # Load OOD sequences
        ood_sequences = _read_fasta_sequences(self.ood_fasta_path)
        logger.info(
            f"[JointFitnessDataModule] Loaded {len(ood_sequences)} OOD sequences from {self.ood_fasta_path}"
        )

        if len(ood_sequences) == 0:
            logger.warning(
                "[JointFitnessDataModule] No OOD sequences found in FASTA file"
            )
            # Still convert holdout to 3-tuple format
            holdout_in_family = self.holdout_set.tensors[0]  # x
            holdout_in_family_y = self.holdout_set.tensors[1]  # y
            holdout_flags = torch.ones(len(holdout_in_family), dtype=torch.long)
            self.holdout_set = TensorDataset(
                holdout_in_family, holdout_in_family_y, holdout_flags
            )

            # Convert train and val to 3-tuple format too
            train_in_family = self.train_set.tensors[0]
            train_in_family_y = self.train_set.tensors[1]
            train_flags = torch.ones(len(train_in_family), dtype=torch.long)
            self.train_set = TensorDataset(
                train_in_family, train_in_family_y, train_flags
            )

            val_in_family = self.val_set.tensors[0]
            val_in_family_y = self.val_set.tensors[1]
            val_flags = torch.ones(len(val_in_family), dtype=torch.long)
            self.val_set = TensorDataset(val_in_family, val_in_family_y, val_flags)

            self._ood_setup_called = True
            return

        # Tokenize OOD sequences
        def to_tokens(seqs: List[str]) -> torch.Tensor:
            if self.tokenizer == "esm3":
                tokens = esm_tokenize_seqs(seqs)
            else:
                tokens = torch.stack(
                    [
                        torch.tensor(
                            [self.alphabet.index(ch) for ch in seq], dtype=torch.long
                        )
                        for seq in seqs
                    ],
                    dim=0,
                )
            return tokens

        ood_tokens = to_tokens(ood_sequences)

        # Get in-family train and val datasets
        train_in_family = self.train_set.tensors[0]  # x
        train_in_family_y = self.train_set.tensors[1]  # y
        val_in_family = self.val_set.tensors[0]
        val_in_family_y = self.val_set.tensors[1]

        # Split OOD sequences into train and val sets first
        n_ood = len(ood_sequences)
        rng = np.random.RandomState(self.seed)
        ood_indices = np.arange(n_ood)
        rng.shuffle(ood_indices)

        # Use same split ratio as in-family data
        n_ood_train = int(self.split_policy.train_frac * n_ood)
        ood_train_indices = ood_indices[:n_ood_train]
        ood_val_indices = ood_indices[n_ood_train:]

        ood_tokens_train_split = ood_tokens[ood_train_indices]
        ood_tokens_val_split = ood_tokens[ood_val_indices]

        # Balance training set: duplicate or subsample OOD sequences for train
        n_in_family_train = len(train_in_family)
        n_ood_target_train = int(
            n_in_family_train * self.train_ood_fraction / (1 - self.train_ood_fraction)
        )
        n_ood_train_split = len(ood_tokens_train_split)

        if n_ood_train_split < n_ood_target_train:
            # Duplicate OOD sequences
            n_repeats = (n_ood_target_train // n_ood_train_split) + 1
            ood_tokens_train = ood_tokens_train_split.repeat(n_repeats, 1)[
                :n_ood_target_train
            ]
            logger.info(
                f"[JointFitnessDataModule] Duplicated OOD train sequences {n_repeats}x to reach target count: {n_ood_target_train} (from {n_ood_train_split})"
            )
        elif n_ood_train_split > n_ood_target_train:
            # Subsample OOD sequences
            indices = rng.choice(
                n_ood_train_split, size=n_ood_target_train, replace=False
            )
            ood_tokens_train = ood_tokens_train_split[indices]
            logger.info(
                f"[JointFitnessDataModule] Subsampled OOD train sequences from {n_ood_train_split} to {n_ood_target_train}"
            )
        else:
            ood_tokens_train = ood_tokens_train_split

        # Create OOD training data: (x, nan, 0)
        ood_train_y = torch.full((len(ood_tokens_train),), float("nan"))
        ood_train_flags = torch.zeros(len(ood_tokens_train), dtype=torch.long)

        # Combine in-family and OOD for training
        train_x = torch.cat([train_in_family, ood_tokens_train], dim=0)
        train_y = torch.cat([train_in_family_y, ood_train_y], dim=0)
        train_flags = torch.cat(
            [
                torch.ones(len(train_in_family), dtype=torch.long),
                ood_train_flags,
            ],
            dim=0,
        )
        self.train_set = TensorDataset(train_x, train_y, train_flags)

        logger.info(
            f"[JointFitnessDataModule] Training set: {len(train_in_family)} in-family + {len(ood_tokens_train)} OOD = {len(self.train_set)} total"
        )

        # For validation: use all available OOD val sequences (no balancing)
        ood_val_y = torch.full((len(ood_tokens_val_split),), float("nan"))
        ood_val_flags = torch.zeros(len(ood_tokens_val_split), dtype=torch.long)

        # Combine in-family and OOD for validation
        val_x = torch.cat([val_in_family, ood_tokens_val_split], dim=0)
        val_y = torch.cat([val_in_family_y, ood_val_y], dim=0)
        val_flags = torch.cat(
            [
                torch.ones(len(val_in_family), dtype=torch.long),
                ood_val_flags,
            ],
            dim=0,
        )
        self.val_set = TensorDataset(val_x, val_y, val_flags)

        logger.info(
            f"[JointFitnessDataModule] Validation set: {len(val_in_family)} in-family + {len(ood_tokens_val_split)} OOD = {len(val_x)} total"
        )

        # Convert holdout to 3-tuple format (in-family only, no OOD sequences)
        holdout_in_family = self.holdout_set.tensors[0]  # x
        holdout_in_family_y = self.holdout_set.tensors[1]  # y
        holdout_flags = torch.ones(len(holdout_in_family), dtype=torch.long)
        self.holdout_set = TensorDataset(
            holdout_in_family, holdout_in_family_y, holdout_flags
        )

        self._ood_setup_called = True
