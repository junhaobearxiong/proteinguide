from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import matplotlib

matplotlib.use("Agg")  # headless-safe; must be set before pyplot import

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from loguru import logger
from scipy.stats import spearmanr

from pdg.fitness.constants import DATA_DIR, FIGURES_DIR
from pdg.fitness.data import load_dataset
from pdg.fitness.datamodule import HoldoutConfig, SplitPolicy, split_fitness_dataframe
from pdg.fitness.utils import get_predicted_fitness
from pdg.utils.plotting_config import apply_pub_rcparams, figsize_from_full_width, save_pdf_png


SplitName = Literal["train", "val"]


@dataclass(frozen=True)
class DatasetSplit:
    train: pd.DataFrame
    val: pd.DataFrame


def _ensure_columns(df: pd.DataFrame, *, required: list[str], context: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"{context}: missing required columns {missing}. "
            f"Found columns: {sorted(df.columns.tolist())}"
        )


def _load_creilov_raw_splits() -> pd.DataFrame:
    """Return raw CreiLOV dataframe with standardized 'sequence' and 'split' columns.

    Note: this is used only to fetch the train/validation split labels, which are
    not preserved in the processed file written by `load_dataset`.
    """
    raw_path = DATA_DIR / "creilov_fitness.csv"
    if not raw_path.exists():
        raise FileNotFoundError(f"CreiLOV raw CSV not found: {str(raw_path)}")
    df_raw = pd.read_csv(raw_path)

    # Standardize sequence column name (mirrors pdg.fitness.data._standardize_columns)
    if "sequence" not in df_raw.columns:
        if "Combo" in df_raw.columns:
            df_raw = df_raw.copy()
            df_raw["sequence"] = df_raw["Combo"]
        else:
            raise ValueError(
                f"CreiLOV raw CSV must contain 'sequence' or 'Combo' column. "
                f"Found columns: {sorted(df_raw.columns.tolist())}"
            )

    _ensure_columns(df_raw, required=["sequence", "split"], context="creilov raw csv")
    df_raw = df_raw[["sequence", "split"]].copy()
    df_raw["sequence"] = df_raw["sequence"].astype(str)
    df_raw["split"] = df_raw["split"].astype(str)
    return df_raw


def load_train_val_split(dataset_name: str, *, seed: int) -> DatasetSplit:
    dataset_name = dataset_name.lower()
    if dataset_name not in {"creilov", "pabp", "ube4b"}:
        raise ValueError(
            f"dataset_name must be one of ['creilov','pabp','ube4b']; got {dataset_name!r}"
        )

    df = load_dataset(dataset_name)
    _ensure_columns(
        df,
        required=["sequence", "fitness", "num_mutations_from_wt"],
        context=f"load_dataset({dataset_name!r})",
    )
    df = df.copy()
    df["sequence"] = df["sequence"].astype(str)

    if dataset_name == "creilov":
        # Merge split labels from raw CSV onto the processed dataframe.
        df_splits = _load_creilov_raw_splits().drop_duplicates(subset=["sequence"])
        merged = df.merge(df_splits, on="sequence", how="left", validate="one_to_one")
        if merged["split"].isna().any():
            n_missing = int(merged["split"].isna().sum())
            raise ValueError(
                f"creilov: {n_missing} rows missing 'split' after merging raw CSV. "
                f"This indicates a mismatch between processed sequences and raw CSV sequences."
            )
        valid_splits = set(merged["split"].unique().tolist())
        expected = {"train", "validation"}
        if not expected.issubset(valid_splits):
            raise ValueError(
                f"creilov: expected split labels {sorted(expected)} but found {sorted(valid_splits)}"
            )
        train_df = merged[merged["split"] == "train"].drop(columns=["split"]).reset_index(
            drop=True
        )
        val_df = merged[merged["split"] == "validation"].drop(columns=["split"]).reset_index(
            drop=True
        )
        return DatasetSplit(train=train_df, val=val_df)

    # pabp / ube4b: exact split logic used by `FitnessDataModule` when holdout is disabled.
    train_df, val_df, holdout_df, _filtered = split_fitness_dataframe(
        df,
        dataset_name=dataset_name,
        holdout_cfg=HoldoutConfig(enabled=False),
        split_policy=SplitPolicy(task="classifier", train_frac=0.9, val_frac=0.1),
        seed=seed,
        splits_cache_dir=str(DATA_DIR / "splits"),
        overwrite_cache=False,
        holdout_val_max_samples=None,
        train_max_samples=None,
    )
    if len(holdout_df) != 0:
        raise RuntimeError(
            f"{dataset_name}: expected holdout_df to be empty with holdout disabled, "
            f"but got len={len(holdout_df)}"
        )
    return DatasetSplit(train=train_df, val=val_df)


def plot_num_mutations_barplot(
    df: pd.DataFrame, *, dataset_name: str, out_dir: Path
) -> tuple[str, str]:
    _ensure_columns(df, required=["num_mutations_from_wt"], context="mutation barplot")
    out_dir.mkdir(parents=True, exist_ok=True)

    df_nm = df["num_mutations_from_wt"].astype(int)
    # Only include >=1 mutations (exclude WT).
    df_nm = df_nm[df_nm >= 1]
    counts = (
        df_nm.value_counts()
        .sort_index()
        .rename("count")
        .reset_index()
        .rename(columns={"index": "num_mutations_from_wt"})
    )
    if len(counts) == 0:
        raise ValueError(
            f"{dataset_name}: no variants with num_mutations_from_wt >= 1 to plot"
        )

    sns.set_style("whitegrid")
    fig_w, fig_h = figsize_from_full_width(width_frac=0.35, aspect=0.65)
    fig, ax = plt.subplots(1, 1, figsize=(fig_w, fig_h))

    sns.barplot(
        data=counts,
        x="num_mutations_from_wt",
        y="count",
        ax=ax,
        color="0.35",
        edgecolor="white",
        linewidth=0.6,
    )

    ax.set_xlabel("Mutations from WT")
    ax.set_ylabel("Count")
    if dataset_name == "creilov":
        dataset_name_title = "CreiLOV"
    else:
        dataset_name_title = dataset_name.upper()
    ax.set_title(f"{dataset_name_title}: {len(df)} Variants in Total")
    ax.grid(axis="y", alpha=0.2, linestyle="-", linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_yscale("log")
    ax.set_ylim(bottom=1)

    # Keep x tick labels readable for dense mutation counts
    if counts["num_mutations_from_wt"].nunique() > 20:
        ax.tick_params(axis="x", labelrotation=90)

    out_path = out_dir / f"{dataset_name}_mutations_barplot"
    pdf_path, png_path = save_pdf_png(fig, out_path, dpi_png=300)
    plt.close(fig)
    logger.info(f"Saved mutation barplot to {pdf_path} and {png_path}")
    return pdf_path, png_path


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    if x.shape != y.shape:
        raise ValueError(f"Spearman inputs must match shape; got {x.shape} vs {y.shape}")
    if x.size < 2:
        return float("nan")
    return float(spearmanr(x, y).correlation)


def plot_measured_vs_oracle_scatter(
    split: DatasetSplit,
    *,
    dataset_name: str,
    out_dir: Path,
    batch_size: int,
) -> tuple[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    for frame_name, frame in [("train", split.train), ("val", split.val)]:
        _ensure_columns(
            frame,
            required=["sequence", "fitness"],
            context=f"{dataset_name} {frame_name} split",
        )

    df_train = split.train.copy()
    df_val = split.val.copy()
    df_train["set"] = "train"
    df_val["set"] = "val"
    df = pd.concat([df_train, df_val], ignore_index=True)
    df["sequence"] = df["sequence"].astype(str)

    logger.info(
        f"[{dataset_name}] Computing oracle predictions for n={len(df)} sequences (batch_size={batch_size})"
    )
    pred = get_predicted_fitness(
        df["sequence"].tolist(),
        models=None,
        batch_size=batch_size,
        dataset_name=dataset_name,
    )
    if pred.shape[0] != len(df):
        raise RuntimeError(
            f"[{dataset_name}] Oracle returned {pred.shape[0]} predictions for {len(df)} sequences"
        )
    df["predicted_fitness"] = pred.astype(float)
    df["measured_fitness"] = df["fitness"].astype(float)

    r_train = _spearman(
        df.loc[df["set"] == "train", "predicted_fitness"].to_numpy(),
        df.loc[df["set"] == "train", "measured_fitness"].to_numpy(),
    )
    r_val = _spearman(
        df.loc[df["set"] == "val", "predicted_fitness"].to_numpy(),
        df.loc[df["set"] == "val", "measured_fitness"].to_numpy(),
    )

    # Use seaborn jointplot (like pdg/tadA/figures/make_tadA_figures.py)
    sns.set_style("white")
    fig_w, _fig_h = figsize_from_full_width(width_frac=0.55, aspect=0.55)

    palette = {
        "train": sns.color_palette("Set2", n_colors=2)[0],
        "val": sns.color_palette("Set2", n_colors=2)[1],
    }

    g = sns.jointplot(
        data=df,
        x="predicted_fitness",
        y="measured_fitness",
        hue="set",
        kind="scatter",
        palette=palette,
        alpha=0.35 if dataset_name == "creilov" else 0.6,
        s=8,
        height=float(fig_w),  # inches
        space=0.1,
        # With hue, seaborn uses KDE marginals; only pass kdeplot-compatible kwargs.
        marginal_kws=dict(fill=False, common_norm=False),
    )
    for artist in g.ax_joint.collections:
        artist.set_rasterized(True)
    ax_main = g.ax_joint

    # Diagonal y=x line with shared limits
    x = df["predicted_fitness"].to_numpy()
    y = df["measured_fitness"].to_numpy()
    lo = float(np.min([x.min(), y.min()]))
    hi = float(np.max([x.max(), y.max()]))
    pad = 0.02 * (hi - lo + 1e-9)
    lo -= pad
    hi += pad
    ax_main.plot(
        [lo, hi], [lo, hi], linestyle=":", color="0.3", linewidth=0.8, zorder=0
    )
    ax_main.set_xlim(lo, hi)
    ax_main.set_ylim(lo, hi)

    ax_main.set_xlabel("Predicted Property Value (Oracle)")
    ax_main.set_ylabel("Measured Property Value")
    if dataset_name == "creilov":
        title = "CreiLOV"
    else:
        title = dataset_name.upper()
    ax_main.set_title(title)
    ax_main.grid(alpha=0.2, linewidth=0.5)
    ax_main.spines["top"].set_visible(False)
    ax_main.spines["right"].set_visible(False)

    # Put Spearman into legend labels.
    legend = ax_main.get_legend()
    if legend is not None:
        # seaborn hue levels are "train"/"val"
        for t in legend.texts:
            if t.get_text() == "train":
                t.set_text(f"Train (Spearman = {r_train:.2f})")
            elif t.get_text() == "val":
                t.set_text(f"Val (Spearman = {r_val:.2f})")
        legend.set_title("")
        legend.set_frame_on(False)
        legend._loc = 4  # lower right

    # No axis labels on the marginal KDE plots.
    g.ax_marg_x.set_xlabel("")
    g.ax_marg_y.set_ylabel("")
    # Avoid redundant tick labels on marginals.
    g.ax_marg_x.tick_params(axis="x", labelbottom=False)
    g.ax_marg_y.tick_params(axis="y", labelleft=False)
    if dataset_name == "creilov":
        title = "CreiLOV"
    else:
        title = dataset_name.upper()
    g.figure.suptitle(title)
    g.figure.subplots_adjust(top=0.95)
    out_path = out_dir / f"{dataset_name}_measured_vs_oracle"
    pdf_path, png_path = save_pdf_png(g.figure, out_path, dpi_png=300)
    plt.close(g.figure)
    logger.info(f"Saved measured-vs-oracle scatter to {pdf_path} and {png_path}")
    return pdf_path, png_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze datasets and oracle model performance (creilov, pabp, ube4b)."
    )
    parser.add_argument(
        "--datasets",
        type=str,
        nargs="*",
        default=["creilov", "pabp", "ube4b"],
        help="Datasets to analyze (subset of: creilov pabp ube4b).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed for pabp/ube4b train/val split (must match training to reproduce exact split).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=512,
        help="Batch size for oracle prediction.",
    )
    args = parser.parse_args()

    datasets = [d.lower() for d in args.datasets]
    for d in datasets:
        if d not in {"creilov", "pabp", "ube4b"}:
            raise ValueError(
                f"Invalid dataset {d!r}. Must be one of: creilov, pabp, ube4b."
            )

    apply_pub_rcparams()
    out_dir = FIGURES_DIR / "dataset_oracle"
    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Saving figures under: {str(out_dir.resolve())}")

    for dataset_name in datasets:
        logger.info(f"--- Dataset: {dataset_name} ---")
        split = load_train_val_split(dataset_name, seed=int(args.seed))

        # Barplot uses full dataset distribution (not train/val union).
        df_full = load_dataset(dataset_name)
        plot_num_mutations_barplot(df_full, dataset_name=dataset_name, out_dir=out_dir)

        # Scatter uses measured vs oracle predicted fitness, colored by train/val
        plot_measured_vs_oracle_scatter(
            split,
            dataset_name=dataset_name,
            out_dir=out_dir,
            batch_size=int(args.batch_size),
        )


if __name__ == "__main__":
    main()


