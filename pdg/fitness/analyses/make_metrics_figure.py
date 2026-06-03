from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, TypedDict, Union

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")  # safe for headless runs; must be set before pyplot import
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.ticker import NullFormatter, NullLocator

import seaborn as sns

from loguru import logger

from pdg.fitness.constants import FIGURES_DIR
from pdg.utils.plotting_config import (
    apply_pub_rcparams,
    figsize_from_full_width,
    save_pdf_png,
    STANDARD_HATCH_PATTERN,
    STANDARD_HATCH_PATTERN_DENSE,
    STANDARD_REFERENCE_LINE_WIDTH,
    STANDARD_BAR_EDGE_WIDTH,
    STANDARD_BAR_ALPHA,
    STANDARD_BAR_ALPHA_OVERLAY,
    STANDARD_LEGEND_PATCH_ALPHA,
    STANDARD_REFERENCE_LINE_ALPHA,
    STANDARD_THRESHOLD_LINE_ALPHA,
    STANDARD_GRID_ALPHA,
    STANDARD_GRID_LINESTYLE,
    STANDARD_GRID_LINEWIDTH,
    STANDARD_ERRORBAR_CAPSIZE,
    STANDARD_ERRORBAR_LINEWIDTH,
)


apply_pub_rcparams()


class ExperimentConfigBase(TypedDict):
    run_dir: str


class ExperimentConfig(ExperimentConfigBase, total=False):
    """Per-experiment configuration for metric computation.

    - run_dir: Path to the generation run directory containing metrics CSVs.
    - subsample_k: If set, randomly subsample K unique sequences before computing metrics.
      Applied before top_k.
    - top_k: If set, keep the top K sequences by oracle_score (applied after subsample_k).
    """

    subsample_k: int
    top_k: int


ExperimentSpec = Union[str, ExperimentConfig]


_SUBSAMPLE_RANDOM_SEED: int = 0


def _validate_optional_positive_int(name: str, value: Optional[int]) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(
            f"{name} must be a positive int or None; got {value!r} (type={type(value)})"
        )
    return value


def _parse_experiment_spec(
    spec: ExperimentSpec,
    *,
    default_top_k: Optional[int],
    default_subsample_k: Optional[int],
) -> Tuple[str, Optional[int], Optional[int]]:
    """Return (run_dir, top_k, subsample_k) for an experiment spec.

    Accepts either:
    - run_dir as a plain string (backwards compatible)
    - dict with required 'run_dir' and optional 'top_k'/'subsample_k'
    """

    if isinstance(spec, str):
        run_dir = spec
        top_k = default_top_k
        subsample_k = default_subsample_k
    elif isinstance(spec, dict):
        if "run_dir" not in spec:
            raise ValueError(
                f"ExperimentConfig is missing required key 'run_dir': {spec}"
            )
        run_dir = spec["run_dir"]
        if not isinstance(run_dir, str):
            raise ValueError(
                f"ExperimentConfig['run_dir'] must be a str; got {run_dir!r} (type={type(run_dir)})"
            )
        top_k = spec.get("top_k", default_top_k)
        subsample_k = spec.get("subsample_k", default_subsample_k)
    else:
        raise ValueError(
            f"Experiment spec must be a run_dir str or ExperimentConfig dict; got {spec!r} (type={type(spec)})"
        )

    top_k = _validate_optional_positive_int("top_k", top_k)
    subsample_k = _validate_optional_positive_int("subsample_k", subsample_k)
    return run_dir, top_k, subsample_k


def _apply_subsample_then_topk(
    df_u: pd.DataFrame,
    *,
    subsample_k: Optional[int],
    top_k: Optional[int],
    seed: int = _SUBSAMPLE_RANDOM_SEED,
    topk_col: str,
) -> pd.DataFrame:
    """Apply subsampling before top-k selection on a unique-sequence dataframe."""

    if subsample_k is not None and len(df_u) > subsample_k:
        df_u = df_u.sample(n=subsample_k, random_state=seed).reset_index(drop=True)
        assert len(df_u) == subsample_k

    if top_k is not None and len(df_u) > top_k:
        df_u = df_u.nlargest(top_k, topk_col).reset_index(drop=True)
        assert len(df_u) == top_k

    return df_u


def _compute_success_counts(
    df: pd.DataFrame,
    thresholds: Dict[str, float],
    plddt_threshold: float = 0.8,
) -> Dict[str, Dict[str, int]]:
    """Compute success counts for different thresholds.

    Args:
        df: DataFrame with columns: sequence, oracle_score, novelty, plddt
        thresholds: Dict mapping threshold names (e.g., "90", "95", "100") to threshold values
        plddt_threshold: Minimum pLDDT value for success

    Returns:
        Dict mapping threshold names to dicts with "total" and "with_plddt" counts
    """
    results = {}

    # Filter sequences with novelty > 0
    df_novel = df[df["novelty"] > 0].copy()

    if len(df_novel) == 0:
        for thresh_name in thresholds.keys():
            results[thresh_name] = {"total": 0, "with_plddt": 0}
        return results

    # Get unique sequences
    df_unique = df_novel.drop_duplicates(subset=["sequence"], keep="first")

    for thresh_name, thresh_value in thresholds.items():
        # Filter by oracle_score > threshold
        df_success = df_unique[df_unique["oracle_score"] > thresh_value]
        total_count = len(df_success)

        # Count subset with plddt >= plddt_threshold
        if "plddt" in df_success.columns:
            df_success_plddt = df_success[
                df_success["plddt"].notna() & (df_success["plddt"] >= plddt_threshold)
            ]
            with_plddt_count = len(df_success_plddt)
        else:
            with_plddt_count = 0

        results[thresh_name] = {
            "total": total_count,
            "with_plddt": with_plddt_count,
        }

    return results


def _collect_cross_dataset_data(
    datasets_experiments: Dict[str, Dict[str, ExperimentSpec]],
    mask_levels: Optional[List[float]] = [1.0],
    plddt_threshold: float = 0.8,
    success_thresholds: Optional[List[int]] = None,
    top_k: Optional[int] = None,
    subsample_k: Optional[int] = None,
    ref_diversity_subsample: int = 1000,
) -> Tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    Dict[Tuple[str, str, float], int],
    Dict[str, Dict[str, float]],
    Dict[str, float],
]:
    """Collect metrics data from multiple datasets and samplers.

    Reference thresholds and the labeled fitness distribution are derived from
    the per-dataset full oracle cache (`<dataset>_oracle_fitness.csv`).
    """
    from pdg.fitness.metrics import (
        load_or_build_oracle_fitness_cache,
        _mean_pairwise_hamming,
        _min_hamming_to_reference,
    )
    from pdg.fitness.analyses.plot_generation_results import _parse_mf_from_suffix

    records_fitness: List[Dict] = []
    records_novelty: List[Dict] = []
    records_plddt: List[Dict] = []
    records_rmsd: List[Dict] = []
    diversity_summary: List[Dict] = []
    success_counts: List[Dict] = []
    refhold_records: List[Dict] = []
    sample_counts: Dict[Tuple[str, str, float], int] = {}  # (dataset, sampler, mf) -> count

    ref_thresholds: Dict[str, Dict[str, float]] = {}
    ref_diversity: Dict[str, float] = {}

    # Collect data from all datasets
    for dataset_name, run_dirs in datasets_experiments.items():
        # Load full-labeled oracle cache once per dataset.
        cache_df = load_or_build_oracle_fitness_cache(dataset_name.lower())
        ref_oracle_fitness = cache_df["oracle_fitness"].to_numpy()

        # Compute thresholds from the full labeled set
        if success_thresholds is None:
            ref_thresholds[dataset_name] = {
                "80": float(np.percentile(ref_oracle_fitness, 80)),
                "90": float(np.percentile(ref_oracle_fitness, 90)),
                "100": float(np.percentile(ref_oracle_fitness, 100)),
            }
        else:
            ref_thresholds[dataset_name] = {
                str(k): float(np.percentile(ref_oracle_fitness, int(k)))
                for k in success_thresholds
            }

        # Reference diversity over labeled sequences (subsample for speed)
        ref_seqs = cache_df["sequence"].astype(str).tolist()
        if len(ref_seqs) > 1:
            if ref_diversity_subsample is not None and len(ref_seqs) > ref_diversity_subsample:
                import random
                sampled_seqs = random.sample(ref_seqs, ref_diversity_subsample)
                ref_diversity[dataset_name] = _mean_pairwise_hamming(sampled_seqs)
            else:
                ref_diversity[dataset_name] = _mean_pairwise_hamming(ref_seqs)
        else:
            ref_diversity[dataset_name] = 0.0

        # Labeled fitness records for overlay in the fitness figure
        refhold_records.extend([
            {"dataset": dataset_name, "group": "Labeled", "value": float(v)}
            for v in cache_df["oracle_fitness"].tolist()
        ])

        # Now loop through samplers (reference data already loaded)
        for run_label, run_spec in run_dirs.items():
            run_dir_str, exp_top_k, exp_subsample_k = _parse_experiment_spec(
                run_spec,
                default_top_k=top_k,
                default_subsample_k=subsample_k,
            )
            run_path = Path(run_dir_str).resolve()
            if not run_path.exists():
                logger.warning(f"run_dir not found: {str(run_path)}, skipping")
                continue

            # Load metrics CSV files
            metrics_files = sorted(run_path.glob("metrics_mf_*.csv"))
            if len(metrics_files) == 0:
                metrics_files = sorted(run_path.glob("metrics.csv"))
            if len(metrics_files) == 0:
                logger.warning(f"No metrics CSVs found in {run_path}, skipping")
                continue

            for csv_path in metrics_files:
                name = csv_path.stem
                suffix = name.replace("metrics", "")
                mf = _parse_mf_from_suffix(suffix)
                if pd.isna(mf):
                    mf = 1.0

                # Filter by mask_levels if specified
                if mask_levels is not None and mf not in mask_levels:
                    continue

                df = pd.read_csv(csv_path)

                # Track sample count BEFORE subsample/top-k
                raw_count = len(df)

                # Apply per-experiment subsample before top-k (as requested) on the full
                # (potentially duplicated) sample set.
                df_sel = _apply_subsample_then_topk(
                    df,
                    subsample_k=exp_subsample_k,
                    top_k=exp_top_k,
                    topk_col="oracle_score",
                )
                # Denominator for success-rate normalization in plots
                sample_counts[(dataset_name, run_label, mf)] = len(df_sel)

                # Metrics and unique-success counts are computed on unique sequences.
                df_u = df_sel.drop_duplicates(subset=["sequence"], keep="first").copy()

                # Recompute novelty against the full labeled cache. The on-disk
                # `novelty` column is ignored — plot-time novelty is the
                # authoritative value, independent of when the CSV was written.
                gen_seqs = df_u["sequence"].astype(str).tolist()
                df_u["novelty"] = _min_hamming_to_reference(gen_seqs, ref_seqs)

                # Vectorize data collection instead of iterrows
                fitness_vals = df_u["oracle_score"].astype(float).tolist()
                novelty_vals = df_u["novelty"].astype(float).tolist()

                records_fitness.extend([
                    {"dataset": dataset_name, "sampler": run_label, "value": v}
                    for v in fitness_vals
                ])
                records_novelty.extend([
                    {"dataset": dataset_name, "sampler": run_label, "value": v}
                    for v in novelty_vals
                ])

                # Collect plddt and rmsd (may be missing)
                if "plddt" in df_u.columns:
                    plddt_mask = df_u["plddt"].notna()
                    if plddt_mask.any():
                        plddt_vals = df_u.loc[plddt_mask, "plddt"].astype(float).tolist()
                        records_plddt.extend([
                            {"dataset": dataset_name, "sampler": run_label, "value": v}
                            for v in plddt_vals
                        ])

                if "rmsd" in df_u.columns:
                    rmsd_mask = df_u["rmsd"].notna()
                    if rmsd_mask.any():
                        rmsd_vals = df_u.loc[rmsd_mask, "rmsd"].astype(float).tolist()
                        records_rmsd.extend([
                            {"dataset": dataset_name, "sampler": run_label, "value": v}
                            for v in rmsd_vals
                        ])

                # Compute diversity using mean pairwise Hamming
                seqs_u = df_u["sequence"].astype(str).tolist()
                if len(seqs_u) > 1:
                    div_mean = _mean_pairwise_hamming(seqs_u)
                else:
                    div_mean = 0.0

                diversity_summary.append({
                    "dataset": dataset_name,
                    "sampler": run_label,
                    "median": div_mean,  # Keep name as "median" for compatibility
                })

                # Compute success counts (use already-loaded thresholds)
                if dataset_name in ref_thresholds:
                    counts = _compute_success_counts(
                        df_u, ref_thresholds[dataset_name], plddt_threshold
                    )

                    for thresh_name, count_dict in counts.items():
                        success_counts.append({
                            "dataset": dataset_name,
                            "sampler": run_label,
                            "threshold": thresh_name,
                            "total": count_dict["total"],
                            "with_plddt": count_dict["with_plddt"],
                        })

                logger.info(
                    f"[{dataset_name}] Sampler: {run_label}, Mask fraction: {mf:.2f}, "
                    f"Total samples (raw): {raw_count}, "
                    f"Samples used (pre-dedup): {len(df_sel)}, "
                    f"Unique samples used: {len(df_u)}, "
                    f"subsample_k={exp_subsample_k}, top_k={exp_top_k}"
                )

    # Create DataFrames
    df_fit = pd.DataFrame(records_fitness)
    df_nov = pd.DataFrame(records_novelty)
    df_plddt = pd.DataFrame(records_plddt) if len(records_plddt) > 0 else pd.DataFrame()
    df_rmsd = pd.DataFrame(records_rmsd) if len(records_rmsd) > 0 else pd.DataFrame()
    df_div = pd.DataFrame(diversity_summary)
    df_success = (
        pd.DataFrame(success_counts) if len(success_counts) > 0 else pd.DataFrame()
    )
    df_refhold_fitness = (
        pd.DataFrame(refhold_records) if len(refhold_records) > 0 else pd.DataFrame()
    )

    return (
        df_fit,
        df_nov,
        df_plddt,
        df_rmsd,
        df_div,
        df_success,
        df_refhold_fitness,
        sample_counts,
        ref_thresholds,
        ref_diversity,
    )

def _get_palette_dict(
    samplers: List[str], palette: Optional[Any] = None
) -> Tuple[Dict[str, Any], List[str]]:
    """Convert palette input to a dict mapping sampler names to colors.

    Args:
        samplers: List of sampler names
        palette: None, Dict[str, str], or List[str] of colors

    Returns:
        Tuple of (dict mapping sampler names to colors, ordered list of samplers)
        If palette is a dict, samplers are ordered by dict keys.
    """
    if palette is None:
        num_samplers = len(samplers)
        colors = (
            sns.color_palette("Set2", n_colors=num_samplers)
            if num_samplers <= 8
            else sns.color_palette("husl", n_colors=num_samplers)
        )
        return {label: colors[i] for i, label in enumerate(samplers)}, samplers
    elif isinstance(palette, dict):
        # Order samplers by palette dict keys
        ordered_samplers = [s for s in palette.keys() if s in samplers]
        # Add any samplers not in palette (with default colors)
        remaining = [s for s in samplers if s not in palette]
        if remaining:
            num_remaining = len(remaining)
            default_colors = (
                sns.color_palette("Set2", n_colors=num_remaining)
                if num_remaining <= 8
                else sns.color_palette("husl", n_colors=num_remaining)
            )
            for i, s in enumerate(remaining):
                palette[s] = default_colors[i]
            ordered_samplers.extend(remaining)
        return palette, ordered_samplers
    elif isinstance(palette, list):
        if len(palette) < len(samplers):
            raise ValueError(f"Palette list has {len(palette)} colors but {len(samplers)} samplers")
        return {label: palette[i] for i, label in enumerate(samplers)}, samplers
    else:
        raise ValueError(f"Invalid palette type: {type(palette)}")


def plot_unique_success_cross_dataset(
    df_success: pd.DataFrame,
    sample_counts: Dict[Tuple[str, str, float], int],
    ref_thresholds: Dict[str, Dict[str, float]],
    mask_levels: Optional[List[float]] = [1.0],
    plddt_threshold: float = 0.8,
    fig_name: str = "metrics_unique_success_cross_dataset.png",
    output_dir: Optional[str] = None,
    palette: Optional[Any] = None,
    log_scale: bool = False,
    width_frac: float = 1.0,
) -> str:
    """Generate figure with 3 subplots (one per dataset) showing unique successes.

    Each subplot has thresholds on x-axis and samplers as hue.

    Args:
        df_success: DataFrame with success counts
        sample_counts: Dict mapping (dataset, sampler, mf) -> count
        ref_thresholds: Dict mapping dataset -> {threshold_name: threshold_value}
        mask_levels: Optional list of mask fractions to include
        plddt_threshold: Minimum pLDDT value for success
        fig_name: Output figure filename
        output_dir: Optional output directory
        palette: Optional palette (Dict[str, str] or List[str])

    Returns:
        Path to saved figure
    """

    if len(df_success) == 0:
        raise ValueError("No success data collected")

    # Get all unique samplers and datasets
    all_samplers_raw = sorted(df_success["sampler"].unique())
    all_datasets = sorted(df_success["dataset"].unique())
    if len(all_datasets) != 3:
        logger.warning(f"Expected 3 datasets, found {len(all_datasets)}")

    # Get palette and ordered samplers
    hue_palette, all_samplers = _get_palette_dict(all_samplers_raw, palette)

    sns.set_style("whitegrid")
    # Old recommended proportion: (20, 6) -> aspect = 0.3
    fig_w, fig_h = figsize_from_full_width(width_frac=width_frac, aspect=0.3)
    # Slightly taller than the old 0.3 aspect, since these get small in absolute
    # terms for narrow widths and need room for labels/legend.
    fig, axes = plt.subplots(1, 3, figsize=(fig_w, fig_h * 1.35), sharey=True)

    # Get thresholds from first dataset (should be same for all)
    first_dataset = all_datasets[0]
    thresholds = list(ref_thresholds[first_dataset].keys())

    # Get single mask fraction (assuming all use same)
    mf = mask_levels[0] if mask_levels else 1.0

    for ax_idx, dataset_name in enumerate(all_datasets):
        ax = axes[ax_idx]

        x_positions = np.arange(len(thresholds))
        width = 0.8 / len(all_samplers)

        for run_idx, sampler in enumerate(all_samplers):
            totals = []
            plddts = []
            totals_stderr = []
            sample_count = sample_counts.get((dataset_name, sampler, mf), 0)

            for thresh in thresholds:
                subset = df_success[
                    (df_success["dataset"] == dataset_name)
                    & (df_success["sampler"] == sampler)
                    & (df_success["threshold"] == thresh)
                ]
                if len(subset) > 0:
                    total_count = subset["total"].iloc[0]
                    plddt_count = subset["with_plddt"].iloc[0]
                    if sample_count > 0:
                        totals.append((total_count / sample_count) * 100)
                        plddts.append((plddt_count / sample_count) * 100)
                        p = float(total_count) / float(sample_count)
                        totals_stderr.append(
                            float(np.sqrt(p * (1.0 - p) / float(sample_count)) * 100.0)
                        )
                    else:
                        totals.append(0)
                        plddts.append(0)
                        totals_stderr.append(0)
                else:
                    totals.append(0)
                    plddts.append(0)
                    totals_stderr.append(0)

            offset = (run_idx - len(all_samplers) / 2 + 0.5) * width
            color = hue_palette[sampler]
            yerr_plot = list(totals_stderr)

            # Draw total bars
            ax.bar(
                x_positions + offset,
                totals,
                width,
                label=sampler if ax_idx == 0 else "",
                color=color,
                alpha=STANDARD_BAR_ALPHA,
                edgecolor="white",
                linewidth=STANDARD_BAR_EDGE_WIDTH,
                yerr=yerr_plot,
                capsize=1,
                error_kw={"elinewidth": STANDARD_ERRORBAR_LINEWIDTH, "capthick": STANDARD_ERRORBAR_LINEWIDTH},
            )

            # Draw hatched overlay for plddt portion
            ax.bar(
                x_positions + offset,
                plddts,
                width,
                color=color,
                alpha=STANDARD_BAR_ALPHA_OVERLAY,
                hatch=STANDARD_HATCH_PATTERN_DENSE,
                edgecolor="white",
                linewidth=STANDARD_BAR_EDGE_WIDTH,
            )

        ax.set_xticks(x_positions)
        ax.set_xticklabels([f"{thresh}%" for thresh in thresholds])
        ax.set_xlabel("Success Threshold")
        ax.set_ylabel("Success (%)")
        ax.set_title(dataset_name)
        ax.grid(axis="y", alpha=STANDARD_GRID_ALPHA, linestyle=STANDARD_GRID_LINESTYLE, linewidth=STANDARD_GRID_LINEWIDTH)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        # Spine widths follow rcParams.

        if log_scale:
            # Symlog: linear in [0, 1) and log above 1%. Lets the axis reach 0
            # so error bars below 1% remain visible without losing log spacing
            # at the high end. linscale shrinks the linear segment so it
            # doesn't dominate the panel.
            ax.set_yscale("symlog", linthresh=1.0, linscale=0.35)
            ax.set_ylim(bottom=0)
            ax.yaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_minor_formatter(NullFormatter())

    # Add legend - move closer
    if len(all_samplers) > 1:
        legend_elements = [
            mpatches.Patch(
                facecolor=hue_palette[sampler],
                label=sampler,
                alpha=STANDARD_LEGEND_PATCH_ALPHA,
                edgecolor="white",
                linewidth=STANDARD_BAR_EDGE_WIDTH,
            )
            for sampler in all_samplers
        ]
        # Put legend above (no horizontal squeeze at small widths).
        fig.legend(
            handles=legend_elements,
            frameon=False,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.0),
            ncol=len(legend_elements),
            columnspacing=1.0,
            handlelength=1.2,
        )

    # Keep title short for small figures; details belong in caption.
    fig.suptitle("Success (%)", y=1.08)

    fig.tight_layout(rect=[0, 0, 1.0, 0.98])

    # Save figure
    if output_dir is None:
        output_dir = FIGURES_DIR
    else:
        output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / fig_name
    save_pdf_png(fig, out_path, dpi_png=300)
    plt.close(fig)
    logger.info(f"Saved unique success figure to {str(out_path)}")
    return str(out_path)


def plot_fitness_cross_dataset(
    df_fit: pd.DataFrame,
    df_refhold_fitness: pd.DataFrame,
    fig_name: str = "metrics_fitness_cross_dataset.png",
    output_dir: Optional[str] = None,
    palette: Optional[Any] = None,
    quantile_linewidth: float = 0.35,
    use_boxplot: bool = True,
    width_frac: float = 1.0,
) -> str:
    """Oracle-predicted fitness across datasets, one subplot per dataset.

    The labeled fitness distribution is overlaid as a single 'Labeled' group
    on the right of each subplot.
    """

    if len(df_fit) == 0:
        raise ValueError("No fitness data collected")

    # Get all unique samplers and datasets
    all_samplers_raw = sorted(df_fit["sampler"].unique())
    all_datasets = sorted(df_fit["dataset"].unique())
    if len(all_datasets) != 3:
        logger.warning(f"Expected 3 datasets, found {len(all_datasets)}")

    # Get palette and ordered samplers
    hue_palette, all_samplers = _get_palette_dict(all_samplers_raw, palette)

    ref_categories = ["Labeled"]

    sns.set_style("whitegrid")
    # Old recommended proportion: (20, 6) -> aspect = 0.3
    fig_w, fig_h = figsize_from_full_width(width_frac=width_frac, aspect=0.3)
    fig, axes = plt.subplots(1, 3, figsize=(fig_w, fig_h * 1.35))

    for ax_idx, dataset_name in enumerate(all_datasets):
        ax = axes[ax_idx]

        # Filter data for this dataset
        df_gen = df_fit[df_fit["dataset"] == dataset_name].copy()
        df_gen["run_label"] = pd.Categorical(
            df_gen["sampler"], categories=all_samplers, ordered=True
        )

        # Create palette list in order
        palette_list = [hue_palette[label] for label in all_samplers]

        # Prepare x-axis categories: samplers first, then reference
        x_categories = all_samplers + ref_categories

        # Plot generated data
        df_gen["x_col"] = df_gen["sampler"]
        df_gen["x_col"] = pd.Categorical(
            df_gen["x_col"], categories=all_samplers, ordered=True
        )

        # Add reference/holdout data and combine
        df_combined = df_gen.copy()
        ref_start_pos = len(all_samplers)
        
        if len(df_refhold_fitness) > 0:
            df_refhold = df_refhold_fitness[
                df_refhold_fitness["dataset"] == dataset_name
            ].copy()

            if len(df_refhold) > 0:
                df_refhold["x_col"] = "Labeled"

                # Add a dummy "sampler" column for reference (will be gray)
                df_refhold["run_label"] = "Labeled"
                
                # Combine with generated data
                df_combined = pd.concat([df_gen, df_refhold], ignore_index=True)
                
                # Update x_col to include reference categories
                df_combined["x_col"] = pd.Categorical(
                    df_combined["x_col"], categories=x_categories, ordered=True
                )

        # Plot combined data
        if use_boxplot:
            sns.boxplot(
                data=df_combined[df_combined["x_col"].isin(all_samplers)],
                x="x_col",
                y="value",
                hue="run_label",
                ax=ax,
                palette=palette_list,
                width=0.6,
            )
            # Plot reference separately
            if len(df_refhold_fitness) > 0 and len(df_refhold) > 0:
                sns.boxplot(
                    data=df_combined[df_combined["x_col"].isin(ref_categories)],
                    x="x_col",
                    y="value",
                    ax=ax,
                    color="gray",
                    width=0.4,
                )
        else:
            sns.violinplot(
                data=df_combined[df_combined["x_col"].isin(all_samplers)],
                x="x_col",
                y="value",
                hue="run_label",
                ax=ax,
                palette=palette_list,
                inner="quartile",
                inner_kws=dict(linewidth=quantile_linewidth),
                linewidth=0.5,
                width=0.7,
            )
            # Plot reference separately
            if len(df_refhold_fitness) > 0 and len(df_refhold) > 0:
                sns.violinplot(
                    data=df_combined[df_combined["x_col"].isin(ref_categories)],
                    x="x_col",
                    y="value",
                    ax=ax,
                    color="gray",
                    inner="quartile",
                    inner_kws=dict(linewidth=quantile_linewidth),
                    linewidth=0.5,
                    width=0.4,
                )

        # Update x-axis labels
        ax.set_xticklabels(x_categories, rotation=45, ha="right")

        # Add vertical separator if reference data exists
        if len(df_refhold_fitness) > 0 and len(df_refhold) > 0:
            sep_pos = ref_start_pos - 0.5
            ax.axvline(sep_pos, color="gray", linestyle="--", linewidth=STANDARD_REFERENCE_LINE_WIDTH, alpha=STANDARD_REFERENCE_LINE_ALPHA)

        ax.set_xlabel("Method")
        ax.set_ylabel("Predicted Property Value")
        ax.set_title(dataset_name)
        ax.grid(axis="y", alpha=STANDARD_GRID_ALPHA, linestyle=STANDARD_GRID_LINESTYLE, linewidth=STANDARD_GRID_LINEWIDTH)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        # Spine widths follow rcParams.

    # Add legend outside the plot area (to the right of all subplots) - move closer
    if len(all_samplers) > 1:
        legend_elements = [
            mpatches.Patch(facecolor=hue_palette[sampler], label=sampler, alpha=STANDARD_LEGEND_PATCH_ALPHA, edgecolor="white", linewidth=STANDARD_BAR_EDGE_WIDTH)
            for sampler in all_samplers
        ]
        fig.legend(
            handles=legend_elements,
            frameon=False,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.0),
            ncol=len(legend_elements),
            columnspacing=1.0,
            handlelength=1.2,
        )

    fig.suptitle("Oracle Predicted Property Value", y=1.08)

    fig.tight_layout(rect=[0, 0, 1.0, 0.98])

    # Save figure
    if output_dir is None:
        output_dir = FIGURES_DIR
    else:
        output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / fig_name
    save_pdf_png(fig, out_path, dpi_png=300)
    plt.close(fig)
    logger.info(f"Saved fitness figure to {str(out_path)}")
    return str(out_path)


def plot_novelty_cross_dataset(
    df_nov: pd.DataFrame,
    fig_name: str = "metrics_novelty_cross_dataset.png",
    output_dir: Optional[str] = None,
    palette: Optional[Any] = None,
    quantile_linewidth: float = 0.7,
    use_boxplot: bool = True,
    width_frac: float = 0.5,
) -> str:
    """Generate figure showing novelty across datasets.

    Bars grouped by dataset, hue = samplers. Excludes "Unguided" sampler.

    Args:
        df_nov: DataFrame with novelty data
        fig_name: Output figure filename
        output_dir: Optional output directory
        palette: Optional palette (Dict[str, str] or List[str])
        quantile_linewidth: Line width for quartile lines

    Returns:
        Path to saved figure
    """

    if len(df_nov) == 0:
        raise ValueError("No novelty data collected")

    # Filter out "Unguided"
    df_nov = df_nov[~df_nov["sampler"].str.contains("Unguided")].copy()

    if len(df_nov) == 0:
        raise ValueError("No novelty data after filtering out Unguided")

    # Get all unique samplers and datasets
    all_samplers_raw = sorted(df_nov["sampler"].unique())
    all_datasets = sorted(df_nov["dataset"].unique())

    # Get palette and ordered samplers
    hue_palette, all_samplers = _get_palette_dict(all_samplers_raw, palette)

    sns.set_style("whitegrid")
    # Old recommended proportion: (6, 6) -> aspect = 1.0
    fig_w, fig_h = figsize_from_full_width(width_frac=width_frac, aspect=1.0)
    fig, ax = plt.subplots(1, 1, figsize=(fig_w, fig_h))

    # Prepare data for plotting
    df_plot = df_nov.copy()
    df_plot["x_col"] = df_plot["dataset"]
    df_plot["run_label"] = pd.Categorical(
        df_plot["sampler"], categories=all_samplers, ordered=True
    )

    # Create palette list in order
    palette_list = [hue_palette[label] for label in all_samplers]

    # Plot
    if use_boxplot:
        sns.boxplot(
            data=df_plot,
            x="x_col",
            y="value",
            hue="run_label",
            ax=ax,
            palette=palette_list,
            width=0.7,
        )
    else:
        sns.violinplot(
            data=df_plot,
            x="x_col",
            y="value",
            hue="run_label",
            ax=ax,
            palette=palette_list,
            inner="quartile",
            cut=0,
            width=0.8,
            scale="width",
            inner_kws=dict(linewidth=quantile_linewidth),
        )

    ax.set_xlabel("Dataset")
    ax.set_ylabel("Novelty")
    ax.set_title("Novelty")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=STANDARD_GRID_ALPHA, linestyle=STANDARD_GRID_LINESTYLE, linewidth=STANDARD_GRID_LINEWIDTH)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    # Spine widths follow rcParams.

    # Add legend inside at top left
    if len(all_samplers) > 1:
        legend_elements = [
            mpatches.Patch(facecolor=hue_palette[sampler], label=sampler, alpha=STANDARD_LEGEND_PATCH_ALPHA, edgecolor="white", linewidth=STANDARD_BAR_EDGE_WIDTH)
            for sampler in all_samplers
        ]
        ax.legend(
            handles=legend_elements,
            frameon=True,
            fancybox=True,
            shadow=False,
            loc="upper left",
        )

    fig.tight_layout()

    # Save figure
    if output_dir is None:
        output_dir = FIGURES_DIR
    else:
        output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / fig_name
    save_pdf_png(fig, out_path, dpi_png=300)
    plt.close(fig)
    logger.info(f"Saved novelty figure to {str(out_path)}")
    return str(out_path)


def plot_diversity_cross_dataset(
    df_div: pd.DataFrame,
    ref_diversity: Dict[str, float],
    fig_name: str = "metrics_diversity_cross_dataset.png",
    output_dir: Optional[str] = None,
    palette: Optional[Any] = None,
    width_frac: float = 0.5,
) -> str:
    """Generate figure showing diversity across datasets.

    Bars grouped by dataset, hue = samplers. Excludes "Unguided" sampler.
    Includes reference set diversity.

    Args:
        df_div: DataFrame with diversity data
        ref_diversity: Dict mapping dataset -> diversity value
        fig_name: Output figure filename
        output_dir: Optional output directory
        palette: Optional palette (Dict[str, str] or List[str])

    Returns:
        Path to saved figure
    """

    if len(df_div) == 0:
        raise ValueError("No diversity data collected")

    # Filter out "Unguided"
    df_div = df_div[~df_div["sampler"].str.contains("Unguided")].copy()

    if len(df_div) == 0:
        raise ValueError("No diversity data after filtering out Unguided")

    # Get all unique samplers and datasets
    all_samplers_raw = sorted(df_div["sampler"].unique())
    all_datasets = sorted(df_div["dataset"].unique())

    # Get palette and ordered samplers
    hue_palette, all_samplers = _get_palette_dict(all_samplers_raw, palette)

    sns.set_style("whitegrid")
    # Old recommended proportion: (6, 6) -> aspect = 1.0
    fig_w, fig_h = figsize_from_full_width(width_frac=width_frac, aspect=1.0)
    fig, ax = plt.subplots(1, 1, figsize=(fig_w, fig_h))

    # Prepare data for plotting
    df_plot = df_div.copy()
    df_plot["x_col"] = df_plot["dataset"]
    df_plot["run_label"] = pd.Categorical(
        df_plot["sampler"], categories=all_samplers, ordered=True
    )

    # Create palette list in order
    palette_list = [hue_palette[label] for label in all_samplers]
    has_ref = len(ref_diversity) > 0

    # Add reference diversity to dataframe
    if has_ref:
        ref_rows = []
        for dataset_name in all_datasets:
            if dataset_name in ref_diversity:
                ref_rows.append(
                    {
                        "dataset": dataset_name,
                        "sampler": "Labeled",
                        "median": ref_diversity[dataset_name],
                    }
                )
        if len(ref_rows) > 0:
            df_ref = pd.DataFrame(ref_rows)
            df_ref["x_col"] = df_ref["dataset"]
            df_ref["run_label"] = "Labeled"
            # Combine with generated data
            df_plot = pd.concat([df_plot, df_ref], ignore_index=True)
            # Update categories to include Labeled
            all_samplers_with_ref = all_samplers + ["Labeled"]
            df_plot["run_label"] = pd.Categorical(
                df_plot["run_label"], categories=all_samplers_with_ref, ordered=True
            )
            # Update palette to include gray for Labeled
            palette_list = palette_list + ["gray"]

    # Plot generated data (and reference if added)
    sns.barplot(
        data=df_plot,
        x="x_col",
        y="median",
        hue="run_label",
        ax=ax,
        palette=palette_list,
        edgecolor="white",
        linewidth=STANDARD_BAR_EDGE_WIDTH,
    )

    ax.set_xticklabels(all_datasets)

    ax.set_xlabel("Dataset")
    ax.set_ylabel("Pairwise Hamming Distance")
    ax.set_title("Diversity")
    ax.grid(axis="y", alpha=STANDARD_GRID_ALPHA, linestyle=STANDARD_GRID_LINESTYLE, linewidth=STANDARD_GRID_LINEWIDTH)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    # Spine widths follow rcParams.

    # Add legend inside at top left
    legend_elements = [
        mpatches.Patch(facecolor=hue_palette[sampler], label=sampler, alpha=STANDARD_LEGEND_PATCH_ALPHA, edgecolor="white", linewidth=STANDARD_BAR_EDGE_WIDTH)
        for sampler in all_samplers
    ]
    if has_ref:
        legend_elements.append(
            mpatches.Patch(facecolor="gray", label="Labeled", alpha=STANDARD_LEGEND_PATCH_ALPHA, edgecolor="white", linewidth=STANDARD_BAR_EDGE_WIDTH)
        )
    ax.legend(
        handles=legend_elements,
        frameon=True,
        fancybox=True,
        shadow=False,
        loc="upper left",
    )

    fig.tight_layout()

    # Save figure
    if output_dir is None:
        output_dir = FIGURES_DIR
    else:
        output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / fig_name
    save_pdf_png(fig, out_path, dpi_png=300)
    plt.close(fig)
    logger.info(f"Saved diversity figure to {str(out_path)}")
    return str(out_path)


def plot_plddt_cross_dataset(
    df_plddt: pd.DataFrame,
    plddt_threshold: float = 0.8,
    fig_name: str = "metrics_plddt_cross_dataset.png",
    output_dir: Optional[str] = None,
    palette: Optional[Any] = None,
    quantile_linewidth: float = 0.7,
    use_boxplot: bool = True,
    width_frac: float = 0.75,
) -> str:
    """Generate figure showing pLDDT across datasets.

    Bars grouped by dataset, hue = samplers. Includes threshold line.

    Args:
        df_plddt: DataFrame with pLDDT data
        plddt_threshold: Threshold line value
        fig_name: Output figure filename
        output_dir: Optional output directory
        palette: Optional palette (Dict[str, str] or List[str])
        quantile_linewidth: Line width for quartile lines
        use_boxplot: If True, use boxplot instead of violinplot

    Returns:
        Path to saved figure
    """

    if len(df_plddt) == 0:
        raise ValueError("No pLDDT data collected")

    # Get all unique samplers and datasets
    all_samplers_raw = sorted(df_plddt["sampler"].unique())
    all_datasets = sorted(df_plddt["dataset"].unique())

    # Get palette and ordered samplers
    hue_palette, all_samplers = _get_palette_dict(all_samplers_raw, palette)

    sns.set_style("whitegrid")
    # Old recommended proportion: (9, 6) -> aspect = 2/3
    fig_w, fig_h = figsize_from_full_width(width_frac=width_frac, aspect=(2.0 / 3.0))
    fig, ax = plt.subplots(1, 1, figsize=(fig_w, fig_h))

    # Prepare data for plotting
    df_plot = df_plddt.copy()
    df_plot["x_col"] = df_plot["dataset"]
    df_plot["run_label"] = pd.Categorical(
        df_plot["sampler"], categories=all_samplers, ordered=True
    )

    # Create palette list in order
    palette_list = [hue_palette[label] for label in all_samplers]

    # Plot
    if use_boxplot:
        sns.boxplot(
            data=df_plot,
            x="x_col",
            y="value",
            hue="run_label",
            ax=ax,
            palette=palette_list,
            width=0.7,
            legend=False,
        )
    else:
        sns.violinplot(
            data=df_plot,
            x="x_col",
            y="value",
            hue="run_label",
            ax=ax,
            palette=palette_list,
            inner="quartile",
            cut=0,
            inner_kws=dict(linewidth=quantile_linewidth),
            legend=False,
        )

    # Add threshold line
    ax.axhline(
        y=plddt_threshold,
        color="red",
        linestyle="--",
        linewidth=STANDARD_REFERENCE_LINE_WIDTH,
        alpha=STANDARD_THRESHOLD_LINE_ALPHA,
        label=f"Threshold ({plddt_threshold})",
        zorder=10,
    )

    ax.set_xlabel("Dataset")
    ax.set_ylabel("pLDDT")
    ax.grid(axis="y", alpha=STANDARD_GRID_ALPHA, linestyle=STANDARD_GRID_LINESTYLE, linewidth=STANDARD_GRID_LINEWIDTH)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    # Spine widths follow rcParams.

    # Add legend above the plot (between plot and title)
    if len(all_samplers) > 1:
        legend_elements = [
            mpatches.Patch(facecolor=hue_palette[sampler], label=sampler, alpha=STANDARD_LEGEND_PATCH_ALPHA, edgecolor="white", linewidth=STANDARD_BAR_EDGE_WIDTH)
            for sampler in all_samplers
        ]
        fig.legend(
            handles=legend_elements,
            frameon=False,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=min(3, len(legend_elements)),
            columnspacing=1.0,
            handlelength=1.2,
        )

    fig.suptitle("pLDDT (Structure Confidence)", y=1.08)

    fig.tight_layout(rect=[0, 0, 1.0, 0.98])

    # Save figure
    if output_dir is None:
        output_dir = FIGURES_DIR
    else:
        output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / fig_name
    save_pdf_png(fig, out_path, dpi_png=300)
    plt.close(fig)
    logger.info(f"Saved pLDDT figure to {str(out_path)}")
    return str(out_path)


def plot_rmsd_cross_dataset(
    df_rmsd: pd.DataFrame,
    fig_name: str = "metrics_rmsd_cross_dataset.png",
    output_dir: Optional[str] = None,
    palette: Optional[Any] = None,
    quantile_linewidth: float = 0.7,
    use_boxplot: bool = True,
    width_frac: float = 0.5,
) -> str:
    """Generate figure showing RMSD across datasets.

    Bars grouped by dataset, hue = samplers. Log scale y-axis.

    Args:
        df_rmsd: DataFrame with RMSD data
        fig_name: Output figure filename
        output_dir: Optional output directory
        palette: Optional palette (Dict[str, str] or List[str])
        quantile_linewidth: Line width for quartile lines
        use_boxplot: If True, use boxplot instead of violinplot

    Returns:
        Path to saved figure
    """

    if len(df_rmsd) == 0:
        raise ValueError("No RMSD data collected")

    # Get all unique samplers and datasets
    all_samplers_raw = sorted(df_rmsd["sampler"].unique())
    all_datasets = sorted(df_rmsd["dataset"].unique())

    # Get palette and ordered samplers
    hue_palette, all_samplers = _get_palette_dict(all_samplers_raw, palette)

    sns.set_style("whitegrid")
    # Old recommended proportion: (6, 6) -> aspect = 1.0
    fig_w, fig_h = figsize_from_full_width(width_frac=width_frac, aspect=1.0)
    fig, ax = plt.subplots(1, 1, figsize=(fig_w, fig_h))

    # Prepare data for plotting
    df_plot = df_rmsd.copy()
    df_plot["x_col"] = df_plot["dataset"]
    df_plot["run_label"] = pd.Categorical(
        df_plot["sampler"], categories=all_samplers, ordered=True
    )

    # Create palette list in order
    palette_list = [hue_palette[label] for label in all_samplers]

    # Plot
    if use_boxplot:
        sns.boxplot(
            data=df_plot,
            x="x_col",
            y="value",
            hue="run_label",
            ax=ax,
            palette=palette_list,
            width=0.7,
        )
    else:
        sns.violinplot(
            data=df_plot,
            x="x_col",
            y="value",
            hue="run_label",
            ax=ax,
            palette=palette_list,
            inner="quartile",
            cut=0,
            inner_kws=dict(linewidth=quantile_linewidth),
        )

    ax.set_xlabel("Dataset")
    ax.set_ylabel("RMSD (Å)")
    ax.set_title("RMSD (Structure Deviation)")
    ax.set_yscale("log")
    ax.set_ylim(bottom=0.1)  # Set minimum for log scale (avoid 0)
    ax.grid(axis="y", alpha=0.2, linestyle="-", linewidth=0.5, which="both")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    # Spine widths follow rcParams.

    # Add legend
    if len(all_samplers) > 1:
        legend_elements = [
            mpatches.Patch(facecolor=hue_palette[sampler], label=sampler, alpha=STANDARD_LEGEND_PATCH_ALPHA, edgecolor="white", linewidth=STANDARD_BAR_EDGE_WIDTH)
            for sampler in all_samplers
        ]
        ax.legend(
            handles=legend_elements,
            frameon=True,
            fancybox=True,
            shadow=False,
            loc="lower right",
        )

    fig.tight_layout()

    # Save figure
    if output_dir is None:
        output_dir = FIGURES_DIR
    else:
        output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / fig_name
    save_pdf_png(fig, out_path, dpi_png=300)
    plt.close(fig)
    logger.info(f"Saved RMSD figure to {str(out_path)}")
    return str(out_path)


def plot_all_metrics_cross_dataset(
    datasets_experiments: Optional[Dict[str, Dict[str, ExperimentSpec]]] = None,
    output_dir: Optional[str] = None,
    mask_levels: Optional[List[float]] = [1.0],
    plddt_threshold: float = 0.8,
    success_thresholds: Optional[List[int]] = None,
    palette: Optional[Any] = None,
    quantile_linewidth: float = 0.7,
    ref_diversity_subsample: int = 1000,
    use_boxplot: bool = False,
    top_k: Optional[int] = None,
    subsample_k: Optional[int] = None,
    width_fracs: Optional[Dict[str, float]] = None,
    cached_data_dir: Optional[str] = None,
    save_data_dir: Optional[str] = None,
) -> Dict[str, str]:
    """Generate all cross-dataset metric figures.

    Reference thresholds and the labeled fitness distribution are derived from
    the per-dataset full oracle cache (`<dataset>_oracle_fitness.csv`).
    """
    if output_dir is None:
        output_dir = FIGURES_DIR
    else:
        output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    if cached_data_dir is not None:
        # Load pre-computed data from cached directory
        logger.info(f"Loading cached data from {cached_data_dir}")
        cached_path = Path(cached_data_dir)
        df_fit = pd.read_csv(cached_path / "df_fitness.csv")
        df_nov = pd.read_csv(cached_path / "df_novelty.csv")
        df_plddt = pd.read_csv(cached_path / "df_plddt.csv") if (cached_path / "df_plddt.csv").exists() else pd.DataFrame()
        df_rmsd = pd.read_csv(cached_path / "df_rmsd.csv") if (cached_path / "df_rmsd.csv").exists() else pd.DataFrame()
        df_div = pd.read_csv(cached_path / "df_diversity.csv")
        df_success = pd.read_csv(cached_path / "df_success.csv")
        df_refhold_fitness = pd.read_csv(cached_path / "df_refhold_fitness.csv") if (cached_path / "df_refhold_fitness.csv").exists() else pd.DataFrame()

        # Load metadata (sample_counts, ref_thresholds, ref_diversity)
        metadata_path = cached_path / "metadata.yaml"
        with open(metadata_path, "r") as f:
            metadata = yaml.safe_load(f)
        # Reconstruct sample_counts with tuple keys
        sample_counts = {
            (e["dataset"], e["sampler"], e["mf"]): e["count"]
            for e in metadata.get("sample_counts", [])
        }
        ref_thresholds = metadata.get("ref_thresholds", {})
        ref_diversity = metadata.get("ref_diversity", {})
    else:
        if datasets_experiments is None:
            raise ValueError("datasets_experiments must be provided when cached_data_dir is not set")

        # Collect data once for all plots
        logger.info("Collecting cross-dataset data...")
        (
            df_fit,
            df_nov,
            df_plddt,
            df_rmsd,
            df_div,
            df_success,
            df_refhold_fitness,
            sample_counts,
            ref_thresholds,
            ref_diversity,
        ) = _collect_cross_dataset_data(
            datasets_experiments,
            mask_levels=mask_levels,
            plddt_threshold=plddt_threshold,
            success_thresholds=success_thresholds,
            top_k=top_k,
            subsample_k=subsample_k,
            ref_diversity_subsample=ref_diversity_subsample,
        )

    # Save data if requested
    if save_data_dir is not None:
        save_path = Path(save_data_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        df_fit.to_csv(save_path / "df_fitness.csv", index=False)
        df_nov.to_csv(save_path / "df_novelty.csv", index=False)
        if len(df_plddt) > 0:
            df_plddt.to_csv(save_path / "df_plddt.csv", index=False)
        if len(df_rmsd) > 0:
            df_rmsd.to_csv(save_path / "df_rmsd.csv", index=False)
        df_div.to_csv(save_path / "df_diversity.csv", index=False)
        df_success.to_csv(save_path / "df_success.csv", index=False)
        if len(df_refhold_fitness) > 0:
            df_refhold_fitness.to_csv(save_path / "df_refhold_fitness.csv", index=False)
        # Save metadata
        metadata = {
            "sample_counts": [
                {"dataset": k[0], "sampler": k[1], "mf": k[2], "count": v}
                for k, v in sample_counts.items()
            ],
            "ref_thresholds": ref_thresholds,
            "ref_diversity": ref_diversity,
        }
        with open(save_path / "metadata.yaml", "w") as f:
            yaml.dump(metadata, f, default_flow_style=False)
        logger.info(f"Saved cached data to {save_data_dir}")

    logger.info("Data collection complete, generating plots...")

    results = {}

    if width_fracs is None:
        # Default layout: wide multi-panel plots full-width, single panels narrower.
        width_fracs = {
            "unique_success": 0.6,
            "fitness": 0.8,
            "novelty": 0.25,
            "diversity": 0.25,
            "plddt": 0.5,
            "rmsd": 0.5,
        }

    # Plot unique success
    try:
        path = plot_unique_success_cross_dataset(
            df_success,
            sample_counts,
            ref_thresholds,
            mask_levels=mask_levels,
            plddt_threshold=plddt_threshold,
            fig_name="metrics_unique_success_cross_dataset.png",
            output_dir=output_dir,
            palette=palette,
            log_scale=True,
            width_frac=width_fracs.get("unique_success", 1.0),
        )
        results["unique_success"] = path
    except Exception as e:
        logger.error(f"Failed to plot unique success: {e}")

    # Plot fitness
    try:
        path = plot_fitness_cross_dataset(
            df_fit,
            df_refhold_fitness,
            fig_name="metrics_fitness_cross_dataset.png",
            output_dir=output_dir,
            palette=palette,
            quantile_linewidth=quantile_linewidth,
            use_boxplot=use_boxplot,
            width_frac=width_fracs.get("fitness", 1.0),
        )
        results["fitness"] = path
    except Exception as e:
        logger.error(f"Failed to plot fitness: {e}")

    # Plot novelty
    try:
        path = plot_novelty_cross_dataset(
            df_nov,
            fig_name="metrics_novelty_cross_dataset.png",
            output_dir=output_dir,
            palette=palette,
            quantile_linewidth=quantile_linewidth,
            use_boxplot=use_boxplot,
            width_frac=width_fracs.get("novelty", 0.5),
        )
        results["novelty"] = path
    except Exception as e:
        logger.error(f"Failed to plot novelty: {e}")

    # Plot diversity
    try:
        path = plot_diversity_cross_dataset(
            df_div,
            ref_diversity,
            fig_name="metrics_diversity_cross_dataset.png",
            output_dir=output_dir,
            palette=palette,
            width_frac=width_fracs.get("diversity", 0.5),
        )
        results["diversity"] = path
    except Exception as e:
        logger.error(f"Failed to plot diversity: {e}")

    # Plot pLDDT
    try:
        path = plot_plddt_cross_dataset(
            df_plddt,
            plddt_threshold=plddt_threshold,
            fig_name="metrics_plddt_cross_dataset.png",
            output_dir=output_dir,
            palette=palette,
            quantile_linewidth=quantile_linewidth,
            use_boxplot=use_boxplot,
            width_frac=width_fracs.get("plddt", 0.75),
        )
        results["plddt"] = path
    except Exception as e:
        logger.error(f"Failed to plot pLDDT: {e}")

    # Plot RMSD
    try:
        path = plot_rmsd_cross_dataset(
            df_rmsd,
            fig_name="metrics_rmsd_cross_dataset.png",
            output_dir=output_dir,
            palette=palette,
            quantile_linewidth=quantile_linewidth,
            use_boxplot=use_boxplot,
            width_frac=width_fracs.get("rmsd", 0.5),
        )
        results["rmsd"] = path
    except Exception as e:
        logger.error(f"Failed to plot RMSD: {e}")

    logger.info(f"Generated {len(results)} cross-dataset metric figures")
    return results


def get_experiments(dataset_name: str):
    if dataset_name == "CreiLOV":
        experiments = {
            "Unguided": {
                "run_dir": "pdg/fitness/outputs/generated/default/20251024_113244_creilov_medium",
                "subsample_k": 100,
            },
            "Unguided (filtered)": {
                "run_dir": "pdg/fitness/outputs/generated/default/20251024_113244_creilov_medium",
                "top_k": 100,
            },
            "FT (LoRA)": {
                "run_dir": "pdg/fitness/outputs/generated/sft/20251215_123004_creilov_large_holdout_0.999_best_nll",
                "top_k": 100,
            },
            "ProteinGuided": {
                "run_dir": "pdg/fitness/outputs/generated/guided/20251215_122308_creilov_large_joint_holdout_0.999_ystar_3.8_guidetemp_0.1",
                "subsample_k": 100,
            },
        }
    elif dataset_name == "PABP":
        experiments = {
            "Unguided": {
                "run_dir": "pdg/fitness/outputs/generated/default/20251101_130152_pabp",
                "subsample_k": 100,
            },
            "Unguided (filtered)": {
                "run_dir": "pdg/fitness/outputs/generated/default/20251101_130152_pabp",
                "top_k": 100,
            },
            "FT (LoRA)": {
                "run_dir": "pdg/fitness/outputs/generated/sft/20251215_211827_pabp_holdout_0.000-0.995_sftp_0.95-1.00",
                "top_k": 100,
            },
            "ProteinGuided": {
                "run_dir": "pdg/fitness/outputs/generated/guided/20251215_160218_pabp_joint_holdout_0.995_ystar_-1_guide_temp_0.1_reg_start_at_0.5_ntrain_2000",
                "subsample_k": 100,
            },
        }
    elif dataset_name == "UBE4B":
        experiments = {
            "Unguided": {
                "run_dir": "pdg/fitness/outputs/generated/default/20251102_112102_ube4b",
                "subsample_k": 100,
            },
            "Unguided (filtered)": {
                "run_dir": "pdg/fitness/outputs/generated/default/20251102_112102_ube4b",
                "top_k": 100,
            },
            "FT (LoRA)": {
                "run_dir": "pdg/fitness/outputs/generated/sft/20260423_160940_ube4b_holdout_0.000-0.995_sftp_0.95-1.00_step_684",
                "top_k": 100,
            },
            "ProteinGuided": {
                "run_dir": "pdg/fitness/outputs/generated/guided/20251215_160248_ube4b_joint_holdout_0.995_ystar_-1.5_guide_temp_0.1_reg_start_at_0.1_ntrain_2000",
                "subsample_k": 100,
            },
        }
    else:
        raise ValueError(f"Invalid dataset name: {dataset_name}")
    return experiments

def get_full_experiments(dataset_name: str):
    if dataset_name == "creilov":
        experiments = {
            "Unguided": {
                "run_dir": "pdg/fitness/outputs/generated/default/20251024_113244_creilov_medium",
            },
            "SFT": {
                "run_dir": "pdg/fitness/outputs/generated/sft/20251107_103236_creilov_large_no_holdout_sftp_0.80-1.00",
            },
            "SFT_opt": {
                "run_dir": "pdg/fitness/outputs/generated/sft/20251119_162805_creilov_large_no_holdout_sftp_0.80-1.00_step_400",
            },
            "Guided": {
                "run_dir": "pdg/fitness/outputs/generated/guided/20251118_172720_creilov_large_joint_no_holdout_ystar_3.8_guidetemp_0.1_ntrain_2000",
            },
        }
    elif dataset_name == "pabp":
        experiments = {
            "Unguided": {
                "run_dir": "pdg/fitness/outputs/generated/default/20251101_130152_pabp",
            },
            "SFT": {
                "run_dir": "pdg/fitness/outputs/generated/sft/20251102_112756_pabp_sftp_0.80-1.00_no_holdout",
            },
            "SFT_opt": {
                "run_dir": "pdg/fitness/outputs/generated/sft/20251119_165756_pabp_sftp_0.80-1.00_step_400",
            },
            "Guided": {
                "run_dir": "pdg/fitness/outputs/generated/guided/20251118_174354_pabp_joint_no_holdout_ystar_-1_guide_temp_0.1_reg_start_at_0.5_ntrain_2000",
            },
        }
    elif dataset_name == "ube4b":
        experiments = {
            "Unguided": {
                "run_dir": "pdg/fitness/outputs/generated/default/20251102_112102_ube4b",
            },
            "SFT": {
                "run_dir": "pdg/fitness/outputs/generated/sft/20251105_195137_ube4b_no_holdout_sftp_0.80-1.00",
            },
            "SFT_opt": {
                "run_dir": "pdg/fitness/outputs/generated/sft/20251119_165742_ube4b_sftp_0.80-1.00_step_400",
            },
            "Guided": {
                "run_dir": "pdg/fitness/outputs/generated/guided/20251118_175657_ube4b_joint_no_holdout_ystar_-1.5_guide_temp_0.1_reg_start_at_0.1_ntrain_2000",
            },
        }
    else:
        raise ValueError(f"Invalid dataset name: {dataset_name}")
    return experiments


def main():
    datasets_experiments = {k: get_experiments(k) for k in ["CreiLOV", "PABP", "UBE4B"]}
    palattes = {"Unguided": "teal", "Unguided (filtered)": "orange", "FT (LoRA)": "slateblue", "ProteinGuided": "hotpink"}
    plot_all_metrics_cross_dataset(
        datasets_experiments=datasets_experiments,
        output_dir=FIGURES_DIR / "metrics",
        plddt_threshold=0.8,
        success_thresholds=[20, 50, 80, 100],
        quantile_linewidth=0.7,
        palette=palattes,
        use_boxplot=False,
    )


if __name__ == "__main__":
    main()
