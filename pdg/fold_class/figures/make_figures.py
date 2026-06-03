import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
import pandas as pd
import numpy as np
from loguru import logger
import json
from pathlib import Path

from pdg.fold_class.generation.metrics import process_generation_metrics
from pdg.fold_class.utils.globals import base_dir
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
    STANDARD_BAR_ALPHA_SOLID,
    STANDARD_LEGEND_PATCH_ALPHA,
    STANDARD_REFERENCE_LINE_ALPHA,
    STANDARD_THRESHOLD_LINE_ALPHA,
    STANDARD_GRID_ALPHA,
    STANDARD_GRID_LINESTYLE,
    STANDARD_GRID_LINEWIDTH,
    STANDARD_ERRORBAR_CAPSIZE,
    STANDARD_ERRORBAR_LINEWIDTH,
)

# Apply publication-quality plotting defaults
apply_pub_rcparams()

ERRORBAR_LINEWIDTH = 0.5
A_T_SELECTED_CODES_JSON = base_dir / "data/fold_classifier/selected_cath_codes.json"

def _get_default_experiments() -> list[dict]:
    """Return canonical experiment configuration."""
    return [
        {
            "name": "unguided",
            "sampler": "esm_default",
            "parent_dir": "baselines",
            "run_dir": ["generation_20251015_151203"],
            "dir_name": "x1_temp_0.7",
            "sample_count_by_level": {"C": 100, "A": 100, "T": 100},
            "best_of_n_count_by_level": None,
        },
        {
            "name": "unguided_topk",
            "sampler": "esm_default",
            "parent_dir": "baselines",
            "run_dir": ["generation_20251015_151203"],
            "dir_name": "x1_temp_0.7",
            "sample_count_by_level": {"C": 120, "A": 120, "T": 120},
            "best_of_n_count_by_level": {"C": 100, "A": 100, "T": 100},
        },
        {
            "name": "unguided_annot",
            "sampler": "esm_cond_annot",
            "parent_dir": "baselines",
            "run_dir": ["generation_20251015_191535"],
            "dir_name": "esm_cond_annot_x1_temp_0.7",
            "sample_count_by_level": {"C": 120, "A": 120, "T": 120},
            "best_of_n_count_by_level": {"C": 100, "A": 100, "T": 100},
        },
        {
            "name": "sft",
            "sampler": "esm_sft",
            "parent_dir": "baselines",
            "run_dir": ["generation_20251016_100616"],
            "dir_name": "esm_sft_x1_temp_0.7",
            "sample_count_by_level": None,
            "best_of_n_count_by_level": None,
        },
        {
            "name": "guided",
            "sampler": "guided",
            "parent_dir": "guided",
            "run_dir": ["generation_20251015_151141"],
            "dir_name": "dt_0.005-x1_temp_0.3-guide_temp_0.01-stochasticity_20",
            "sample_count_by_level": None,
            "best_of_n_count_by_level": None,
        },
    ]


def _get_default_sampler_display_names() -> dict[str, str]:
    """Return canonical sampler display names."""
    return {
        "unguided": "Unguided",
        "unguided_topk": "Unguided (filtered)",
        "unguided_annot": "Keyword conditioned",
        "sft": "FT (LoRA)",
        "guided": "ProteinGuided",
        "cfg": "ProteinGuided (CFG)",
    }


def _get_default_palette() -> list[str]:
    """Return canonical color palette."""
    return ["teal", "orange", "darkturquoise", "slateblue", "hotpink"]


def _load_selected_cath_codes(
    selected_codes_json_path: Path | str | None = None,
) -> dict | None:
    """
    Load selected CATH codes for A and T levels with groups ["common", "random"].

    Returns schema:
      {"A": {"common": [...], "random": [...]}, "T": {"common": [...], "random": [...]}}
    """
    path = (
        Path(selected_codes_json_path)
        if selected_codes_json_path is not None
        else A_T_SELECTED_CODES_JSON
    )
    try:
        with open(path, "r") as f:
            data = json.load(f)
        # Basic validation
        if not isinstance(data, dict) or "A" not in data or "T" not in data:
            logger.warning(f"Selected CATH codes JSON missing A/T keys: {path}")
            return None
        for lvl in ["A", "T"]:
            if not isinstance(data.get(lvl, {}), dict):
                logger.warning(
                    f"Selected CATH codes JSON malformed for level {lvl}: {path}"
                )
                return None
            for grp in ["common", "random"]:
                if grp not in data[lvl]:
                    logger.warning(
                        f"Selected CATH codes JSON missing group '{grp}' for level {lvl}: {path}"
                    )
                    return None
                if not isinstance(data[lvl][grp], list):
                    logger.warning(
                        f"Selected CATH codes JSON has non-list for {lvl}.{grp}: {path}"
                    )
                    return None
        return data
    except Exception as e:
        logger.warning(f"Failed to load selected CATH codes from {path}: {e}")
        return None


def _add_grouped_metrics_from_per_class(
    df_results: pd.DataFrame, selected_codes: dict
) -> pd.DataFrame:
    """
    Inject aggregated A/T metrics for groups ["common", "random"] into df_results
    using per-class metrics and the selected code lists.

    Adds columns:
      - {level}_{group}_accuracy
      - {level}_{group}_counts
      - {level}_{group}_combined_success (if per-class combined present)
    """
    if selected_codes is None or df_results is None or df_results.empty:
        return df_results

    levels = ["A", "T"]
    groups = ["common", "random"]

    for lvl in levels:
        for grp in groups:
            codes = (
                selected_codes.get(lvl, {}).get(grp, [])
                if isinstance(selected_codes, dict)
                else []
            )
            if not codes:
                df_results[f"{lvl}_{grp}_accuracy"] = np.nan
                df_results[f"{lvl}_{grp}_counts"] = np.nan
                df_results[f"{lvl}_{grp}_combined_success"] = np.nan
                logger.warning(
                    f"No selected codes for {lvl}.{grp}; aggregated metrics set to NaN"
                )
                continue

            # Align only on codes that have BOTH accuracy and counts columns
            aligned_acc_cols: list[str] = []
            aligned_cnt_cols: list[str] = []
            aligned_comb_cols: list[str] = []
            for code in codes:
                acc_col = f"per_class.{lvl}.{code}.accuracy"
                cnt_col = f"per_class.{lvl}.{code}.counts"
                comb_col = f"per_class.{lvl}.{code}.combined_success"
                if (acc_col in df_results.columns) and (cnt_col in df_results.columns):
                    aligned_acc_cols.append(acc_col)
                    aligned_cnt_cols.append(cnt_col)
                    if comb_col in df_results.columns:
                        aligned_comb_cols.append(comb_col)

            if not aligned_cnt_cols or not aligned_acc_cols:
                df_results[f"{lvl}_{grp}_accuracy"] = np.nan
                df_results[f"{lvl}_{grp}_counts"] = np.nan
                df_results[f"{lvl}_{grp}_combined_success"] = np.nan
                logger.warning(
                    f"No matching per_class columns for {lvl}.{grp}; aggregated metrics set to NaN"
                )
                continue

            counts = df_results[aligned_cnt_cols].to_numpy(dtype=float)
            accs = df_results[aligned_acc_cols].to_numpy(dtype=float)

            weighted_num = np.nansum(accs * counts, axis=1)
            total_counts = np.nansum(counts, axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                agg_acc = weighted_num / total_counts

            if aligned_comb_cols:
                # Ensure comb aligns to same codes as counts: rebuild aligned_comb_cols over codes used
                final_comb_cols: list[str] = []
                for acc_col, cnt_col in zip(aligned_acc_cols, aligned_cnt_cols):
                    code = acc_col.split("per_class.")[-1].rsplit(".accuracy", 1)[0]
                    candidate = f"{code}.combined_success"
                    full = f"per_class.{candidate}"
                    if full in df_results.columns:
                        final_comb_cols.append(full)
                    else:
                        final_comb_cols.append(None)
                comb_arrs = []
                for idx, col in enumerate(final_comb_cols):
                    if col is not None:
                        comb_arrs.append(df_results[[col]].to_numpy(dtype=float))
                    else:
                        # Use NaN column to preserve alignment
                        comb_arrs.append(
                            np.full((len(df_results), 1), np.nan, dtype=float)
                        )
                comb = np.concatenate(comb_arrs, axis=1)
                comb_weighted = np.nansum(comb * counts, axis=1)
                with np.errstate(invalid="ignore", divide="ignore"):
                    agg_comb = comb_weighted / total_counts
            else:
                agg_comb = np.full_like(agg_acc, np.nan)

            df_results[f"{lvl}_{grp}_accuracy"] = agg_acc
            df_results[f"{lvl}_{grp}_counts"] = total_counts
            df_results[f"{lvl}_{grp}_combined_success"] = agg_comb
            logger.info(
                f"Aggregated {lvl}.{grp}: used {len(aligned_cnt_cols)} codes; total_counts median={np.nanmedian(total_counts):.1f}"
            )

    return df_results


def plot_cath_metrics(
    df,
    sampler_display_names=None,
    width_frac=1.0,
    aspect=0.8,
    save_path=None,
    dpi=300,
    bar_width=None,
    plot_legend=True,
    palette=None,
    levels=["C", "A", "T"],
):
    """
    Create a visualization of CATH metrics with accuracy and combined success rates,
    including standard error bars.

    Args:
        df: DataFrame with metrics from process_generation_metrics output
        sampler_display_names: Dictionary mapping sampler configuration to display names for legend
        width_frac: Fraction of full width for figure (default: 1.0)
        aspect: Height/width ratio (default: 0.8)
        save_path: Optional path to save the figure
        dpi: Resolution of the figure (for PNG output)

    Returns:
        matplotlib Figure object
    """
    # Set default display names if none provided
    if sampler_display_names is None:
        sampler_display_names = {
            "esm_default": "Unconditional",
            "guided": "ProteinGuided",
        }

    # Derive default palette
    if palette is None:
        palette = ["teal", "hotpink"]

    # Set style for a professional look
    sns.set_style("whitegrid")

    # Calculate figure size using publication standards
    fig_w, fig_h = figsize_from_full_width(width_frac=width_frac, aspect=aspect)
    fig, axes = plt.subplots(1, len(levels), figsize=(fig_w, fig_h), sharey=True, dpi=dpi)

    # Define categories and levels with updated A/T groups
    if "C" in levels:
        categories = {
            "C": ["mainly_alpha", "mainly_beta", "mixed_alpha_beta"],
            "A": ["common", "random"],
            "T": ["common", "random"],
        }
    else:
        categories = {
            "A": ["common", "random"],
            "T": ["common", "random"],
        }

    category_display_names = {
        "mainly_alpha": "Mainly α",
        "mainly_beta": "Mainly β",
        "mixed_alpha_beta": "Mixed α/β",
        "common": "Common",
        "random": "Random",
    }

    # Define bar width and spacing
    if bar_width is None:
        bar_width = 0.8 / len(df)

    # Loop through each CATH level
    for i, level in enumerate(levels):
        ax = axes[i]

        # Loop through each sampler configuration
        for j, (idx, row) in enumerate(df.iterrows()):
            # X positions for this sampler's bars
            x_positions = (
                np.arange(len(categories[level]))
                + j * bar_width
                - (len(df) - 1) * bar_width / 2
            )

            # Get accuracy, combined success, and count values
            accuracy_values = []
            combined_values = []
            count_values = []  # Added for error bar calculation

            for cat in categories[level]:
                acc_col = f"{level}_{cat}_accuracy"
                comb_col = f"{level}_{cat}_combined_success"
                count_col = f"{level}_{cat}_counts"  # Added for error bar calculation

                # Handle cases where columns might not exist
                acc_val = row.get(acc_col, np.nan)
                comb_val = row.get(comb_col, np.nan)
                count_val = row.get(
                    count_col, np.nan
                )  # Added for error bar calculation

                accuracy_values.append(acc_val)
                combined_values.append(comb_val)
                count_values.append(count_val)  # Added for error bar calculation

            accuracy_values = np.array(accuracy_values)
            combined_values = np.array(combined_values)
            count_values = np.array(count_values)

            # Plot the accuracy bars
            bars = ax.bar(
                x_positions,
                accuracy_values * 100,
                bar_width,
                color=palette[j],
                alpha=STANDARD_BAR_ALPHA_SOLID,
                edgecolor="white",
                linewidth=STANDARD_BAR_EDGE_WIDTH,
            )

            # Add error bars for accuracy values - using STANDARD ERROR only
            for k, (x_pos, acc, count) in enumerate(
                zip(x_positions, accuracy_values, count_values)
            ):
                if not np.isnan(acc) and not np.isnan(count) and acc > 0:
                    # Calculate standard error using the formula: SE = sqrt(p(1-p)/n)
                    se = np.sqrt((acc * (1 - acc)) / count)
                    ax.errorbar(
                        x_pos,
                        acc * 100,
                        yerr=se * 100,
                        fmt="none",
                        ecolor="black",
                        elinewidth=ERRORBAR_LINEWIDTH,
                        capsize=STANDARD_ERRORBAR_CAPSIZE,
                        capthick=ERRORBAR_LINEWIDTH,
                        zorder=3,  # Ensure error bars are visible above bars
                    )

            # Plot the combined success bars (overlay with hatching)
            combined_bars = ax.bar(
                x_positions,
                combined_values * 100,
                bar_width,
                color=palette[j],
                alpha=STANDARD_BAR_ALPHA_OVERLAY,
                hatch=STANDARD_HATCH_PATTERN,
                edgecolor="white",
                linewidth=STANDARD_BAR_EDGE_WIDTH,
            )

        # Set x-ticks and labels
        ax.set_xticks(np.arange(len(categories[level])))
        ax.set_xticklabels(
            [category_display_names.get(cat, cat) for cat in categories[level]],
            rotation=0,
        )

        # Set titles and labels
        ax.set_title(f"CATH Level {level}")
        if i == 0:
            ax.set_ylabel("Success (%)")

        # Set y-axis limits
        if "C" in levels:
            ax.set_ylim(0, 105)
        else:
            ax.set_ylim(0, 50)

        # Add grid for readability
        ax.grid(axis="y", linestyle=STANDARD_GRID_LINESTYLE, alpha=STANDARD_GRID_ALPHA, linewidth=STANDARD_GRID_LINEWIDTH)

    # Create custom legend
    if plot_legend:
        handles = []
        labels = []

        # Add experiment configurations to legend (using 'name')
        for j, (idx, row) in enumerate(df.iterrows()):
            # Create a patch for the accuracy bar
            accuracy_patch = plt.Rectangle(
                (0, 0),
                1,
                1,
                color=palette[j],
                alpha=STANDARD_LEGEND_PATCH_ALPHA,
                edgecolor="white",
                linewidth=STANDARD_BAR_EDGE_WIDTH,
            )
            # Label from experiment name
            if row.get("name") in sampler_display_names:
                label = sampler_display_names[row.get("name")]
            else:
                label = row.get("name", f"Row {j+1}")

            handles.append(accuracy_patch)
            labels.append(label)

        # Position legend in the top right of the last subplot
        axes[-1].legend(
            handles,
            labels,
            loc="upper right",
            fancybox=True,
            shadow=False,
            ncol=1,
        )

    # Adjust layout
    plt.tight_layout()

    if save_path:
        save_pdf_png(fig, save_path, dpi_png=dpi)

    return fig


def plot_cath_metrics_by_temp(
    df, sampler_display_names=None, width_frac=1.0, aspect=0.75, save_path=None, dpi=300
):
    """
    Create a 3x3 visualization of CATH metrics with accuracy and combined success rates,
    organized by CATH level (rows) and categories (columns), with temperature on x-axis.

    Args:
        df: DataFrame with metrics from process_generation_metrics output
        sampler_display_names: Dictionary mapping sampler configuration to display names for legend
        width_frac: Fraction of full width for figure (default: 1.0)
        aspect: Height/width ratio (default: 0.75)
        save_path: Optional path to save the figure
        dpi: Resolution of the figure (for PNG output)

    Returns:
        matplotlib Figure object
    """
    # Set default display names if none provided
    if sampler_display_names is None:
        sampler_display_names = {
            "esm_default": "Unconditional",
            "guided": "ProteinGuided",
        }

    # Set style for a professional look
    sns.set_style("whitegrid")

    # Define categories and levels with updated A/T groups
    categories = {
        "C": ["mainly_alpha", "mainly_beta", "mixed_alpha_beta"],
        "A": ["common", "random"],
        "T": ["common", "random"],
    }

    category_display_names = {
        "mainly_alpha": "Mainly α",
        "mainly_beta": "Mainly β",
        "mixed_alpha_beta": "Mixed α/β",
        "common": "Common",
        "random": "Random",
    }

    # Get unique temperature values
    temp_values = sorted(df["x1_temp"].unique())

    # Use default seaborn palette
    palette = ["teal", "hotpink"]  # For unconditional and guided

    # Define bar width and spacing
    bar_width = 0.8 / 2  # Two samplers (unconditional and guided)

    # Calculate figure size using publication standards
    fig_w, fig_h = figsize_from_full_width(width_frac=width_frac, aspect=aspect)
    # Create figure with 3x3 subplots (C has 3, A/T have 2; we will hide unused)
    fig, axes = plt.subplots(3, 3, figsize=(fig_w, fig_h), sharey="row", dpi=dpi)

    # Loop through each CATH level (rows)
    for i, level in enumerate(["C", "A", "T"]):
        # Loop through each category within the level (columns)
        for j, category in enumerate(categories[level]):
            ax = axes[i, j]

            # Create a filtered version of the dataframe for this level and category
            for sampler_idx, sampler_type in enumerate(["esm_default", "guided"]):
                # Filter dataframe for this sampler type
                sampler_df = df[df["sampler"] == sampler_type]

                # X positions for this sampler's bars
                x_positions = (
                    np.arange(len(temp_values))
                    + sampler_idx * bar_width
                    - 0.5 * bar_width
                )

                # Get accuracy, combined success, and count values for each temperature
                accuracy_values = []
                combined_values = []
                count_values = []

                for temp in temp_values:
                    # Filter for this temperature
                    temp_df = sampler_df[sampler_df["x1_temp"] == temp]

                    if len(temp_df) > 0:
                        # Get row (assume one row per temp value per sampler)
                        row = temp_df.iloc[0]

                        # Get column names for this level and category
                        acc_col = f"{level}_{category}_accuracy"
                        comb_col = f"{level}_{category}_combined_success"
                        count_col = f"{level}_{category}_counts"

                        # Get values
                        acc_val = row.get(acc_col, np.nan)
                        comb_val = row.get(comb_col, np.nan)
                        count_val = row.get(count_col, np.nan)
                    else:
                        # No data for this temperature
                        acc_val = np.nan
                        comb_val = np.nan
                        count_val = np.nan

                    accuracy_values.append(acc_val)
                    combined_values.append(comb_val)
                    count_values.append(count_val)

                accuracy_values = np.array(accuracy_values)
                combined_values = np.array(combined_values)
                count_values = np.array(count_values)

                # Plot the accuracy bars
                bars = ax.bar(
                    x_positions,
                    accuracy_values * 100,
                    bar_width,
                    color=palette[sampler_idx],
                    alpha=STANDARD_BAR_ALPHA_SOLID,
                    edgecolor="white",
                    linewidth=STANDARD_BAR_EDGE_WIDTH,
                )

                # Add error bars for accuracy values
                for k, (x_pos, acc, count) in enumerate(
                    zip(x_positions, accuracy_values, count_values)
                ):
                    if not np.isnan(acc) and not np.isnan(count) and acc > 0:
                        # Calculate standard error: SE = sqrt(p(1-p)/n)
                        se = np.sqrt((acc * (1 - acc)) / count)
                        ax.errorbar(
                            x_pos,
                            acc * 100,
                            yerr=se * 100,
                            fmt="none",
                            ecolor="black",
                            elinewidth=ERRORBAR_LINEWIDTH,
                            capsize=STANDARD_ERRORBAR_CAPSIZE,
                            capthick=ERRORBAR_LINEWIDTH,
                            zorder=3,
                        )

                # Plot the combined success bars
                combined_bars = ax.bar(
                    x_positions,
                    combined_values * 100,
                    bar_width,
                    color=palette[sampler_idx],
                    alpha=STANDARD_BAR_ALPHA,
                    hatch=STANDARD_HATCH_PATTERN,
                    edgecolor="white",
                    linewidth=STANDARD_BAR_EDGE_WIDTH,
                )

            # Set x-ticks and labels
            ax.set_xticks(np.arange(len(temp_values)))
            ax.set_xticklabels([f"{temp:.1f}" for temp in temp_values])
            # ax.tick_params(labelsize=18)

            # Set titles and labels
            if j == 0:
                ax.set_ylabel("Success (%)")

            ax.set_title(
                f"CATH Level {level}, {category_display_names.get(category, category)}",
            )

            if i == 2:  # Bottom row
                ax.set_xlabel("Temperature")

            # Set y-axis limits
            ax.set_ylim(0, 105)

            # Add grid for readability
            ax.grid(axis="y", linestyle=STANDARD_GRID_LINESTYLE, alpha=STANDARD_GRID_ALPHA, linewidth=STANDARD_GRID_LINEWIDTH)

    # Hide any unused axes for A/T third column
    for i, level in enumerate(["C", "A", "T"]):
        if level in ["A", "T"]:
            # Hide last column (index 2) since only two groups
            axes[i, 2].axis("off")

    # Create custom legend
    handles = []
    labels = []

    # Add sampler configurations to legend
    for sampler_idx, sampler_type in enumerate(["esm_default", "guided"]):
        # Create a patch for the accuracy bar
        accuracy_patch = plt.Rectangle(
            (0, 0),
            1,
            1,
            color=palette[sampler_idx],
            alpha=STANDARD_LEGEND_PATCH_ALPHA,
            edgecolor="white",
            linewidth=STANDARD_BAR_EDGE_WIDTH,
        )

        # Get display name for this sampler
        sampler_label = sampler_display_names.get(sampler_type, sampler_type)

        handles.append(accuracy_patch)
        labels.append(f"{sampler_label}")

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.05),
        fancybox=True,
        shadow=False,
        ncol=2,
        fontsize=20,
    )

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.1)

    if save_path:
        save_pdf_png(fig, save_path, dpi_png=dpi)

    return fig


def plot_cath_metrics_per_class(
    df,
    level_classes={"A": [], "T": []},
    class_counts_json_path=None,
    sampler_display_names=None,
    width_frac=1.0,
    aspect=0.43,
    save_path=None,
    dpi=300,
    bar_width=None,
    plot_legend=True,
    palette=None,
    show_combined_hatched=False,
    plot_aggregate=False,
    aggregate_label="Avg",
    aggregate_gap=1.5,
):
    """
    Plot per-class (per CATH code) accuracy for specified levels using the
    per-class results from process_generation_metrics(per_class=True).

    If show_combined_hatched is True, attempt to overlay hatched bars for
    per-class combined success (both correct reclassification and designable),
    using columns named 'per_class.{level}.{code}.combined_success' when present.

    Args:
        df: DataFrame output by process_generation_metrics(per_class=True)
            containing columns like 'per_class.{level}.{cath_code}.accuracy' and '.counts'.
        level_classes: Dict mapping level -> list of CATH codes to plot. If a list
            is empty, infer all available classes for that level from df.
            Example: {"A": ["2.100", "2.70"], "T": ["3.30.429"]}
        class_counts_json_path: Optional path to class distribution JSON; if provided,
            classes for each level are sorted by training count descending using
            class_counts["train"][level][cath_code]. Missing keys default to 0.
        sampler_display_names: Optional mapping from sampler identifier to display name.
        width_frac: Fraction of full width for figure (default: 1.0)
        aspect: Height/width ratio (default: 0.43)
        save_path: Optional path to save the figure.
        dpi: Figure DPI (for PNG output).
        bar_width: Optional bar width override. If None, derived from number of rows.
        plot_legend: Whether to display legend.
        palette: Optional list of colors for different sampler rows.

    Returns:
        matplotlib Figure object
    """
    if sampler_display_names is None:
        sampler_display_names = {
            "esm_default": "Unconditional",
            "esm_cond_annot": "Conditioned with Annotation",
            "guided": "ProteinGuided",
        }

    # Prepare class count lookup if provided
    class_counts = None
    if class_counts_json_path is not None:
        try:
            with open(class_counts_json_path, "r") as f:
                class_counts = json.load(f)
        except Exception as e:
            logger.warning(
                f"Failed to load class counts from {class_counts_json_path}: {e}"
            )
            class_counts = None

    # Determine levels to plot in the provided order
    levels_to_plot = [lvl for lvl in level_classes.keys()]
    if len(levels_to_plot) == 0:
        levels_to_plot = ["A", "T"]

    # Derive default palette
    if palette is None:
        palette = ["teal", "hotpink", "darkturquoise", "orange", "purple"]

    # Sizing and style
    sns.set_style("whitegrid")

    # Calculate figure size using publication standards
    fig_w, fig_h = figsize_from_full_width(width_frac=width_frac, aspect=aspect)
    # Create figure with one row per level
    fig, axes = plt.subplots(
        len(levels_to_plot), 1, figsize=(fig_w, fig_h), sharey=True, dpi=dpi
    )
    if len(levels_to_plot) == 1:
        axes = [axes]

    # Determine bar width if not provided
    if bar_width is None:
        num_rows = max(1, len(df))
        bar_width = 0.8 / num_rows

    # Iterate over levels
    for i, level in enumerate(levels_to_plot):
        ax = axes[i]

        # Determine which classes to plot for this level
        classes = list(level_classes.get(level, []))
        if len(classes) == 0:
            # Infer from df columns of the form per_class.{level}.{code}.accuracy
            prefix = f"per_class.{level}."
            suffix = ".accuracy"
            classes = []
            for col in df.columns:
                if col.startswith(prefix) and col.endswith(suffix):
                    cath_code = col[len(prefix) : -len(suffix)]
                    classes.append(cath_code)
            classes = sorted(set(classes))

        # Optionally sort by training counts
        if class_counts is not None:
            level_counts = (
                class_counts.get("train", {}).get(level, {})
                if isinstance(class_counts, dict)
                else {}
            )
            classes.sort(key=lambda c: level_counts.get(c, 0), reverse=True)

        # X positions baseline for per-class bars
        x_base = np.arange(len(classes))

        # Optional aggregate position to the left with a clear separation
        if plot_aggregate:
            # Place aggregate further left; separator sits midway
            agg_x = -float(aggregate_gap)
            separator_x = -float(aggregate_gap) / 2.0

        # Plot bars per sampler row
        for j, (idx, row) in enumerate(df.iterrows()):
            # Positions for this sampler
            x_positions = x_base + j * bar_width - (len(df) - 1) * bar_width / 2

            # Extract values
            acc_vals = []
            cnt_vals = []
            for cath_code in classes:
                acc_col = f"per_class.{level}.{cath_code}.accuracy"
                cnt_col = f"per_class.{level}.{cath_code}.counts"
                acc_vals.append(row.get(acc_col, np.nan))
                cnt_vals.append(row.get(cnt_col, np.nan))

            acc_vals = np.array(acc_vals)
            cnt_vals = np.array(cnt_vals)

            # Plot aggregate (weighted by counts) as a leftmost tick if enabled
            if plot_aggregate and len(classes) > 0:
                # Weighted average: sum(n_i * p_i) / sum(n_i)
                valid_mask = ~np.isnan(acc_vals) & ~np.isnan(cnt_vals) & (cnt_vals > 0)
                if np.any(valid_mask):
                    total_counts = np.sum(cnt_vals[valid_mask])
                    weighted_success = np.sum(
                        acc_vals[valid_mask] * cnt_vals[valid_mask]
                    )
                    agg_acc = (
                        weighted_success / total_counts if total_counts > 0 else np.nan
                    )
                    x_pos_agg = agg_x + j * bar_width - (len(df) - 1) * bar_width / 2

                    # Draw aggregate accuracy bar (slightly more distinct edge)
                    ax.bar(
                        x_pos_agg,
                        agg_acc * 100,
                        bar_width,
                        color=palette[j % len(palette)],
                        alpha=STANDARD_BAR_ALPHA_SOLID,
                        edgecolor="black",
                        linewidth=STANDARD_BAR_EDGE_WIDTH,
                    )

                    # Error bar using SE = sqrt(p(1-p)/N)
                    se = np.sqrt((agg_acc * (1 - agg_acc)) / total_counts)
                    ax.errorbar(
                        x_pos_agg,
                        agg_acc * 100,
                        yerr=se * 100,
                        fmt="none",
                        ecolor="black",
                        elinewidth=ERRORBAR_LINEWIDTH,
                        capsize=STANDARD_ERRORBAR_CAPSIZE,
                        capthick=ERRORBAR_LINEWIDTH,
                        zorder=3,
                    )

                    # Optional overlay for combined success (weighted)
                    if show_combined_hatched:
                        comb_vals = []
                        comb_mask = []
                        for cath_code in classes:
                            comb_col = f"per_class.{level}.{cath_code}.combined_success"
                            v = row.get(comb_col, np.nan)
                            comb_vals.append(v)
                            comb_mask.append(
                                (not np.isnan(v))
                                and (
                                    not np.isnan(
                                        row.get(
                                            f"per_class.{level}.{cath_code}.counts",
                                            np.nan,
                                        )
                                    )
                                )
                                and (
                                    row.get(
                                        f"per_class.{level}.{cath_code}.counts", np.nan
                                    )
                                    > 0
                                )
                            )
                        comb_vals = np.array(comb_vals)
                        comb_mask = np.array(comb_mask, dtype=bool)
                        if np.any(comb_mask):
                            comb_counts = cnt_vals[comb_mask]
                            comb_weighted_success = np.sum(
                                comb_vals[comb_mask] * comb_counts
                            )
                            agg_comb = (
                                comb_weighted_success / np.sum(comb_counts)
                                if np.sum(comb_counts) > 0
                                else np.nan
                            )
                            if not np.isnan(agg_comb):
                                ax.bar(
                                    x_pos_agg,
                                    agg_comb * 100,
                                    bar_width,
                                    color=palette[j % len(palette)],
                                    alpha=STANDARD_BAR_ALPHA,
                                    hatch=STANDARD_HATCH_PATTERN,
                                    edgecolor="black",
                                    linewidth=STANDARD_BAR_EDGE_WIDTH,
                                )

            ax.bar(
                x_positions,
                acc_vals * 100,
                bar_width,
                color=palette[j % len(palette)],
                alpha=STANDARD_BAR_ALPHA_SOLID,
                edgecolor="white",
                linewidth=STANDARD_BAR_EDGE_WIDTH,
                label=None,
            )

            # Error bars: standard error sqrt(p(1-p)/n)
            for x_pos, acc, n in zip(x_positions, acc_vals, cnt_vals):
                if not np.isnan(acc) and not np.isnan(n) and n > 0:
                    se = np.sqrt((acc * (1 - acc)) / n)
                    ax.errorbar(
                        x_pos,
                        acc * 100,
                        yerr=se * 100,
                        fmt="none",
                        ecolor="black",
                        elinewidth=ERRORBAR_LINEWIDTH,
                        capsize=STANDARD_ERRORBAR_CAPSIZE,
                        capthick=ERRORBAR_LINEWIDTH,
                        zorder=3,
                    )

            # Optionally overlay combined success with hatched bars if columns exist
            if show_combined_hatched:
                comb_vals = []
                comb_any = False
                for cath_code in classes:
                    comb_col = f"per_class.{level}.{cath_code}.combined_success"
                    value = row.get(comb_col, np.nan)
                    comb_vals.append(value)
                    if not np.isnan(value):
                        comb_any = True

                if comb_any:
                    comb_vals = np.array(comb_vals)
                    ax.bar(
                        x_positions,
                        comb_vals * 100,
                        bar_width,
                        color=palette[j % len(palette)],
                        alpha=STANDARD_BAR_ALPHA_OVERLAY,
                        hatch=STANDARD_HATCH_PATTERN,
                        edgecolor="white",
                        linewidth=STANDARD_BAR_EDGE_WIDTH,
                    )

        # Labels and aesthetics
        x_ticks_rotation = 30
        if plot_aggregate and len(classes) > 0:
            ax.set_xticks(np.concatenate(([agg_x], x_base)))
            ax.set_xticklabels(
                [aggregate_label] + classes, rotation=x_ticks_rotation, ha="right"
            )
            # Vertical separator for clarity
            ax.axvline(
                x=separator_x, color="black", linestyle="-", alpha=STANDARD_REFERENCE_LINE_ALPHA, linewidth=STANDARD_REFERENCE_LINE_WIDTH
            )
        else:
            ax.set_xticks(x_base)
            ax.set_xticklabels(classes, rotation=x_ticks_rotation, ha="right")
        ax.set_title(f"Level {level} Classes Success Rate (Common/Random selection)")

        ax.set_ylabel("Success (%)")
        ax.set_ylim(0, 105)
        ax.grid(axis="y", linestyle=STANDARD_GRID_LINESTYLE, alpha=STANDARD_GRID_ALPHA, linewidth=STANDARD_GRID_LINEWIDTH)

    # Legend (sampler rows)
    if plot_legend:
        handles = []
        labels = []
        for j, (idx, row) in enumerate(df.iterrows()):
            patch = plt.Rectangle(
                (0, 0),
                1,
                1,
                color=palette[j % len(palette)],
                alpha=STANDARD_LEGEND_PATCH_ALPHA,
                edgecolor="white",
                linewidth=STANDARD_BAR_EDGE_WIDTH,
            )
            # Label from experiment name
            if row.get("name") in sampler_display_names:
                label = sampler_display_names[row.get("name")]
            else:
                label = row.get("name", f"Row {j+1}")
            handles.append(patch)
            labels.append(label)

        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.05),
            fancybox=True,
            shadow=False,
            ncol=len(handles),
        )

    plt.tight_layout()
    if plot_legend:
        plt.subplots_adjust(bottom=0.16)

    if save_path:
        save_pdf_png(fig, save_path, dpi_png=dpi)

    return fig


def plot_c_level_diversity_comparison(
    df, width_frac=1.0, aspect=1.0, save_path=None, dpi=300, markersize=None
):
    """
    Create a visualization comparing diversity metrics across C-level classes.

    Args:
        df: DataFrame with diversity metrics
        width_frac: Fraction of full width for figure (default: 1.0)
        aspect: Height/width ratio (default: 1.0)
        save_path: Optional path to save the figure
        dpi: Resolution for the output figure (for PNG output)

    Returns:
        matplotlib Figure object
    """
    # Sort by length to ensure proper line ordering
    df = df.sort_values(["class", "model", "length"])

    # Create class labels dictionary for the titles
    class_labels = {
        "1": "Mainly α",
        "2": "Mainly β",
        "3": "Mixed α/β",
    }

    # Set style for a professional look
    sns.set_style("whitegrid")

    # Calculate figure size using publication standards
    fig_w, fig_h = figsize_from_full_width(width_frac=width_frac, aspect=aspect)
    # Set up the figure
    fig, axes = plt.subplots(3, 1, figsize=(fig_w, fig_h), sharex=True, sharey=True, dpi=dpi)

    # Set up a color palette - matching plot_cath_metrics_by_temp
    palette = {"esm_default": "teal", "guided": "hotpink"}

    # Plot each class
    for i, (c, label) in enumerate(class_labels.items()):
        # Filter for the current class
        class_data = df[df["class"] == c]

        # Plot mean TM score
        sns.lineplot(
            data=class_data,
            x="length",
            y="mean_tm",
            hue="model",
            style="model",
            markers=True,
            dashes=False,
            palette=palette,
            ax=axes[i],
            markersize=markersize,
        )

        # Add error bands (mean ± std)
        for model, color in zip(palette.keys(), palette.values()):
            model_data = class_data[class_data["model"] == model]
            x = model_data["length"]
            y = model_data["mean_tm"]
            std = model_data["std_tm"]
            axes[i].fill_between(x, y - std, y + std, alpha=0.2, color=color)

        # Add title and labels
        axes[i].set_title(label)

        # Only add x-label to bottom plot
        if i == 2:  # Bottom row
            axes[i].set_xlabel("Length")
        else:
            axes[i].set_xlabel("")

        # Add grid for readability
        axes[i].grid(axis="y", linestyle=STANDARD_GRID_LINESTYLE, alpha=STANDARD_GRID_ALPHA, linewidth=STANDARD_GRID_LINEWIDTH)

        # Set y-ticks to have 2 decimal places
        axes[i].yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.2f"))

    # Set common labels
    axes[0].set_ylabel("Pairwise TM Score")
    for i in range(1, 3):
        axes[i].set_ylabel("Pairwise TM Score")

    # Remove individual legends
    for ax in axes:
        if ax.get_legend() is not None:
            ax.get_legend().remove()

    # Create custom legend - matching plot_cath_metrics_by_temp style
    handles = []
    labels = []

    # Add model configurations to legend
    for model_type, color in palette.items():
        model_patch = plt.Rectangle(
            (0, 0), 1, 1, color=color, alpha=STANDARD_LEGEND_PATCH_ALPHA, edgecolor="white", linewidth=STANDARD_BAR_EDGE_WIDTH
        )

        # Get display name for this model
        model_label = (
            "Unconditional" if model_type == "esm_default" else "ProteinGuided"
        )

        handles.append(model_patch)
        labels.append(model_label)

    # Add legend at the bottom - matching plot_cath_metrics_by_temp
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.05),
        fancybox=True,
        shadow=False,
        ncol=2,
        fontsize=20,
    )

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.1)

    # Add annotation for the number of structures with improved positioning
    for i, c in enumerate(class_labels.keys()):
        class_data = df[df["class"] == c]

        # Create a dictionary to track annotation positions and avoid overlap
        position_tracker = {}

        for model in palette.keys():
            model_data = class_data[class_data["model"] == model]

            for _, row in model_data.iterrows():
                length = row["length"]
                mean_tm = row["mean_tm"]

                # Create a key based on approximate position
                pos_key = f"{length:.1f}"

                # Initialize position counter if this is first annotation at this position
                if pos_key not in position_tracker:
                    position_tracker[pos_key] = 0

                # Calculate vertical offset based on how many annotations are already at this x-position
                # Alternate sides for different models
                offset = -15 if model == "esm_default" else 15
                offset_idx = position_tracker[pos_key]

                # Update the tracker
                position_tracker[pos_key] += 1

                axes[i].annotate(
                    f"n={row['num_structures']}",
                    xy=(length, mean_tm),
                    xytext=(0, offset * (offset_idx + 1)),  # staggered offset
                    textcoords="offset points",
                    ha="center",
                    va="top" if offset < 0 else "bottom",
                    fontsize=16,
                    color=palette[model],
                    bbox=dict(
                        boxstyle="round,pad=0.2", fc="white", alpha=0.7, ec="none"
                    ),
                )

    # Save the figure if a path is provided
    if save_path:
        save_pdf_png(fig, save_path, dpi_png=dpi)

    return fig


def format_diversity_json_to_df(output_dir, model_name=None):
    """
    Parse diversity_metrics.json and convert to DataFrame format.

    Args:
        output_dir: Directory containing diversity_metrics.json
        model_name: Optional name to assign to the model column

    Returns:
        DataFrame with columns: level, class, length, mean_tm, std_tm, num_structures, model
    """
    diversity_file = Path(output_dir) / "diversity_metrics.json"
    with open(diversity_file, "r") as f:
        diversity = json.load(f)
    df = []
    for level, level_results in diversity.items():
        for cath_class, length_results in level_results.items():
            for length, results in length_results.items():
                df.append(
                    {
                        "level": level,
                        "class": cath_class,
                        "length": int(length),
                        "mean_tm": results["mean_tm"],
                        "std_tm": results["std_tm"],
                        "num_structures": results["num_structures"],
                    }
                )
    df = pd.DataFrame(df).sort_values(by=["class", "length"]).reset_index(drop=True)
    if model_name is not None:
        df["model"] = model_name
    return df


def plot_diversity_metrics(
    df,
    sampler_display_names=None,
    width_frac=1.0,
    aspect=1.6,
    save_path=None,
    dpi=300,
    bar_width=None,
    plot_legend=True,
    palette=None,
    levels=["A", "T"],
    top_n_classes=None,
    min_samples=5,
    markersize=8,
):
    """
    Create a visualization of diversity metrics (pairwise TM scores) for A and T level classes.

    Args:
        df: DataFrame with diversity metrics (output from format_diversity_json_to_df)
        sampler_display_names: Dictionary mapping model names to display names for legend
        width_frac: Fraction of full width for figure (default: 1.0)
        aspect: Height/width ratio (default: 1.6)
        save_path: Optional path to save the figure
        dpi: Resolution of the figure (for PNG output)
        bar_width: Width of bars (auto-calculated if None) - unused for lineplot
        plot_legend: Whether to show legend
        palette: List of colors for different models
        levels: List of CATH levels to plot (default ["A", "T"])
        top_n_classes: Optional limit on number of classes to show per level
        min_samples: Minimum number of samples required for both methods (default 5)
        markersize: Size of markers in lineplot

    Returns:
        matplotlib Figure object
    """
    # Set default display names if none provided
    if sampler_display_names is None:
        sampler_display_names = {
            "esm_default": "Unconditional",
            "guided": "ProteinGuided",
        }

    # Derive default palette
    if palette is None:
        palette = ["teal", "hotpink"]

    # Set style for a professional look
    sns.set_style("whitegrid")

    # Calculate figure size using publication standards
    fig_w, fig_h = figsize_from_full_width(width_frac=width_frac, aspect=aspect)
    # Create figure with subplots (2 rows, 1 column)
    fig, axes = plt.subplots(len(levels), 1, figsize=(fig_w, fig_h), sharex=False, dpi=dpi)
    if len(levels) == 1:
        axes = [axes]

    # Get unique models in the data
    models = df["model"].unique()

    # Create a color palette mapping
    palette_dict = {model: palette[j % len(palette)] for j, model in enumerate(models)}

    # Loop through each CATH level
    for i, level in enumerate(levels):
        ax = axes[i]

        # Filter data for this level
        level_data = df[df["level"] == level].copy()

        if level_data.empty:
            logger.warning(f"No diversity data found for level {level}")
            continue

        # Aggregate across lengths: compute weighted mean by num_structures
        aggregated_data = []
        for model in models:
            model_data = level_data[level_data["model"] == model]
            for cath_class in model_data["class"].unique():
                class_data = model_data[model_data["class"] == cath_class]

                # Weighted mean of TM scores
                total_structures = class_data["num_structures"].sum()
                if total_structures > 0:
                    weighted_mean_tm = (
                        class_data["mean_tm"] * class_data["num_structures"]
                    ).sum() / total_structures

                    # Weighted std (approximate as mean of stds weighted by num_structures)
                    weighted_std_tm = (
                        class_data["std_tm"] * class_data["num_structures"]
                    ).sum() / total_structures

                    aggregated_data.append(
                        {
                            "model": model,
                            "class": cath_class,
                            "mean_tm": weighted_mean_tm,
                            "std_tm": weighted_std_tm,
                            "num_structures": int(total_structures),
                        }
                    )

        agg_df = pd.DataFrame(aggregated_data)

        if agg_df.empty:
            logger.warning(f"No aggregated data for level {level}")
            continue

        # Filter: only keep classes where ALL models have at least min_samples
        # Need to check for missing entries (which means 0 structures)
        all_classes = agg_df["class"].unique()
        valid_classes = []

        for cath_class in all_classes:
            # Check if all models have this class with >= min_samples
            has_sufficient_samples = True
            for model in models:
                model_class_data = agg_df[
                    (agg_df["model"] == model) & (agg_df["class"] == cath_class)
                ]
                # If no entry exists or num_structures < min_samples, exclude this class
                if (
                    model_class_data.empty
                    or model_class_data.iloc[0]["num_structures"] < min_samples
                ):
                    has_sufficient_samples = False
                    break

            if has_sufficient_samples:
                valid_classes.append(cath_class)

        agg_df = agg_df[agg_df["class"].isin(valid_classes)]

        if agg_df.empty:
            logger.warning(
                f"No classes with >= {min_samples} samples for all models at level {level}"
            )
            continue

        # Find the guidance model to use for sorting
        # Assume the last model in the list is guidance, or look for "guided" in the name
        guidance_model = None
        for model in models:
            if "guided" in model.lower():
                guidance_model = model
                break
        if guidance_model is None:
            guidance_model = models[-1]  # Default to last model

        # Sort classes by guidance diversity (mean_tm) from low to high
        guidance_data = agg_df[agg_df["model"] == guidance_model]
        sorted_classes = guidance_data.sort_values("mean_tm")["class"].unique().tolist()

        # Optionally limit to top N classes
        if top_n_classes is not None:
            sorted_classes = sorted_classes[:top_n_classes]

        # Filter agg_df to only include sorted_classes
        agg_df = agg_df[agg_df["class"].isin(sorted_classes)]

        # Create x positions for classes
        x_positions = {cls: idx for idx, cls in enumerate(sorted_classes)}

        # Plot lines for each model
        for j, model in enumerate(models):
            model_data = agg_df[agg_df["model"] == model].copy()

            # Add x position
            model_data["x_pos"] = model_data["class"].map(x_positions)
            model_data = model_data.sort_values("x_pos")

            x_vals = model_data["x_pos"].values
            y_vals = model_data["mean_tm"].values
            std_vals = model_data["std_tm"].values
            n_structures = model_data["num_structures"].values

            # Calculate standard error: SE = std / sqrt(n_pairs)
            # n_pairs = n_structures * (n_structures - 1) / 2
            n_pairs = n_structures * (n_structures - 1) / 2
            se_vals = std_vals / np.sqrt(n_pairs)

            # Get display name
            if model in sampler_display_names:
                label = sampler_display_names[model]
            else:
                label = model

            # Plot line
            ax.plot(
                x_vals,
                y_vals,
                color=palette_dict[model],
                marker="o",
                markersize=markersize,
                linewidth=2,
                label=label,
                alpha=STANDARD_BAR_ALPHA_SOLID,
            )

            # Add error bars
            ax.errorbar(
                x_vals,
                y_vals,
                yerr=se_vals,
                fmt="none",
                ecolor="black",
                elinewidth=ERRORBAR_LINEWIDTH,
                capsize=STANDARD_ERRORBAR_CAPSIZE,
                capthick=ERRORBAR_LINEWIDTH,
                zorder=2,
            )

        # Set x-ticks and labels
        ax.set_xticks(range(len(sorted_classes)))
        ax.set_xticklabels(sorted_classes, rotation=45, ha="right")

        # Set titles and labels
        ax.set_title(f"CATH Level {level}")
        ax.set_ylabel("Pairwise TM Score")
        if i == len(levels) - 1:  # Only bottom plot
            ax.set_xlabel("CATH Class")

        # Set y-axis limits
        ax.set_ylim(0, 1.0)

        # Add grid for readability
        ax.grid(axis="y", linestyle=STANDARD_GRID_LINESTYLE, alpha=STANDARD_GRID_ALPHA, linewidth=STANDARD_GRID_LINEWIDTH)

        # Format y-axis to 2 decimal places
        ax.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.2f"))

        # Add legend to each subplot
        if plot_legend:
            ax.legend(loc="upper left", fancybox=True, shadow=False)

    # Adjust layout
    plt.tight_layout()

    if save_path:
        save_pdf_png(fig, save_path, dpi_png=dpi)

    return fig


def make_figure_diversity(
    experiments=None,
    sampler_display_names=None,
    levels=["A", "T"],
    width_frac=1.0,
    aspect=0.83,
    save_path=base_dir / "figures" / "diversity_metrics.png",
    dpi=300,
    palette=None,
    top_n_classes=None,
    min_samples=5,
    markersize=8,
):
    """
    Build inputs, load diversity metrics from JSON files, and plot diversity metrics
    for A and T level classes using lineplots.

    Args:
        experiments: List of experiment configurations (dicts with keys: name, sampler,
                     parent_dir, run_dir, dir_name)
        sampler_display_names: Dictionary mapping experiment names to display names
        levels: List of CATH levels to plot (default ["A", "T"])
        width_frac: Fraction of full width for figure (default: 1.0)
        aspect: Height/width ratio (default: 0.83)
        save_path: Path to save the figure
        dpi: Resolution of the figure (for PNG output)
        palette: List of colors for different experiments
        top_n_classes: Optional limit on number of classes to show per level
        min_samples: Minimum number of samples required for both methods (default 5)
        markersize: Size of markers in lineplot

    Returns:
        matplotlib Figure object
    """
    if experiments is None:
        experiments = _get_default_experiments()

    if sampler_display_names is None:
        sampler_display_names = _get_default_sampler_display_names()

    if palette is None:
        palette = _get_default_palette()

    all_dataframes = []

    for exp in experiments:
        logger.info(f"Loading diversity metrics for {exp['name']}...")

        # Determine parent directory path
        if exp.get("parent_dir") == "baselines":
            parent_path = base_dir / "outputs" / "generated" / "baselines"
        else:
            parent_path = base_dir / "outputs" / "generated"

        # Construct path to diversity metrics file
        sampler_name = exp["sampler"]
        run_dir = exp["run_dir"]
        dir_name = exp["dir_name"]
        
        # Handle run_dir as list (take first element)
        if isinstance(run_dir, list):
            run_dir = run_dir[0]

        diversity_dir = parent_path / sampler_name / run_dir / dir_name

        # Check if diversity_metrics.json exists
        diversity_file = diversity_dir / "diversity_metrics.json"
        if not diversity_file.exists():
            logger.warning(f"Diversity metrics file not found: {diversity_file}")
            continue

        # Load and parse the diversity metrics
        try:
            df = format_diversity_json_to_df(diversity_dir, model_name=exp["name"])

            # Filter to only the requested levels
            df = df[df["level"].isin(levels)]

            if not df.empty:
                all_dataframes.append(df)
                logger.info(
                    f"  Loaded {len(df)} diversity metric entries for {exp['name']}"
                )
            else:
                logger.warning(f"  No data for levels {levels} in {exp['name']}")
        except Exception as e:
            logger.error(f"Failed to load diversity metrics for {exp['name']}: {e}")
            continue

    if not all_dataframes:
        logger.error("No diversity data loaded from any experiment!")
        return None

    # Concatenate all dataframes
    df_plot = pd.concat(all_dataframes, ignore_index=True)

    logger.info(f"Combined DataFrame has {len(df_plot)} rows")

    # Plot the diversity metrics
    fig = plot_diversity_metrics(
        df=df_plot,
        sampler_display_names=sampler_display_names,
        width_frac=width_frac,
        aspect=aspect,
        save_path=save_path,
        dpi=dpi,
        palette=palette,
        levels=levels,
        top_n_classes=top_n_classes,
        min_samples=min_samples,
        markersize=markersize,
    )

    logger.info(f"Figure saved as {save_path}")

    return fig


def make_figure_cath_metrics_per_class(
    plot_aggregate=False,
    width_frac=1.0,
    aspect=0.44,
    group="common",
    save_path=base_dir / "figures" / "cath_metrics_per_class.png",
    experiments=None,
    sampler_display_names=None,
    palette=None,
):
    """
    Build inputs, run process_generation_metrics(per_class=True), and plot per-class
    accuracies by level using plot_cath_metrics_per_class for selected A/T groups
    ["common", "random"] loaded from selected_cath_codes.json.
    """
    if experiments is None:
        experiments = _get_default_experiments()

    if sampler_display_names is None:
        sampler_display_names = _get_default_sampler_display_names()

    if palette is None:
        palette = _get_default_palette()

    compute_designability = True

    # Load selected codes for A/T groups and choose the requested group
    selected_codes = _load_selected_cath_codes()
    level_classes = {"A": [], "T": []}
    if selected_codes is not None and group in ["common", "random"]:
        level_classes = {
            "A": selected_codes.get("A", {}).get(group, []),
            "T": selected_codes.get("T", {}).get(group, []),
        }

    # Optional: path to class counts JSON (sorted by training frequency if provided)
    class_counts_json_path = (
        base_dir / "data/fold_classifier/class_distribution_stats.json"
    )

    all_rows = []
    for exp in experiments:
        logger.info(f"Processing per-class for {exp['name']}...")

        # Determine parent directory path
        if exp.get("parent_dir") == "baselines":
            parent_path = base_dir / "outputs" / "generated" / "baselines"
        else:
            parent_path = base_dir / "outputs" / "generated"

        # Get metrics with per-class columns
        results = process_generation_metrics(
            sampler_name=exp["sampler"],
            output_parent_dir=parent_path,
            experiment_names=exp["run_dir"],
            dir_names=[exp["dir_name"]],
            sample_count_by_level=exp.get("sample_count_by_level", None),
            best_of_n_count_by_level=exp.get("best_of_n_count_by_level", None),
            per_class=True,
            compute_designability=compute_designability,
        )

        # Keep per-class columns and sampler for legend
        results["name"] = exp.get("name")
        keep_cols = ["name"] + [
            c for c in results.columns if c.startswith("per_class.")
        ]
        results_subset = results[keep_cols]

        if not results_subset.empty:
            all_rows.append(results_subset)
            logger.info(f"  Added per-class metrics row for {exp['name']}")
        else:
            logger.warning(f"  No per-class data found for {exp['name']}")

    if not all_rows:
        logger.error("No per-class data collected. Please check experiment configs.")
        return

    df_plot = pd.concat(all_rows, ignore_index=True)

    logger.info(
        f"Per-class DataFrame has {len(df_plot)} rows and {len(df_plot.columns)} columns"
    )

    fig = plot_cath_metrics_per_class(
        df=df_plot,
        level_classes=level_classes,
        class_counts_json_path=class_counts_json_path,
        sampler_display_names=sampler_display_names if sampler_display_names else None,
        width_frac=width_frac,
        aspect=aspect,
        save_path=save_path,
        dpi=300,
        palette=palette,
        show_combined_hatched=bool(compute_designability),
        plot_aggregate=plot_aggregate,
        aggregate_label="Avg",
        aggregate_gap=2,
    )

    logger.info(f"Figure saved as {save_path}")


def make_figure_cath_metrics(
    experiments=None,
    sampler_display_names=None,
    levels=["A", "T"],
    width_frac=1.0,
    aspect=0.8,
    save_path=base_dir / "figures" / "cath_metrics_full.png",
    palette=None,
):
    """
    Build inputs, run process_generation_metrics (with combined metrics if available),
    and plot accuracy + combined success using plot_cath_metrics.

    Mirrors make_figure_cath_metrics_accuracy_only but uses plot_cath_metrics.
    """
    if experiments is None:
        experiments = _get_default_experiments()

    if sampler_display_names is None:
        sampler_display_names = _get_default_sampler_display_names()

    if palette is None:
        palette = _get_default_palette()

    all_results = []

    selected_codes = _load_selected_cath_codes()

    for exp in experiments:
        logger.info(f"Processing {exp['name']}...")

        # Determine parent directory path
        if exp["parent_dir"] == "baselines":
            parent_path = base_dir / "outputs" / "generated" / "baselines"
        else:
            parent_path = base_dir / "outputs" / "generated"

        # Get metrics; include designability if available to enable combined success
        results = process_generation_metrics(
            sampler_name=exp["sampler"],
            output_parent_dir=parent_path,
            compute_designability=True,
            per_class=True,
            experiment_names=exp["run_dir"],
            dir_names=[exp["dir_name"]],
            sample_count_by_level=exp.get("sample_count_by_level", None),
            best_of_n_count_by_level=exp.get("best_of_n_count_by_level", None),
        )

        # Sanity logs for per-class availability
        per_class_cols = [c for c in results.columns if c.startswith("per_class.")]
        if not per_class_cols:
            logger.warning(
                f"No per_class.* columns found for {exp['name']}. Did you compute per_class=True and have metrics available?"
            )

        # Aggregate A/T into ["common","random"] using per-class + selected codes
        if selected_codes is None:
            logger.warning(
                "Selected CATH codes JSON not found; grouped ['common','random'] A/T metrics will be NaN."
            )
        results = _add_grouped_metrics_from_per_class(results, selected_codes)

        # Keep only the columns required by plot (accuracy, combined_success, counts)
        plot_cols = []
        for level in levels:
            if level == "C":
                cats = ["mainly_alpha", "mainly_beta", "mixed_alpha_beta"]
            else:
                cats = ["common", "random"]
            for cat in cats:
                plot_cols.extend(
                    [
                        f"{level}_{cat}_accuracy",
                        f"{level}_{cat}_combined_success",
                        f"{level}_{cat}_counts",
                    ]
                )

        keep_cols = [c for c in results.columns if c in plot_cols]
        # Attach experiment name to each row for legend mapping
        results["name"] = exp.get("name")
        if "name" not in keep_cols:
            keep_cols = ["name"] + keep_cols

        results_clean = results[keep_cols].dropna(axis=0, how="all")

        if not results_clean.empty:
            all_results.append(results_clean)
            logger.info(f"  Added {len(results_clean)} rows for {exp['name']}")
        else:
            logger.warning(f"  No valid data found for {exp['name']}")

    if not all_results:
        logger.error("No valid data found from any experiment!")
        return

    df = pd.concat(all_results, ignore_index=True)
    if "name" not in df.columns:
        # As a fallback, add names in order of experiments
        df["name"] = [e["name"] for e in experiments][: len(df)]

    logger.info(f"Combined DataFrame has {len(df)} rows and {len(df.columns)} columns")

    fig = plot_cath_metrics(
        df=df,
        sampler_display_names=sampler_display_names,
        width_frac=width_frac,
        aspect=aspect,
        dpi=300,
        plot_legend=True,
        palette=palette,
        levels=levels,
        save_path=save_path,
    )

    logger.info(f"Figure saved as {save_path}")


def make_figure_novelty(
    experiments=None,
    sampler_display_names=None,
    levels=["A", "T"],
    width_frac=1.0,
    aspect=0.6,
    save_path=base_dir / "figures" / "novelty_metrics.png",
    dpi=300,
    palette=None,
):
    """
    Build inputs, load novelty_metrics.json for each experiment, aggregate per level (A, T)
    using sample-count-weighted means and pooled standard error, and plot as a grouped bar chart.

    The novelty metric is the best TM-score to any structure in the Foldseek DB
    (lower is more novel).

    Returns:
        matplotlib Figure object
    """
    if experiments is None:
        experiments = _get_default_experiments()

    if sampler_display_names is None:
        sampler_display_names = _get_default_sampler_display_names()

    if palette is None:
        palette = _get_default_palette()

    # Style
    sns.set_style("whitegrid")

    # Collect aggregated rows: one per (experiment, level)
    rows = []
    for exp in experiments:
        logger.info(f"Loading novelty metrics for {exp['name']}...")
        if exp.get("parent_dir") == "baselines":
            parent_path = base_dir / "outputs" / "generated" / "baselines"
        else:
            parent_path = base_dir / "outputs" / "generated"

        metrics_dir = parent_path / exp["sampler"] / exp["run_dir"] / exp["dir_name"]
        nov_path = metrics_dir / "novelty_metrics.json"
        if not nov_path.exists():
            logger.warning(f"novelty_metrics.json not found: {nov_path}")
            continue

        try:
            with nov_path.open("r") as f:
                novelty_json = json.load(f)
        except Exception as e:
            logger.error(f"Failed to read {nov_path}: {e}")
            continue

        # Aggregate per requested level
        for level in levels:
            level_dict = novelty_json.get(level, {})
            if not isinstance(level_dict, dict) or not level_dict:
                logger.warning(f"No novelty entries for level {level} in {nov_path}")
                continue

            # Gather per-class stats
            class_means = []
            class_stds = []
            class_counts = []
            for class_id, stats in level_dict.items():
                try:
                    m = float(stats.get("mean_novelty", np.nan))
                    s = float(stats.get("std_novelty", np.nan))
                    n = int(stats.get("num_structures", 0))
                except Exception:
                    m, s, n = np.nan, np.nan, 0
                if (not np.isnan(m)) and (not np.isnan(s)) and (n > 0):
                    class_means.append(m)
                    class_stds.append(s)
                    class_counts.append(n)

            if not class_counts:
                logger.warning(
                    f"No valid class stats for level {level} in {exp['name']}"
                )
                continue

            counts = np.array(class_counts, dtype=float)
            means = np.array(class_means, dtype=float)
            stds = np.array(class_stds, dtype=float)
            total_n = counts.sum()
            if total_n <= 0:
                continue

            # Weighted mean
            weighted_mean = float((means * counts).sum() / total_n)

            # Pooled variance using per-class stds and means
            # var_pooled = [sum((n_i-1)s_i^2) + sum(n_i (m_i - M)^2)] / (N - 1)
            sum_within = float(((counts - 1.0) * (stds**2)).sum())
            sum_between = float((counts * ((means - weighted_mean) ** 2)).sum())
            denom = max(total_n - 1.0, 1.0)
            pooled_var = (sum_within + sum_between) / denom
            pooled_std = float(np.sqrt(max(pooled_var, 0.0)))
            se = float(pooled_std / np.sqrt(total_n))

            rows.append(
                {
                    "name": exp["name"],
                    "level": level,
                    "mean": weighted_mean,
                    "se": se,
                    "n": int(total_n),
                }
            )

    if not rows:
        logger.error("No novelty data aggregated from any experiment!")
        return None

    df = pd.DataFrame(rows)

    # Prepare plot
    # Levels on x; one bar per experiment at each level
    levels_present = [lvl for lvl in ["A", "T"] if lvl in df["level"].unique()]
    if not levels_present:
        levels_present = sorted(df["level"].unique())

    exps = df["name"].unique().tolist()
    color_map = {e: palette[i % len(palette)] for i, e in enumerate(exps)}

    # Calculate figure size using publication standards
    fig_w, fig_h = figsize_from_full_width(width_frac=width_frac, aspect=aspect)
    fig, ax = plt.subplots(1, 1, figsize=(fig_w, fig_h), dpi=dpi)

    # Bar positioning
    num_exps = len(exps)
    bar_width = 0.8 / max(1, num_exps)
    x_base = np.arange(len(levels_present))

    for j, exp_name in enumerate(exps):
        sub = df[df["name"] == exp_name]
        # Ensure order by levels_present
        means = []
        ses = []
        for lvl in levels_present:
            row = sub[sub["level"] == lvl]
            if not row.empty:
                means.append(float(row.iloc[0]["mean"]))
                ses.append(float(row.iloc[0]["se"]))
            else:
                means.append(np.nan)
                ses.append(np.nan)

        x_pos = x_base + j * bar_width - (num_exps - 1) * bar_width / 2.0
        bars = ax.bar(
            x_pos,
            np.array(means),
            bar_width,
            color=color_map[exp_name],
            alpha=STANDARD_BAR_ALPHA_SOLID,
            edgecolor="white",
            linewidth=STANDARD_BAR_EDGE_WIDTH,
        )

        # Error bars (SE)
        for xv, m, se in zip(x_pos, means, ses):
            if (m is not None) and (not np.isnan(m)) and (se is not None) and (se >= 0):
                ax.errorbar(
                    xv,
                    m,
                    yerr=se,
                    fmt="none",
                    ecolor="black",
                    elinewidth=ERRORBAR_LINEWIDTH,
                    capsize=STANDARD_ERRORBAR_CAPSIZE,
                    capthick=ERRORBAR_LINEWIDTH,
                    zorder=3,
                )

    # Axes labels and ticks
    ax.set_xticks(x_base)
    ax.set_xticklabels([f"Level {lvl}" for lvl in levels_present])
    ax.set_ylabel("Best TM-score to PDB (lower is more novel)")
    ax.set_title("Novelty (Foldseek best TM-score) by CATH Level")
    ax.set_ylim(0.0, 1.0)
    ax.grid(axis="y", linestyle=STANDARD_GRID_LINESTYLE, alpha=STANDARD_GRID_ALPHA, linewidth=STANDARD_GRID_LINEWIDTH)

    # Legend
    handles = []
    labels = []
    for exp_name in exps:
        patch = plt.Rectangle(
            (0, 0), 1, 1, color=color_map[exp_name], alpha=STANDARD_LEGEND_PATCH_ALPHA, edgecolor="white"
        )
        label = sampler_display_names.get(exp_name, exp_name)
        handles.append(patch)
        labels.append(label)
    ax.legend(handles, labels, loc="upper right", fancybox=True, shadow=False)

    plt.tight_layout()
    if save_path:
        save_pdf_png(fig, save_path, dpi_png=dpi)
        logger.info(f"Figure saved as {save_path}")

    return fig


def make_figure_stochasticity(
    experiments: list[dict] = None,
    width_frac: float = 1.0,
    aspect: float = 0.6,
    dpi: int = 300,
    save_path: Path | None = base_dir / "figures" / "stochasticity_metrics.png",
    markersize: int | None = 10,
):
    """
    Create a 3x3 line plot showing reclassification accuracy vs stochasticity for
    two samplers (esm_fm dotted, guided solid) across C/A/T levels and groups.

    Each experiment dict should include:
      - name: str
      - sampler: str ("guided" or "esm_fm")
      - parent_dir: str ("baselines" or "guided")
      - run_dir: str (e.g., "generation_YYYYMMDD_HHMMSS")
      - dt: float
      - x1_temp: float
      - guide_temp: float | None (ignored for esm_fm)
    """

    if experiments is None:
        experiments = [
            {
                "name": "ESM-FM",
                "sampler": "esm_fm",
                "parent_dir": "baselines",
                "run_dir": "generation_20250911_115639",
                "dt": 0.005,
                "x1_temp": 0.7,
                "guide_temp": None,
            },
            {
                "name": "Guided",
                "sampler": "guided",
                "parent_dir": "guided",
                "run_dir": "generation_20250909_214955",
                "dt": 0.005,
                "x1_temp": 0.3,
                "guide_temp": 0.01,
            },
        ]

    # Categories per level
    level_to_groups = {
        "C": ["mainly_alpha", "mainly_beta", "mixed_alpha_beta"],
        "A": ["common", "random"],
        "T": ["common", "random"],
    }
    group_display = {
        "mainly_alpha": "Mainly α",
        "mainly_beta": "Mainly β",
        "mixed_alpha_beta": "Mixed α/β",
        "common": "Common",
        "random": "Random",
    }

    # Styles
    sns.set_style("whitegrid")

    # Colors and styles per sampler
    sampler_styles = {
        "esm_fm": {
            "color": "teal",
            "linestyle": ":",
            "label": "Unconditional (ESM-FM)",
        },
        "guided": {"color": "hotpink", "linestyle": "-", "label": "ProteinGuided"},
    }

    # Helper: parse x1_temp/dt/stochasticity from esm_fm subdir name
    def _parse_esmfm_dir_params(dir_name: str) -> dict:
        params: dict = {}
        parts = dir_name.split("-")
        for p in parts:
            if "x1_temp_" in p:
                try:
                    params["x1_temp"] = float(p.split("x1_temp_")[-1])
                except Exception:
                    pass
            if "dt_" in p:
                try:
                    params["dt"] = float(p.split("dt_")[-1])
                except Exception:
                    pass
            if "stochasticity_" in p:
                try:
                    params["stochasticity"] = float(p.split("stochasticity_")[-1])
                except Exception:
                    pass
        return params

    # Helper: flatten metrics json to expected columns
    def _flatten_metrics_json(metrics_json: dict) -> dict:
        row: dict = {}
        for level, data in metrics_json.items():
            if level not in ["C", "A", "T"]:
                continue
            # Overall
            if "overall_accuracy" in data:
                row[f"{level}_overall_accuracy"] = data.get("overall_accuracy", np.nan)
                row[f"{level}_overall_counts"] = data.get("overall_counts", np.nan)
            # Groups
            for grp in level_to_groups[level]:
                acc_key = f"{grp}_accuracy"
                cnt_key = f"{grp}_counts"
                if acc_key in data:
                    row[f"{level}_{grp}_accuracy"] = data.get(acc_key, np.nan)
                if cnt_key in data:
                    row[f"{level}_{grp}_counts"] = data.get(cnt_key, np.nan)
        return row

    # Load data per sampler
    sampler_to_df: dict[str, pd.DataFrame] = {}

    for exp in experiments:
        sampler = exp["sampler"]
        parent_path = (
            base_dir / "outputs" / "generated" / "baselines"
            if exp.get("parent_dir") == "baselines"
            else base_dir / "outputs" / "generated"
        )

        if sampler == "guided":
            # Use existing processor
            df = process_generation_metrics(
                sampler_name="guided",
                output_parent_dir=parent_path,
                experiment_names=[exp["run_dir"]],
                compute_designability=False,
            )
            # Filter
            filt = (np.isclose(df.get("dt", np.nan), exp["dt"])) & (
                np.isclose(df.get("x1_temp", np.nan), exp["x1_temp"])
            )
            if exp.get("guide_temp") is not None and "guide_temp" in df.columns:
                filt = filt & np.isclose(df["guide_temp"], exp["guide_temp"])
            df = df[filt].copy()
            if "eta" in df.columns:
                df["stochasticity"] = df["eta"]
            df["sampler"] = "guided"
            sampler_to_df["guided"] = df

        elif sampler == "esm_fm":
            # Manual parse of esm_fm output directory
            run_base = parent_path / "esm_fm" / exp["run_dir"]
            if not run_base.is_dir():
                logger.warning(f"esm_fm run directory not found: {run_base}")
                continue
            rows: list[dict] = []
            for sub in sorted([p for p in run_base.iterdir() if p.is_dir()]):
                params = _parse_esmfm_dir_params(sub.name)
                if not params:
                    continue
                # Filter by dt/x1_temp
                if ("dt" not in params) or ("x1_temp" not in params):
                    continue
                if not (
                    np.isclose(params["dt"], exp["dt"])
                    and np.isclose(params["x1_temp"], exp["x1_temp"])
                ):
                    continue
                # Load metrics json
                metrics_file = sub / "reclassification_metrics.json"
                if not metrics_file.exists():
                    continue
                try:
                    with open(metrics_file, "r") as f:
                        metrics_json = json.load(f)
                except Exception as e:
                    logger.warning(f"Failed to read {metrics_file}: {e}")
                    continue
                row = {
                    "sampler": "esm_fm",
                    "dt": params.get("dt", np.nan),
                    "x1_temp": params.get("x1_temp", np.nan),
                    "stochasticity": params.get("stochasticity", np.nan),
                }
                row.update(_flatten_metrics_json(metrics_json))
                rows.append(row)
            if rows:
                sampler_to_df["esm_fm"] = pd.DataFrame(rows).sort_values(
                    by=["stochasticity"]
                )
            else:
                logger.warning(
                    f"No esm_fm rows collected after filtering dt/x1_temp for run {exp['run_dir']}"
                )
        else:
            logger.warning(f"Unsupported sampler for stochasticity plot: {sampler}")

    # Prepare x-axis values (intersection across samplers)
    x_values: set[float] = set()
    for i, df in enumerate(sampler_to_df.values()):
        if "stochasticity" in df.columns:
            if i == 0:
                x_values = set(df["stochasticity"].unique())
            else:
                x_values = x_values.intersection(set(df["stochasticity"].unique()))
    x_values = sorted(x_values)
    if not x_values:
        logger.error("No stochasticity values found to plot.")
        return

    # Calculate figure size using publication standards
    fig_w, fig_h = figsize_from_full_width(width_frac=width_frac, aspect=aspect)
    # Create figure (3 rows: C/A/T; columns: C has 3, A/T have 2)
    fig, axes = plt.subplots(3, 3, figsize=(fig_w, fig_h), sharex=True, sharey=True, dpi=dpi)

    # Plot per subplot
    for i, level in enumerate(["C", "A", "T"]):
        for j, grp in enumerate(level_to_groups[level]):
            ax = axes[i, j]

            for sampler_key in ["esm_fm", "guided"]:
                df = sampler_to_df.get(sampler_key, None)
                if df is None or df.empty:
                    continue

                # Build mapping from stochasticity -> (acc, count)
                y_vals = []
                n_vals = []
                acc_col = f"{level}_{grp}_accuracy"
                cnt_col = f"{level}_{grp}_counts"
                # Group by stochasticity in case of duplicates (handled below per x)

                for x in x_values:
                    if x in df["stochasticity"].values:
                        # Use latest row for that x or aggregated
                        try:
                            # If groupby dict approach failed, fall back to filter
                            sub = df[df["stochasticity"] == x]
                            acc = sub[acc_col].mean()
                            cnt = (
                                sub[cnt_col].sum() if cnt_col in sub.columns else np.nan
                            )
                        except Exception:
                            acc = np.nan
                            cnt = np.nan
                    else:
                        acc = np.nan
                        cnt = np.nan
                    y_vals.append(acc)
                    n_vals.append(cnt)

                style = sampler_styles[sampler_key]
                ax.plot(
                    x_values,
                    np.array(y_vals) * 100.0,
                    color=style["color"],
                    linestyle=style["linestyle"],
                    marker="o",
                    markersize=markersize,
                    label=style["label"],
                )

                # Error bars
                for xv, acc, n in zip(x_values, y_vals, n_vals):
                    if (
                        (acc is not None)
                        and (not np.isnan(acc))
                        and (n is not None)
                        and (not np.isnan(n))
                        and (n > 0)
                    ):
                        se = np.sqrt((acc * (1 - acc)) / n)
                        ax.errorbar(
                            xv,
                            acc * 100.0,
                            yerr=se * 100.0,
                            fmt="none",
                            ecolor="black",
                            elinewidth=ERRORBAR_LINEWIDTH,
                            capsize=STANDARD_ERRORBAR_CAPSIZE,
                            capthick=ERRORBAR_LINEWIDTH,
                            zorder=3,
                        )

            # Aesthetics
            if j == 0:
                ax.set_ylabel("Accuracy (%)")
            if i == 2:
                ax.set_xlabel("Stochasticity")
            ax.set_title(f"CATH Level {level}, {group_display.get(grp, grp)}")
            ax.set_ylim(0, 105)
            ax.set_xticks(x_values)
            ax.grid(axis="y", linestyle=STANDARD_GRID_LINESTYLE, alpha=STANDARD_GRID_ALPHA, linewidth=STANDARD_GRID_LINEWIDTH)

    # Hide unused last column for A/T
    for i, level in enumerate(["C", "A", "T"]):
        if level in ["A", "T"]:
            axes[i, 2].axis("off")

    # Legend at bottom
    handles = []
    labels = []
    for key in ["esm_fm", "guided"]:
        if key in sampler_to_df and not sampler_to_df[key].empty:
            patch = plt.Line2D(
                [0],
                [0],
                color=sampler_styles[key]["color"],
                linestyle=sampler_styles[key]["linestyle"],
                marker="o",
            )
            handles.append(patch)
            labels.append(sampler_styles[key]["label"])

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.05),
        fancybox=True,
        shadow=False,
        ncol=len(handles),
        fontsize=18,
    )

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.12)

    if save_path is not None:
        save_pdf_png(fig, save_path, dpi_png=dpi)

    return fig


def make_figure_class_distribution(
    class_counts_json_path=None,
    width_frac=1.0,
    aspect=0.33,
    save_path=None,
    dpi=300,
    top_n_classes=None,
):
    """
    Create a 1x3 subplot figure showing class distribution for C, A, T levels.

    Args:
        class_counts_json_path: Path to JSON file with class distribution data
        width_frac: Fraction of full width for figure (default: 1.0)
        aspect: Height/width ratio (default: 0.33)
        save_path: Optional path to save the figure
        dpi: Resolution of the figure (for PNG output)
        top_n_classes: Number of top classes to show per level (None for all)

    Returns:
        matplotlib Figure object
    """
    if class_counts_json_path is None:
        class_counts_json_path = (
            base_dir / "data/fold_classifier/class_distribution_stats.json"
        )

    if save_path is None:
        save_path = base_dir / "figures" / "class_distribution.png"

    # Load class counts data
    try:
        with open(class_counts_json_path, "r") as f:
            class_counts = json.load(f)
    except Exception as e:
        logger.error(f"Failed to load class counts from {class_counts_json_path}: {e}")
        return None

    # Get training data for each level
    train_data = class_counts.get("train", {})

    # Set style for a professional look
    sns.set_style("white")

    # Calculate figure size using publication standards
    fig_w, fig_h = figsize_from_full_width(width_frac=width_frac, aspect=aspect)
    # Create figure with 1x3 subplots
    fig, axes = plt.subplots(1, 3, figsize=(fig_w, fig_h), dpi=dpi)

    # Define level-specific configurations
    level_configs = {
        "C": {
            "classes": ["1", "2", "3"],  # Only plot classes 1, 2, 3
            "class_labels": {"1": "Mainly α", "2": "Mainly β", "3": "Mixed α/β"},
            "title": "CATH Level C (Class)",
            "xlabel": "Structural Class",
        },
        "A": {
            "classes": None,  # Plot all classes, sorted by count
            "class_labels": None,  # Use original class names
            "title": "CATH Level A (Architecture)",
            "xlabel": "Architecture Classes (sorted by frequency)",
        },
        "T": {
            "classes": None,  # Plot all classes, sorted by count
            "class_labels": None,  # Use original class names
            "title": "CATH Level T (Topology)",
            "xlabel": "Topology Classes (sorted by frequency)",
        },
    }

    # Color palette
    colors = [
        "teal",
        "darkturquoise",
        "orange",
        "slateblue",
        "hotpink",
        "coral",
        "lightgreen",
        "purple",
    ]

    for i, level in enumerate(["C", "A", "T"]):
        ax = axes[i]
        config = level_configs[level]

        # Get data for this level
        level_data = train_data.get(level, {})
        if not level_data:
            logger.warning(f"No data found for level {level}")
            continue

        # Prepare data for plotting
        if config["classes"] is not None:
            # For level C, only use specified classes
            plot_data = {k: v for k, v in level_data.items() if k in config["classes"]}
        else:
            # For levels A and T, use all classes
            plot_data = level_data.copy()

        # Sort by count (descending)
        sorted_items = sorted(plot_data.items(), key=lambda x: x[1], reverse=True)

        # Limit to top N classes if specified
        if top_n_classes is not None:
            sorted_items = sorted_items[:top_n_classes]

        if not sorted_items:
            logger.warning(f"No data to plot for level {level}")
            continue

        # Extract class names and counts
        class_names = [item[0] for item in sorted_items]
        counts = [item[1] for item in sorted_items]

        # Apply custom labels if available
        if config["class_labels"] is not None:
            display_names = [
                config["class_labels"].get(name, name) for name in class_names
            ]
        else:
            display_names = class_names

        # Choose color scheme based on level
        if level == "C":
            # For level C, use different colors for each class
            bar_colors = [colors[i % len(colors)] for i in range(len(class_names))]
        else:
            # For levels A and T, use the same color (histogram-like)
            bar_colors = "teal"

        # Create bar plot
        bars = ax.bar(
            range(len(class_names)),
            counts,
            color=bar_colors,
            alpha=STANDARD_BAR_ALPHA,
            edgecolor="white",
            linewidth=STANDARD_BAR_EDGE_WIDTH,
        )

        # Customize x-axis
        ax.set_xticks(range(len(class_names)))
        if level == "C":
            # For level C, show class names
            ax.set_xticklabels(display_names, rotation=45, ha="right")
        else:
            # For levels A and T, don't show class names (too many)
            ax.set_xticklabels([])

        # Labels and title
        ax.set_title(config["title"])
        ax.set_xlabel(config["xlabel"])
        if i == 0:  # Only add y-label to leftmost subplot
            ax.set_ylabel("Number of Structures (log scale)")

        # Add value labels on top of bars (only for level C)
        if level == "C":
            for j, (bar, count) in enumerate(zip(bars, counts)):
                height = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    height + max(counts) * 0.01,  # Small offset above bar
                    f"{count:,}",  # Format with commas
                    ha="center",
                    va="bottom",
                    fontsize=12,
                    fontweight="bold",
                )

        # Grid for readability
        ax.grid(axis="y", linestyle=STANDARD_GRID_LINESTYLE, alpha=STANDARD_GRID_ALPHA, linewidth=STANDARD_GRID_LINEWIDTH)

        # Set log scale for y-axis
        ax.set_yscale("log")

        # Set y-axis limits for log scale
        if counts:
            ax.set_ylim(bottom=0.5, top=max(counts) * 2)

    # Adjust layout to prevent label overlap
    plt.tight_layout()

    # Save figure
    if save_path:
        save_pdf_png(fig, save_path, dpi_png=dpi)
        logger.info(f"Class distribution figure saved to {save_path}")

    return fig


def make_figure_success_by_class_frequency(
    level: str,
    class_counts_json_path: str = None,
    width_frac: float = 1.0,
    aspect: float = 0.22,
    save_path: str = None,
    dpi: int = 300,
    top_n_classes: int = None,
    compute_designability: bool = False,
    log_coloring: bool = True,
):
    """
    Create a bar plot showing class frequency vs success rate for a single experiment.

    Bars are colored by success (darker = higher), background & zero-success bars are white.

    - If log_coloring=False: colorbar is linear (0..100), ticks at [0,1,10,100]
    - If log_coloring=True: colorbar is log10 (1..100), ticks at [0,1,10,100],
      so that 10 is halfway between 1 and 100.
    """
    from matplotlib.colors import Normalize, LogNorm, LinearSegmentedColormap
    from matplotlib.cm import ScalarMappable

    # Example experiment configuration
    if level == "A":
        experiment = {
            "name": "guided",
            "sampler": "guided",
            "parent_dir": "guided",
            "run_dir": ["generation_20250912_145852"],
            "dir_name": "dt_0.005-x1_temp_0.3-guide_temp_0.01-stochasticity_20",
            "sample_count_by_level": None,
            "best_of_n_count_by_level": None,
        }
    elif level == "T":
        experiment = {
            "name": "guided",
            "sampler": "guided",
            "parent_dir": "guided",
            "run_dir": ["generation_20250914_125103"],
            "dir_name": "dt_0.005-x1_temp_0.3-guide_temp_0.01-stochasticity_20",
            "sample_count_by_level": None,
            "best_of_n_count_by_level": None,
        }

    if class_counts_json_path is None:
        class_counts_json_path = (
            base_dir / "data/fold_classifier/class_distribution_stats.json"
        )
    if save_path is None:
        save_path = base_dir / "figures" / f"success_by_class_frequency_{level}.png"

    # Load class counts
    try:
        with open(class_counts_json_path, "r") as f:
            class_counts = json.load(f)
    except Exception as e:
        logger.error(f"Failed to load class counts from {class_counts_json_path}: {e}")
        return None

    train_data = class_counts.get("train", {}).get(level, {})
    if not train_data:
        logger.error(f"No training data found for level {level}")
        return None

    # Determine parent dir
    if experiment.get("parent_dir") == "baselines":
        parent_path = base_dir / "outputs" / "generated" / "baselines"
    else:
        parent_path = base_dir / "outputs" / "generated"

    # Metrics with per-class columns
    logger.info(f"Processing per-class data for {experiment['name']}...")
    results = process_generation_metrics(
        sampler_name=experiment["sampler"],
        output_parent_dir=parent_path,
        experiment_names=experiment["run_dir"],
        dir_names=[experiment["dir_name"]],
        sample_count_by_level=experiment.get("sample_count_by_level", None),
        best_of_n_count_by_level=experiment.get("best_of_n_count_by_level", None),
        per_class=True,
        compute_designability=compute_designability,
    )
    if results.empty:
        logger.error(f"No per-class data found for {experiment['name']}")
        return None

    # Extract per-class data
    level_data = []
    for cath_code in train_data.keys():
        acc_col = f"per_class.{level}.{cath_code}.accuracy"
        count_col = f"per_class.{level}.{cath_code}.counts"
        if acc_col in results.columns and count_col in results.columns:
            row = results.iloc[0]
            metric_val = row.get(acc_col, np.nan)
            train_freq = train_data.get(cath_code, 0)
            combined_success = np.nan
            if compute_designability:
                comb_col = f"per_class.{level}.{cath_code}.combined_success"
                if comb_col in results.columns:
                    combined_success = row.get(comb_col, np.nan)
            level_data.append(
                {
                    "cath_code": cath_code,
                    "metric": combined_success if compute_designability else metric_val,
                    "train_freq": train_freq,
                }
            )

    if not level_data:
        logger.error(f"No per-class data found for level {level}")
        return None

    df = pd.DataFrame(level_data).sort_values("train_freq", ascending=False)
    if top_n_classes is not None:
        df = df.head(top_n_classes)

    # Style
    sns.set_style("white")
    # Calculate figure size using publication standards
    fig_w, fig_h = figsize_from_full_width(width_frac=width_frac, aspect=aspect)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi)
    ax.set_facecolor("white")

    # Metric label
    label = "Success (%)"

    vals = df["metric"].to_numpy(dtype=float)
    if np.all(np.isnan(vals)):
        vals = np.zeros_like(vals)

    # Convert fractions [0,1] to percent
    if np.nanmax(vals) <= 1.0:
        vals_pct = vals * 100.0
    else:
        vals_pct = vals

    # Palette: simple white → dark blue
    cmap = LinearSegmentedColormap.from_list(
        "white_to_darkblue", ["#ffffff", "#0d47a1"], N=256
    )

    # Decide normalization
    if log_coloring:
        # Bars & colorbar both log10. Handle zeros separately (pure white).
        norm = LogNorm(vmin=1, vmax=100)
    else:
        norm = Normalize(vmin=0, vmax=100)

    # Bar colors
    colors = []
    for v in vals_pct:
        if np.isnan(v) or v <= 0:
            colors.append("#ffffff")  # zero/NaN → white
        else:
            colors.append(cmap(norm(v)))

    # Bar plot
    if level == "A":
        width = 0.8
    elif level == "T":
        width = 3.5
    ax.bar(
        range(len(df)),
        df["train_freq"].values,
        width=width,
        color=colors,
        alpha=STANDARD_BAR_ALPHA_OVERLAY,
        edgecolor="#ffffff",
        linewidth=STANDARD_BAR_EDGE_WIDTH,
    )

    # Cosmetics
    ax.set_xticks([])
    ax.set_xlabel(f"CATH Level {level} Classes")
    ax.set_ylabel("Occurrence in PDB")
    ax.set_title(f"ProteinGuide Success Rate Per Class — Level {level}")
    ax.set_yscale("log")
    ax.grid(axis="y", linestyle=STANDARD_GRID_LINESTYLE, alpha=STANDARD_GRID_ALPHA, linewidth=STANDARD_GRID_LINEWIDTH)

    # Colorbar
    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax)
    cbar.set_label(label, rotation=270, labelpad=20)

    if log_coloring:
        # Log10 scale — ticks placed evenly in log space
        cbar.set_ticks([1, 10, 100])
        cbar.set_ticklabels(["0", "10", "100"])
    else:
        # Linear scale — ticks in original values
        cbar.set_ticks([0, 1, 10, 100])
        cbar.set_ticklabels(["0", "1", "10", "100"])

    plt.tight_layout()

    if save_path:
        save_pdf_png(fig, save_path, dpi_png=dpi)
        logger.info(f"Success by class frequency figure saved to {save_path}")

    return fig


def make_figure_sft_hyperparams():
    """
    Make a figure showing results of FT (LoRA) models with different ranks.
    """
    experiments = [
        {
            "name": "unguided",
            "sampler": "esm_default",
            "parent_dir": "baselines",
            "run_dir": ["generation_20250912_145606"],
            "dir_name": "x1_temp_0.7",
            "sample_count_by_level": {"A": 100, "T": 100},
            "best_of_n_count_by_level": None,
        },
        {
            "name": "sft",
            "sampler": "esm_sft",
            "parent_dir": "baselines",
            "run_dir": ["generation_20251011_092841"],
            "dir_name": "esm_sft_x1_temp_0.7",
            "sample_count_by_level": {"C": 100, "A": 100, "T": 100},
            "best_of_n_count_by_level": None,
        },
        {
            "name": "sft_x1_temp_0.3",
            "sampler": "esm_sft",
            "parent_dir": "baselines",
            "run_dir": ["generation_20251014_195709"],
            "dir_name": "esm_sft_x1_temp_0.3",
            "sample_count_by_level": {"C": 100, "A": 100, "T": 100},
            "best_of_n_count_by_level": None,
        },
        {
            "name": "guided",
            "sampler": "guided",
            "parent_dir": "guided",
            "run_dir": ["generation_20250912_145852"],
            "dir_name": "dt_0.005-x1_temp_0.3-guide_temp_0.01-stochasticity_20",
            "sample_count_by_level": None,
            "best_of_n_count_by_level": None,
        },
    ]
    sampler_display_names = {
        "unguided": "Unguided",
        "sft": "FT (LoRA), x1_temp_0.7",
        "sft_x1_temp_0.3": "FT (LoRA), x1_temp_0.3",
        "guided": "ProteinGuided",
    }
    make_figure_cath_metrics(
        experiments=experiments,
        levels=["A", "T"],
        width_frac=1.0,
        aspect=0.71,
        sampler_display_names=sampler_display_names,
        palette=["teal", "darkturquoise", "orange", "hotpink"],
        save_path=base_dir / "figures" / "cath_metrics_full_sft_x1_temps.png",
    )


def main():
    """
    Main function to create and save figures.
    """
    make_figure_cath_metrics(
        levels=["A", "T"],
        width_frac=0.6,
        aspect=0.6,
        save_path=base_dir / "figures" / "cath_metrics_full.png",
    )
    for group in ["common", "random"]:
        make_figure_cath_metrics_per_class(
            plot_aggregate=True,
            width_frac=0.8,
            aspect=0.44,
            group=group,
            save_path=base_dir / "figures" / f"cath_metrics_per_class_{group}.png",
        )
    # make_figure_diversity(levels=["A", "T"], min_samples=5)


    logger.info("All figures created successfully!")


if __name__ == "__main__":
    main()
