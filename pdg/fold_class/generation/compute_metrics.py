#!/usr/bin/env python3
"""
Simple script to compute generation metrics and save results as CSV.
Edit the variables in the main() function to test different configurations.
"""

import pandas as pd
from pathlib import Path
from loguru import logger

from pdg.fold_class.generation.metrics import process_generation_metrics
from pdg.fold_class.utils.globals import base_dir


def main():
    """
    Compute metrics for generation experiments.
    Edit the variables below to test different configurations.
    """

    # ========== EDIT THESE VARIABLES ==========
    # Experiment configuration
    sampler_name = "guided"  # or "esm_cond_annot"
    experiment_names = [
        "generation_20250520_012531"
    ]  # List of experiment directories: generation_20250830_095519
    dir_names = [
        "dt_0.005-x1_temp_0.3-guide_temp_0.01-stochasticity_20"
    ]  # List of sampling config directories: x1_temp_0.7
    output_parent_dir = base_dir / "outputs" / "generated"

    # Metrics configuration
    fold_classifier_type = "token"  # "token" or "graph"
    compute_designability = False
    per_class = True
    # Best-of-N configuration (set to None for standard metrics)
    best_of_n_fraction = None  # e.g., 0.5 for top 50%, 0.25 for top 25%, None for all

    # Output configuration
    output_csv_name = "metrics_results.csv"  # Name of output CSV file

    # ==========================================

    logger.info("=" * 60)
    logger.info("COMPUTING GENERATION METRICS")
    logger.info("=" * 60)

    # Print configuration
    logger.info(f"Sampler: {sampler_name}")
    logger.info(f"Experiments: {experiment_names}")
    logger.info(f"Directories: {dir_names}")
    logger.info(f"Fold classifier: {fold_classifier_type}")
    logger.info(f"Compute designability: {compute_designability}")
    if best_of_n_fraction is not None:
        logger.info(
            f"Best-of-N fraction: {best_of_n_fraction} (top {best_of_n_fraction*100:.0f}%)"
        )
    else:
        logger.info("Best-of-N: Disabled (using all samples)")
    logger.info("")

    try:
        # Compute metrics
        results_df = process_generation_metrics(
            sampler_name=sampler_name,
            output_parent_dir=output_parent_dir,
            experiment_names=experiment_names,
            dir_names=dir_names,
            fold_classifier_type=fold_classifier_type,
            compute_designability=compute_designability,
            best_of_n_fraction=best_of_n_fraction,
            per_class=per_class,
        )

        # Save results to CSV
        output_path = Path(__file__).parent / output_csv_name
        results_df.to_csv(output_path, index=False)
        logger.info(f"Results saved to: {output_path}")

        # Print key metrics
        logger.info("\n" + "=" * 60)
        logger.info("RESULTS SUMMARY")
        logger.info("=" * 60)

        # Print available columns
        logger.info(f"Available metrics: {list(results_df.columns)}")
        logger.info("")

        # Print key metrics if available
        key_metrics = [
            col
            for col in results_df.columns
            if any(
                keyword in col.lower()
                for keyword in ["accuracy", "designability", "success"]
            )
        ]

        if key_metrics:
            logger.info("Key metrics:")
            for col in key_metrics:
                if not results_df[col].isna().all():
                    values = results_df[col].dropna()
                    if len(values) > 0:
                        logger.info(f"  {col}: {values.iloc[0]:.3f}")

        logger.info(f"\nResults successfully saved to {output_path}")

    except Exception as e:
        logger.error(f"Error computing metrics: {e}")
        logger.error("Please check your configuration and try again.")
        raise


def quick_test_best_of_n():
    """
    Quick test function to compare standard vs best-of-N metrics.
    Uncomment the call to this function in __main__ to run.
    """

    logger.info("=" * 60)
    logger.info("QUICK BEST-OF-N COMPARISON TEST")
    logger.info("=" * 60)

    config = {
        "sampler_name": "esm_default",
        "experiment_names": ["generation_20250520_012118"],
        "dir_names": ["x1_temp_0.7"],
        "fold_classifier_type": "token",
        "compute_designability": False,  # Faster for testing
    }

    # Test standard metrics
    logger.info("Computing standard metrics (all samples)...")
    standard_results = process_generation_metrics(**config, best_of_n_fraction=None)

    # Test best-of-50% metrics
    logger.info("Computing best-of-50% metrics...")
    best50_results = process_generation_metrics(**config, best_of_n_fraction=0.5)

    # Compare results
    logger.info("\nComparison:")
    accuracy_cols = [
        col for col in standard_results.columns if "accuracy" in col.lower()
    ]

    for col in accuracy_cols:
        if col in standard_results.columns and col in best50_results.columns:
            std_val = (
                standard_results[col].iloc[0]
                if not standard_results[col].isna().all()
                else None
            )
            best_val = (
                best50_results[col].iloc[0]
                if not best50_results[col].isna().all()
                else None
            )

            if std_val is not None and best_val is not None:
                improvement = best_val - std_val
                logger.info(f"{col}:")
                logger.info(f"  Standard: {std_val:.3f}")
                logger.info(f"  Best-50%: {best_val:.3f}")
                logger.info(f"  Improvement: +{improvement:.3f}")


if __name__ == "__main__":
    main()

    # Uncomment to run the quick comparison test
    # quick_test_best_of_n()
