#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Script to compute designability metrics (scRMSD) for protein structures
with incremental processing and progress tracking
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional
from tqdm import tqdm
from loguru import logger
import torch.multiprocessing as mp

from pdg.fold_class.generation.metrics import compute_fold_class_generation_metrics


def setup_proteina_environment():
    """Set up environment for using proteina code."""
    import sys
    from pdg.fold_class.utils.globals import base_dir_proteina

    # Path to the proteina repository
    proteina_repo_path = Path(base_dir_proteina)

    # Add to Python path
    if str(proteina_repo_path) not in sys.path:
        sys.path.append(str(proteina_repo_path))

    # Set Python executable environment variable
    os.environ["PYTHON_EXEC"] = sys.executable

    # Link ProteinMPNN into current directory if needed
    proteinmpnn_path = proteina_repo_path / "ProteinMPNN"
    if not Path("./ProteinMPNN").exists() and proteinmpnn_path.exists():
        try:
            os.symlink(proteinmpnn_path, "./ProteinMPNN")
            logger.info(f"Created symbolic link to ProteinMPNN at {proteinmpnn_path}")
        except Exception as e:
            logger.error(f"Failed to create symbolic link: {e}")
            logger.info("You may need to manually link ProteinMPNN directory")


def load_existing_results(output_file: Path) -> Dict[str, float]:
    """
    Load existing results from a JSON file if it exists.

    Args:
        output_file: Path to the JSON file

    Returns:
        Dictionary of existing results or empty dict if file doesn't exist
    """
    if output_file.exists():
        try:
            with open(output_file, "r") as f:
                existing_results = json.load(f)
            logger.info(
                f"Loaded {len(existing_results)} existing results from {output_file}"
            )
            return existing_results
        except Exception as e:
            logger.error(f"Error loading existing results: {str(e)}")
    return {}


def save_results(results: Dict[str, float], output_file: Path):
    """
    Save results to a JSON file.

    Args:
        results: Dictionary of results
        output_file: Path to the JSON file
    """
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Results saved to {output_file}")


def compute_designability(
    pdb_files: List[str],
    tmp_dir: str,
    existing_results: Dict[str, float] = None,
    log_interval: int = 100,
):
    """
    Compute scRMSD values for a list of PDB files.

    Args:
        pdb_files: List of paths to PDB files
        tmp_dir: Directory for temporary files
        existing_results: Dictionary of existing results to avoid recomputation
        log_interval: Interval for saving intermediate results

    Returns:
        Dictionary mapping PDB file names to scRMSD values
    """
    # Ensure the proteina environment is set up
    setup_proteina_environment()

    # Import scRMSD after environment setup
    from proteinfoundation.metrics.designability import scRMSD

    # Create temporary directory
    tmp_path = Path(tmp_dir)
    tmp_path.mkdir(parents=True, exist_ok=True)

    # Results dictionary - start with existing results if provided
    results = existing_results or {}

    # Filter out already processed files
    if existing_results:
        already_processed = set(existing_results.keys())
        pdb_files_filtered = [
            pdb_file
            for pdb_file in pdb_files
            if Path(pdb_file).name not in already_processed
        ]
        logger.info(
            f"Skipping {len(pdb_files) - len(pdb_files_filtered)} already processed files"
        )
        pdb_files = pdb_files_filtered

    # Track progress statistics
    total_files = len(pdb_files)
    processed_count = 0
    error_count = 0

    # Process each PDB file
    for i, pdb_file in enumerate(tqdm(pdb_files, desc="Computing scRMSD")):
        try:
            # Compute self-consistency RMSD
            rmsd_value = scRMSD(
                pdb_file_path=str(pdb_file),
                tmp_path=str(tmp_path),
                num_seq_per_target=8,  # Number of sequences to generate per structure
                pmpnn_sampling_temp=0.1,  # ProteinMPNN sampling temperature
                ret_min=True,  # Return the minimum RMSD across all generated sequences
            )

            # Store the result, using the file name as key
            file_name = Path(pdb_file).name
            results[file_name] = float(rmsd_value)
            processed_count += 1
            logger.info(f"scRMSD for {file_name}: {rmsd_value:.3f}")

            # Log progress at specified intervals
            if (i + 1) % log_interval == 0 or i == len(pdb_files) - 1:
                logger.info(f"Progress: {i + 1}/{total_files} files processed")
                logger.info(
                    f"Last processed: {file_name} with scRMSD: {rmsd_value:.3f}Å"
                )

                # Calculate statistics for processed batch
                batch_rmsd_values = [
                    v
                    for k, v in results.items()
                    if k == file_name
                    or (
                        i >= log_interval and k == Path(pdb_files[i - j]).name
                        for j in range(1, min(log_interval, i + 1))
                    )
                ]
                if batch_rmsd_values:
                    avg_batch_rmsd = sum(batch_rmsd_values) / len(batch_rmsd_values)
                    logger.info(f"Batch average scRMSD: {avg_batch_rmsd:.3f}Å")

                # Return intermediate results for potential saving
                yield results.copy(), False

        except Exception as e:
            logger.error(f"Error computing scRMSD for {pdb_file}: {str(e)}")
            error_count += 1

            # Log more frequently if errors are occurring
            if error_count > 0 and error_count % 5 == 0:
                logger.warning(f"Encountered {error_count} errors so far")
                yield results.copy(), False

    # Final statistics
    success_rate = processed_count / total_files * 100 if total_files > 0 else 0
    logger.info(
        f"Processing complete: {processed_count}/{total_files} files successfully processed ({success_rate:.1f}%)"
    )
    logger.info(f"Errors encountered: {error_count}")

    # Return final results
    yield results, True


def main():
    """Main function."""
    # Set multiprocessing method
    mp.set_start_method("spawn", force=True)

    # Parse arguments
    parser = argparse.ArgumentParser(
        description="Compute designability metrics for protein structures"
    )
    parser.add_argument(
        "--output_dirs",
        type=str,
        nargs="+",
        help="Directories containing PDB files and for output",
    )
    parser.add_argument(
        "--tmp_dir",
        type=str,
        default=None,
        help="Directory for temporary files (default: output_dir/tmp)",
    )
    parser.add_argument(
        "--log_interval",
        type=int,
        default=10,
        help="Interval for logging progress and saving intermediate results (default: 10)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume computation from previous run",
    )
    parser.add_argument(
        "--subset_to_reclass_correct_samples",
        action="store_true",
        help="Only compute designability on samples that are reclassified correctly",
    )
    args = parser.parse_args()

    # Setup paths
    for output_dir in args.output_dirs:
        output_dir = Path(output_dir)
        pdb_dir = output_dir / "pdb_files"
        tmp_dir = Path(args.tmp_dir) if args.tmp_dir else output_dir / "tmp"
        output_file = output_dir / "designability.json"
        intermediate_file = output_dir / "designability_intermediate.json"

        # Configure logger
        log_file = output_dir / "designability.log"
        logger.add(log_file, rotation="10 MB")

        # Find all PDB files
        pdb_files = list(pdb_dir.glob("*.pdb"))
        if not pdb_files:
            logger.error(f"No PDB files found in {pdb_dir}")
            return
        logger.info(f"Found {len(pdb_files)} PDB files in {pdb_dir}")

        if args.subset_to_reclass_correct_samples:
            reclass_file = output_dir / "reclassification_results.json"
            if not reclass_file.exists():
                logger.info(
                    "subset_to_reclass_correct_samples=True, but reclassification_results do not exist"
                )
                logger.info("Computing reclassification metrics")
                # Compute the reclassification metrics if it doesn't already exist
                compute_fold_class_generation_metrics(
                    output_dir=output_dir,
                    fold_classifier_type="token",
                    metrics=["reclassification"],
                )
            with open(reclass_file, "r") as f:
                reclass_results = json.load(f)
            pdb_files_reclass_correct = []
            for pdb_file, result in reclass_results.items():
                if result["correct"]:
                    pdb_files_reclass_correct.append(pdb_dir / pdb_file)
            logger.info(
                f"Only compute designability on {len(pdb_files_reclass_correct)} PDB files that are reclassified correctly"
            )
            pdb_files = pdb_files_reclass_correct

        logger.info("Starting designability computation")
        logger.info(f"Output directory: {output_dir}")
        logger.info(f"PDB directory: {pdb_dir}")
        logger.info(f"Temporary directory: {tmp_dir}")
        logger.info(f"Log interval: {args.log_interval}")

        # Load existing results if resuming
        existing_results = {}
        if args.resume and intermediate_file.exists():
            existing_results = load_existing_results(intermediate_file)

        # Compute designability metrics with progress monitoring
        final_results = None
        for results, is_final in compute_designability(
            pdb_files=pdb_files,
            tmp_dir=tmp_dir,
            existing_results=existing_results,
            log_interval=args.log_interval,
        ):
            # Save intermediate results
            if not is_final:
                # Create a backup file to avoid data loss in case of interruption
                save_results(results, intermediate_file)
            else:
                final_results = results

        # Ensure we have results to save
        if final_results is None and results:
            final_results = results

        # Save final results
        if final_results:
            save_results(final_results, output_file)

            # Remove intermediate file if it exists
            intermediate_file = output_dir / "designability_intermediate.json"
            if intermediate_file.exists():
                os.remove(intermediate_file)
                logger.info("Removed intermediate results file")

            # Print summary statistics
            avg_rmsd = sum(final_results.values()) / len(final_results)
            designable_count = sum(1 for v in final_results.values() if v <= 2.0)
            designable_percent = designable_count / len(final_results) * 100

            logger.info(f"Summary statistics:")
            logger.info(f"  Average scRMSD: {avg_rmsd:.3f}Å")
            logger.info(
                f"  Designable structures (scRMSD ≤ 2.0Å): {designable_count}/{len(final_results)} ({designable_percent:.1f}%)"
            )


if __name__ == "__main__":
    main()
