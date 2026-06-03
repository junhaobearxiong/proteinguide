import json
import os
import re
import numpy as np
from itertools import combinations
from loguru import logger
from pathlib import Path
import subprocess
from tqdm import tqdm
import pickle

from pdg.fold_class.utils import base_dir, data_dir


def parse_pdb_filename(filename, cath_code_frequency_groups):
    """
    Parse PDB filename to extract CATH classification and length.

    Examples:
    - cath_1_10_287-len_150-sample_28.pdb (C=1, A=10, T=287, length=150)
    - cath_2-len_100-sample_37.pdb (C=2, length=100)
    - cath_3_60-len_250-sample_26.pdb (C=3, A=60, length=250)
    """
    # Extract CATH classification
    cath_part = filename.split("-")[0]
    if cath_part.startswith("cath_"):
        cath_code_str = cath_part[5:].split("_")  # Remove 'cath_' prefix
        if len(cath_code_str) == 3:
            level = "T"
        elif len(cath_code_str) == 2:
            level = "A"
        elif len(cath_code_str) == 1:
            level = "C"
        else:
            raise ValueError(f"cath_code_str={cath_code_str}")

    cath_code = ".".join(cath_code_str)
    # Check which frequency group the file is in
    assigned_group = False
    for group, codes in cath_code_frequency_groups[level].items():
        if cath_code in codes:
            assigned_group = True
            break
    if not assigned_group:
        raise ValueError(f"cath_code={cath_code} don't have frequency group")

    # Extract length
    length_match = re.search(r"len_(\d+)", filename)
    length = int(length_match.group(1)) if length_match else None

    return {
        "level": level,
        "group": group,
        "length": length,
        "cath_code": cath_code,
        "filename": filename,
    }


def compute_tm_score(pdb1_path, pdb2_path):
    """
    Calculate TM score between two PDB structures using TMalign.

    Args:
        pdb1_path: Path to first PDB file
        pdb2_path: Path to second PDB file

    Returns:
        Float: TM-score or None if calculation failed
    """
    tm_align_path = str(
        base_dir / "tm_score" / "TMalign"
    )  # Create the full path to the executable

    cmd = [
        tm_align_path,
        pdb1_path,
        pdb2_path,
    ]  # The first element should be the path to the executable

    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    # Parse the output to get the TM-score
    for line in result.stdout.split("\n"):
        if "TM-score=" in line:
            # Extract the first TM-score (normalized by length of first protein)
            tm_score = float(line.split("TM-score=")[1].strip().split()[0])
            return tm_score
    return None


def compute_pairwise_tm_scores(pdb_files, pdb_dir):
    """
    Compute pairwise TM scores for a list of PDB files.

    Args:
        pdb_files: List of PDB filenames
        pdb_dir: Directory containing PDB files

    Returns:
        List of TM scores
    """
    if len(pdb_files) < 2:
        return []

    tm_scores = []
    for pdb1, pdb2 in tqdm(
        list(combinations(pdb_files, 2)),
        desc=f"Computing pairwise TM over {len(pdb_files)} files",
    ):
        pdb1_path = os.path.join(pdb_dir, pdb1)
        pdb2_path = os.path.join(pdb_dir, pdb2)

        # Skip if files don't exist
        if not (os.path.exists(pdb1_path) and os.path.exists(pdb2_path)):
            continue

        try:
            tm_score = compute_tm_score(pdb1_path, pdb2_path)
            tm_scores.append(tm_score)
        except Exception as e:
            logger.error(f"Error calculating TM-score between {pdb1} and {pdb2}: {e}")
            raise ValueError

    return tm_scores


def calculate_diversity_metrics_stratified_by_lengths(
    output_dir: str, designability_threshold: float = 2.0, levels: list[str] = ["C"]
):
    """
    Calculate diversity metrics for each CATH level, stratified by class and then by length
    within each class

    Args:
        output_dir: Directory containing the sampling results
        designability_threshold: Maximum scRMSD for a structure to be considered designable
        levels: CATH levels to analyze

    Returns:
        dict: Diversity metrics for each (level, class, length) combination
    """
    cath_code_frequency_groups_fpath = data_dir / "cath_code_frequency_groups.pkl"
    with open(cath_code_frequency_groups_fpath, "rb") as f:
        cath_code_frequency_groups = pickle.load(f)

    # Construct paths based on output_dir
    output_dir = Path(output_dir)
    designability_path = output_dir / "designability.json"
    reclass_path = output_dir / "reclassification_results.json"
    pdb_dir = output_dir / "pdb_files"

    # Check if paths exist
    if not designability_path.exists():
        logger.error(f"Designability file not found: {designability_path}")
        return
    if not pdb_dir.exists() or not pdb_dir.is_dir():
        logger.error(f"PDB directory not found: {pdb_dir}")
        return
    if not reclass_path.exists():
        logger.error(f"Reclassification file not found: {reclass_path}")
        return

    logger.info(f"Loading designability data from {designability_path}")
    # Load designability data
    with open(designability_path, "r") as f:
        designability = json.load(f)

    logger.info(f"Loading reclassifcation data from {reclass_path}")
    # Load reclassification data
    with open(reclass_path, "r") as f:
        reclass_correct = json.load(f)

    # Find structures that are both classified correctly and designable
    designable_pdbs = [
        pdb for pdb, score in designability.items() if score < designability_threshold
    ]
    logger.info(f"Found {len(designable_pdbs)} designable structures")
    reclass_pdbs = [pdb for pdb, result in reclass_correct.items() if result["correct"]]
    logger.info(f"Found {len(reclass_pdbs)} reclassified correct structures")
    correct_pdbs = set(designable_pdbs).intersection(set(reclass_pdbs))
    logger.info(
        f"{len(correct_pdbs)} structures are reclassified correctly and designable"
    )

    if not correct_pdbs:
        logger.warning("No structures are reclassified correctly and designable")
        return {}

    # Parse PDB filenames
    parsed_pdbs = [
        parse_pdb_filename(pdb, cath_code_frequency_groups=cath_code_frequency_groups)
        for pdb in correct_pdbs
    ]

    # Initialize metrics dictionary
    metrics = {level: {} for level in levels}

    for level in levels:
        logger.info(f"Processing level: {level}")

        # Group PDbs by class and length within this level
        class_length_groups = {}

        for pdb_info in parsed_pdbs:
            # Skip if not at this level
            if level != pdb_info["level"]:
                continue

            # Extract class and length from the file name
            class_id = pdb_info["cath_code"]
            length = pdb_info["length"]
            if length is None:
                continue
            # Create the key as a tuple (class_id, length)
            key = (class_id, length)
            if key not in class_length_groups:
                class_length_groups[key] = []
            class_length_groups[key].append(pdb_info["filename"])

        # Now calculate TM scores for each (class, length) combination
        for (class_id, length), pdbs in class_length_groups.items():
            num_structures = len(pdbs)

            # Skip if too few structures for comparison
            if num_structures < 2:
                logger.info(
                    f"Skipping {level}, class={class_id}, length={length} (only {num_structures} structures)"
                )
                continue

            logger.info(
                f"Computing pairwise TM for {level}, class={class_id}, length={length}, {num_structures} structures"
            )

            tm_scores = compute_pairwise_tm_scores(pdbs, pdb_dir)

            if tm_scores:
                avg_tm_score = np.mean(tm_scores)
                std_tm_score = np.std(tm_scores)

                # Store metrics for this combination
                if class_id not in metrics[level]:
                    metrics[level][class_id] = {}

                metrics[level][class_id][length] = {
                    "mean_tm": float(
                        avg_tm_score
                    ),  # Convert numpy types to native Python types for JSON
                    "std_tm": float(std_tm_score),
                    "num_structures": num_structures,
                }

                logger.info(
                    f"{level}, class={class_id}, length={length}: "
                    f"mean_tm={avg_tm_score:.4f}, std_tm={std_tm_score:.4f}, "
                    f"num_structures={num_structures}"
                )

    # Save diversity metrics
    metrics_path = output_dir / "diversity_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    # Print summary
    logger.info("\nDiversity Metrics Summary:")
    for level in levels:
        if level in metrics:
            classes = list(metrics[level].keys())
            total_combinations = sum(
                len(metrics[level][class_id]) for class_id in classes
            )
            logger.info(
                f"Level {level}: {len(classes)} classes, {total_combinations} class-length combinations"
            )

            # For each class in this level
            for class_id in classes:
                total_structures = sum(
                    metrics[level][class_id][length]["num_structures"]
                    for length in metrics[level][class_id]
                )
                lengths = len(metrics[level][class_id])
                logger.info(
                    f"  Class {class_id}: {lengths} length groups, {total_structures} total structures"
                )

    logger.info(f"\nDetailed results saved to {metrics_path}")
    return metrics


def main():
    """Main function."""
    import argparse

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
    args = parser.parse_args()

    for output_dir in args.output_dirs:
        output_dir = Path(output_dir)
        calculate_diversity_metrics_stratified_by_lengths(
            output_dir=output_dir, levels=["A", "T"]
        )


if __name__ == "__main__":
    main()
