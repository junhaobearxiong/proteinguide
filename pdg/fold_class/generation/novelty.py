import argparse
import json
import os
from pathlib import Path
import pickle
import subprocess
from typing import Dict, List, Optional

import numpy as np
from loguru import logger
from tqdm import tqdm

from pdg.fold_class.utils import data_dir
from pdg.fold_class.generation.diversity import parse_pdb_filename


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _run_foldseek(
    pdb_path: Path,
    db_path: Path,
    out_path: Path,
    tmp_dir: Path,
    foldseek_bin: str = "foldseek",
    overwrite: bool = False,
) -> None:
    if out_path.exists() and not overwrite:
        return

    _ensure_dir(tmp_dir)
    _ensure_dir(out_path.parent)

    cmd = [
        foldseek_bin,
        "easy-search",
        str(pdb_path),
        str(db_path),
        str(out_path),
        str(tmp_dir),
        "--alignment-type",
        "1",
        "--exhaustive-search",
        "--tmscore-threshold",
        "0.0",
        "--max-seqs",
        "10000000000",
        "--format-output",
        "query,target,alntmscore,lddt",
    ]

    logger.debug(f"Running Foldseek: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def _parse_foldseek_max_alntmscore(tsv_path: Path) -> Optional[float]:
    if not tsv_path.exists() or tsv_path.stat().st_size == 0:
        return None
    max_score: Optional[float] = None
    with tsv_path.open("r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            try:
                score = float(parts[2])
            except ValueError:
                continue
            if (max_score is None) or (score > max_score):
                max_score = score
    return max_score


def calculate_novelty_metrics(
    output_dir: str,
    db_path: str = "/data/foldseek/pdb",
    tmp_dir: str = "/data/foldseek/tmp",
    designability_threshold: float = 2.0,
    levels: List[str] = ["A", "T"],
    foldseek_bin: str = "foldseek",
    overwrite: bool = False,
) -> Dict:
    output_dir_path = Path(output_dir)
    designability_path = output_dir_path / "designability.json"
    reclass_path = output_dir_path / "reclassification_results.json"
    pdb_dir = output_dir_path / "pdb_files"
    foldseek_results_dir = output_dir_path / "foldseek_results"

    for p in [designability_path, reclass_path, pdb_dir]:
        if not p.exists():
            logger.error(f"Required path not found: {p}")
            return {}

    logger.info(f"Loading designability data from {designability_path}")
    with designability_path.open("r") as f:
        designability = json.load(f)

    logger.info(f"Loading reclassification data from {reclass_path}")
    with reclass_path.open("r") as f:
        reclass_correct = json.load(f)

    # Filter designable and correctly reclassified PDBs
    designable_pdbs = {
        pdb for pdb, score in designability.items() if score < designability_threshold
    }
    reclass_pdbs = {
        pdb for pdb, result in reclass_correct.items() if result.get("correct")
    }
    selected_pdbs = sorted(list(designable_pdbs.intersection(reclass_pdbs)))

    logger.info(
        f"Selected {len(selected_pdbs)} structures that are designable and reclassified correctly"
    )
    if not selected_pdbs:
        logger.warning("No eligible structures found. Writing empty metrics.")
        metrics_path = output_dir_path / "novelty_metrics.json"
        with metrics_path.open("w") as f:
            json.dump({}, f, indent=2)
        return {}

    # Load CATH frequency groups for filename parsing
    cath_code_frequency_groups_fpath = data_dir / "cath_code_frequency_groups.pkl"
    with cath_code_frequency_groups_fpath.open("rb") as f:
        cath_code_frequency_groups = pickle.load(f)

    # Collect per-sample novelty and group mapping
    per_sample_novelty: Dict[str, float] = {}
    parsed_info = {}

    db_path_obj = Path(db_path)
    tmp_dir_obj = Path(tmp_dir)
    _ensure_dir(foldseek_results_dir)

    for pdb_filename in tqdm(selected_pdbs, desc="Computing novelty"):
        pdb_path = pdb_dir / pdb_filename
        if not pdb_path.exists():
            logger.warning(f"Missing PDB file, skipping: {pdb_path}")
            continue

        try:
            info = parse_pdb_filename(pdb_filename, cath_code_frequency_groups)
        except Exception as e:
            logger.warning(f"Failed to parse filename {pdb_filename}: {e}")
            continue
        parsed_info[pdb_filename] = info

        tsv_path = foldseek_results_dir / (Path(pdb_filename).with_suffix(".tsv").name)
        _run_foldseek(
            pdb_path=pdb_path,
            db_path=db_path_obj,
            out_path=tsv_path,
            tmp_dir=tmp_dir_obj,
            foldseek_bin=foldseek_bin,
            overwrite=overwrite,
        )

        max_aln_tm = _parse_foldseek_max_alntmscore(tsv_path)
        novelty = 0.0 if max_aln_tm is None else float(max_aln_tm)
        per_sample_novelty[pdb_filename] = novelty

    # Aggregate by level and class (no length stratification)
    metrics: Dict[str, Dict[str, Dict[str, float]]] = {level: {} for level in levels}

    for level in levels:
        # Group samples by class_id at this level
        class_to_values: Dict[str, List[float]] = {}
        for pdb_filename, info in parsed_info.items():
            if info["level"] != level:
                continue
            class_id = info["cath_code"]
            class_to_values.setdefault(class_id, []).append(
                per_sample_novelty[pdb_filename]
            )

        for class_id, values in class_to_values.items():
            if not values:
                continue
            mean_nov = float(np.mean(values))
            std_nov = float(np.std(values))
            metrics[level][class_id] = {
                "mean_novelty": mean_nov,
                "std_novelty": std_nov,
                "num_structures": int(len(values)),
            }
            logger.info(
                f"{level}, class={class_id}: mean_novelty={mean_nov:.4f}, std_novelty={std_nov:.4f}, n={len(values)}"
            )

    metrics_path = output_dir_path / "novelty_metrics.json"
    with metrics_path.open("w") as f:
        json.dump(metrics, f, indent=2)

    # Log per-class averages summary
    for level in levels:
        classes = list(metrics.get(level, {}).keys())
        logger.info(f"Level {level}: {len(classes)} classes with novelty statistics")
        for class_id in classes:
            mean_nov = metrics[level][class_id]["mean_novelty"]
            logger.info(f"  Class {class_id}: mean_novelty={mean_nov:.4f}")

    logger.info(f"Detailed novelty results saved to {metrics_path}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute novelty metrics via Foldseek")
    parser.add_argument(
        "--output_dirs",
        type=str,
        nargs="+",
        help="Directories containing PDB files and results",
        required=True,
    )
    parser.add_argument(
        "--db-path",
        type=str,
        default="/data/foldseek/pdb",
        help="Path to Foldseek database (prefix)",
    )
    parser.add_argument(
        "--tmp-dir",
        type=str,
        default="/data/foldseek/tmp",
        help="Temporary directory for Foldseek",
    )
    parser.add_argument(
        "--designability-threshold",
        type=float,
        default=2.0,
        help="Max scRMSD to consider a structure designable",
    )
    parser.add_argument(
        "--levels",
        type=str,
        nargs="+",
        default=["A", "T"],
        help="CATH levels to analyze (e.g., A T)",
    )
    parser.add_argument(
        "--foldseek-bin",
        type=str,
        default="foldseek",
        help="Foldseek executable name or path",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-run Foldseek even if result TSV exists",
    )
    args = parser.parse_args()

    for out_dir in args.output_dirs:
        calculate_novelty_metrics(
            output_dir=out_dir,
            db_path=args.db_path,
            tmp_dir=args.tmp_dir,
            designability_threshold=args.designability_threshold,
            levels=args.levels,
            foldseek_bin=args.foldseek_bin,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()
