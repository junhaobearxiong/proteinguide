import os
import torch
import torch.nn as nn
import numpy as np
import json
from pathlib import Path
from typing import Dict, List, Optional, Union, Any, Tuple, Callable
from collections import defaultdict
from tqdm import tqdm
from loguru import logger
import pandas as pd

from torch.nn import ModuleList
from torch_geometric.data import Batch, Data, Dataset
from torch_geometric.loader import DataLoader as PyGDataLoader
from torch.utils.data import DataLoader as TorchDataLoader
from torchmetrics.metric import Metric
import torch.multiprocessing as mp

from esm.sdk.api import ESMProtein, ESMProteinTensor
from esm.models.esm3 import ESM3
from huggingface_hub import login

from pdg.fold_class.generation.generation_utils import (
    get_token_fold_classifier_predictions,
    get_gearnet_predictions,
)
from pdg.fold_class.datasets.cath_dataset import (
    create_mapping_cath_code_to_label,
    get_cath_code_of_level,
    ESMStructureTokensCATHLabelsCollator,
    PyGCATHLabelsCollator,
)
from pdg.fold_class.utils.globals import (
    ESM_LOGIN_TOKEN,
    data_dir,
    CATH_LABEL_NULL_IDX,
    base_dir,
    base_dir_proteina,
)
from pdg.fold_class.utils.io import flatten_dict, list_directories


class GeneratedDataset(Dataset):
    """
    Process a list of pdb files of generated structures into the desired data type
    either ESM3 structure tokens (`data_type`="token") or PyG graph (`data_type`="graph")

    If parse_cath_code_from_file_name = True, then try to retrieve the cath label
    used to conditionally generate the structure from its file name
    In that case, assume each pdb file is named in a format that
    includes the cath label used to generate it, e.g.
    "cath_1_10_1130-len_200-sample_10.pdb" will have the cath label: "1.10.1130".
    """

    def __init__(
        self,
        pdb_list: List[str],
        data_type: str,
        parse_cath_code_from_file_name: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.pdb_list = pdb_list
        assert data_type in ["token", "graph"]
        self.data_type = data_type
        if self.data_type == "token":
            # If encoding into structure token, need to load ESM
            logger.info(
                "Generated structure type needs to be converted to tokens, loading ESM3"
            )
            login(token=ESM_LOGIN_TOKEN)
            self.model = ESM3.from_pretrained(
                "esm3_sm_open_v1", device=torch.device("cuda")
            )

        self.parse_cath_code_from_file_name = parse_cath_code_from_file_name
        if self.parse_cath_code_from_file_name:
            logger.info("Will try to parse cath code from file names")

    def __len__(
        self,
    ):
        return len(self.pdb_list)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, str]:
        """
        Get data and CATH label for a single PDB file

        Returns:
            Tuple containing:
                - Data (either token tensor or PyG Data object)
                - CATH label (string)
                - pdb file (str)
        """
        if self.data_type == "token":
            data = self._pdb_to_token(index)
        elif self.data_type == "graph":
            data = self._pdb_to_graph(index)
        else:
            raise NotImplementedError(f"data_type={self.data_type}")

        if self.parse_cath_code_from_file_name:
            cath_label = self._parse_cath_code_from_name(index)
        else:
            cath_label = ""

        return data, cath_label, Path(self.pdb_list[index]).name

    def _parse_cath_code_from_name(self, index: int) -> str:
        """Extract CATH label from PDB filename"""
        pdb_file = Path(self.pdb_list[index]).name
        cath_codes_parts = pdb_file.split("-")[0].split("_")
        assert (
            cath_codes_parts[0] == "cath"
        ), f"pdb file name should have the format 'cath_[code]-*-.pdb', but is {pdb_file}"
        return ".".join(cath_codes_parts[1:])

    def _pdb_to_token(self, index: int) -> torch.Tensor:
        """Convert PDB file to ESM structure tokens"""
        pdb_file = self.pdb_list[index]
        protein = ESMProtein.from_pdb(pdb_file)
        protein_tensor = self.model.encode(protein)  # Using encode instead of decode
        return protein_tensor.structure

    def _pdb_to_graph(self, index: int) -> Data:
        """Convert PDB file to PyG graph"""
        from graphein_utils.graphein_utils import protein_to_pyg
        from proteinfoundation.utils.constants import PDB_TO_OPENFOLD_INDEX_TENSOR

        graph = protein_to_pyg(self.pdb_list[index], deprotonate=False)
        coord_mask = graph.coords != 1e-5
        graph.coord_mask = coord_mask[..., 0]

        graph.coords = graph.coords[:, PDB_TO_OPENFOLD_INDEX_TENSOR, :]
        graph.coord_mask = graph.coord_mask[:, PDB_TO_OPENFOLD_INDEX_TENSOR]
        # Need to have an attribute with 'node' so that PyG can infer the number of nodes
        graph.node_id = torch.arange(graph.coords.shape[0]).unsqueeze(-1)
        return graph


class ReclassificationMetric(Metric):
    """
    Metric for tracking reclassification accuracy of generated structures.
    Stores results for each PDB file individually rather than aggregating by frequency groups.
    """

    def __init__(
        self,
        cath_code_to_label_mapping=None,
        cath_code_frequency_groups=None,
        subsample_seed: int = 0,
        # New: count-based controls per level (per-class within each level)
        sample_count_by_level: Optional[Dict[str, int]] = None,
        best_of_n_count_by_level: Optional[Dict[str, int]] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)

        # Load or use provided CATH code to label mapping
        self.cath_code_to_label_mapping = (
            cath_code_to_label_mapping or create_mapping_cath_code_to_label()
        )

        # Store the frequency groups for reference
        self.cath_code_frequency_groups = cath_code_frequency_groups

        # Store subsample seed only (ignore fraction-based controls downstream)
        self.subsample_seed = subsample_seed
        # Store optional count-based controls
        self.sample_count_by_level = sample_count_by_level
        self.best_of_n_count_by_level = best_of_n_count_by_level

        # Initialize dictionaries to store results per file
        self.file_results = {}

        # Register empty lists that we'll update manually
        self.add_state("_dummy", default=[], dist_reduce_fx=None)

    def get_frequency_group(self, level: str, cath_code: str) -> str:
        """
        Determine which frequency group a CATH code belongs to
        """
        if level == "C":
            c_code = get_cath_code_of_level(cath_code, "C")
            for group_name, codes in self.cath_code_frequency_groups["C"].items():
                if c_code in codes:
                    return group_name
            return "other"

        elif level == "A":
            a_code = get_cath_code_of_level(cath_code, "A")
            for group_name, codes in self.cath_code_frequency_groups["A"].items():
                if a_code in codes:
                    return group_name
            return "other"

        elif level == "T":
            t_code = get_cath_code_of_level(cath_code, "T")
            for group_name, codes in self.cath_code_frequency_groups["T"].items():
                if t_code in codes:
                    return group_name
            return "other"

        return "unknown"

    def update(
        self,
        preds: Dict[str, torch.Tensor],
        labels: torch.Tensor,
        cath_codes: List[str],
        file_names: List[str] = None,
    ) -> None:
        """
        Update metrics with predicted labels and ground truth CATH codes

        Args:
            preds: Dictionary mapping CATH levels (C, A, T) to predicted class logits
            labels: Tensor of shape (B, 3) with expected labels for each level
            cath_codes: List of CATH codes that were used for generation
            file_names: List of PDB file names corresponding to each prediction
        """
        # For backward compatibility
        if file_names is None:
            logger.warning("No file names provided, skipping per-file result storage")
            return

        # Get predicted class indices for each level
        pred_classes = {
            level: pred.argmax(dim=1).cpu() for level, pred in preds.items()
        }

        # Get predicted probabilities (softmax) for each level
        pred_probs = {
            level: torch.softmax(pred, dim=1).cpu() for level, pred in preds.items()
        }

        # For each sample
        for i, (file_name, cath_code, label) in enumerate(
            zip(file_names, cath_codes, labels)
        ):
            # Determine the most specific level available for this CATH code
            parts = cath_code.split(".")

            # Get the most specific level
            if len(parts) >= 3:
                specific_level = "T"
                specific_idx = 2
            elif len(parts) == 2:
                specific_level = "A"
                specific_idx = 1
            elif len(parts) == 1:
                specific_level = "C"
                specific_idx = 0
            else:
                continue  # Skip if invalid CATH code

            # Only process the most specific level
            expected_label = label[specific_idx].item()
            if expected_label == CATH_LABEL_NULL_IDX:
                continue  # Skip if this level doesn't have a valid label

            # Get predicted label for this sample at the specific level
            pred_label = pred_classes[specific_level][i].item()

            # Get predicted probability of the ground truth class
            pred_prob = pred_probs[specific_level][i, expected_label].item()

            # Get frequency group for this CATH code at the specific level
            group = self.get_frequency_group(specific_level, cath_code)

            # Store result for this file (1 for correct, 0 for incorrect)
            is_correct = int(pred_label == expected_label)
            self.file_results[file_name] = {
                "level": specific_level,
                "cath_code": cath_code,
                "group": group,
                "correct": is_correct,
                "pred_prob": pred_prob,
            }

    def compute(self) -> Dict[str, Dict[str, Any]]:
        """
        Compute accuracies for each level and frequency group
        """
        results = {}
        logger.info("Computing reclassification accuracy...")

        # Save file-level results
        file_results = self.file_results

        # Apply optional subsampling (count-based preferred), then optional best-of filtering (count-based preferred)
        filtered_file_results = file_results
        # Count-based subsample per level/per class
        if self.sample_count_by_level is not None and any(
            (k in ["C", "A", "T"]) and (v is not None)
            for k, v in self.sample_count_by_level.items()
        ):
            logger.info(
                f"Subsampling per class with counts by level={self.sample_count_by_level} (seed={self.subsample_seed})"
            )
            filtered_file_results = _subsample_by_cath_code_dict_count(
                filtered_file_results,
                self.sample_count_by_level,
                seed=self.subsample_seed,
            )

        if self.best_of_n_count_by_level is not None and any(
            (k in ["C", "A", "T"]) and (v is not None)
            for k, v in self.best_of_n_count_by_level.items()
        ):
            logger.info(
                f"Computing best-of counts per class by level={self.best_of_n_count_by_level}"
            )
            filtered_file_results = _filter_top_k_by_cath_code_dict_count(
                filtered_file_results, self.best_of_n_count_by_level
            )

        # Also compute aggregated metrics for reference
        level_results = {}

        # Group results by level and group
        for file_name, result in filtered_file_results.items():
            level = result["level"]
            group = result["group"]
            correct = result["correct"]

            if level not in level_results:
                level_results[level] = {"overall_correct": 0, "overall_total": 0}

            if f"{group}_correct" not in level_results[level]:
                level_results[level][f"{group}_correct"] = 0
                level_results[level][f"{group}_total"] = 0

            level_results[level][f"{group}_correct"] += correct
            level_results[level][f"{group}_total"] += 1
            level_results[level]["overall_correct"] += correct
            level_results[level]["overall_total"] += 1

        # Calculate accuracies
        aggregated_results = {}
        for level, data in level_results.items():
            aggregated_results[level] = {}

            # Calculate overall accuracy
            overall_total = data["overall_total"]
            overall_correct = data["overall_correct"]
            overall_accuracy = (
                overall_correct / overall_total if overall_total > 0 else 0.0
            )
            aggregated_results[level]["overall_accuracy"] = overall_accuracy

            # Log overall
            logger.info(
                f"level {level}, overall: accuracy={overall_accuracy:.3f} ({overall_total} samples)"
            )

            # Calculate group accuracies
            for group in set(
                result["group"]
                for result in filtered_file_results.values()
                if result["level"] == level
            ):
                correct = data.get(f"{group}_correct", 0)
                total = data.get(f"{group}_total", 0)
                accuracy = correct / total if total > 0 else 0.0
                aggregated_results[level][f"{group}_accuracy"] = accuracy
                aggregated_results[level][f"{group}_counts"] = total
                logger.info(
                    f"level {level}, {group}: accuracy={accuracy:.3f} ({total} samples)"
                )

        # Per-class (per CATH code) aggregation
        per_class_counters = {}
        for file_name, result in filtered_file_results.items():
            level = result["level"]
            cath_code = result["cath_code"]
            correct = result["correct"]

            if level not in per_class_counters:
                per_class_counters[level] = {}
            if cath_code not in per_class_counters[level]:
                per_class_counters[level][cath_code] = {"correct": 0, "total": 0}

            per_class_counters[level][cath_code]["correct"] += correct
            per_class_counters[level][cath_code]["total"] += 1

        per_class_results = {}
        for level, code_counts in per_class_counters.items():
            per_class_results[level] = {}
            for cath_code, counts in code_counts.items():
                total = counts["total"]
                correct = counts["correct"]
                accuracy = correct / total if total > 0 else 0.0
                per_class_results[level][cath_code] = {
                    "accuracy": accuracy,
                    "counts": total,
                }

        results["aggregated"] = aggregated_results
        results["per_class"] = per_class_results
        results["file_results"] = file_results

        return results

    def reset(self) -> None:
        """Reset all counters"""
        super().reset()
        self.file_results = {}


def _filter_top_k_by_cath_code_dict_count(
    file_results: Dict[str, Dict[str, Any]], best_count_by_level: Dict[str, int]
) -> Dict[str, Dict[str, Any]]:
    """
    Keep top-K samples per class, where K depends on the level of the class (C/A/T).
    Ranking uses predicted probability of ground-truth class ('pred_prob') descending.
    Always keeps at least 1 sample when K <= 0 or missing.
    """
    cath_code_groups: Dict[Any, List[Tuple[str, Dict[str, Any]]]] = defaultdict(list)
    # Determine level for each cath_code using number of parts
    for file_name, result in file_results.items():
        cath_code = result["cath_code"]
        cath_code_groups[cath_code].append((file_name, result))

    filtered: Dict[str, Dict[str, Any]] = {}

    for cath_code, samples in cath_code_groups.items():
        parts = str(cath_code).split(".")
        if len(parts) >= 3:
            level = "T"
        elif len(parts) == 2:
            level = "A"
        else:
            level = "C"
        k = best_count_by_level.get(level, None)
        samples_sorted = sorted(
            samples, key=lambda x: x[1].get("pred_prob", 0.0), reverse=True
        )
        if k is None:
            # If no constraint for this level, keep all
            keep = samples_sorted
        else:
            k_eff = max(1, int(k))
            keep = samples_sorted[:k_eff]
        for file_name, result in keep:
            filtered[file_name] = result

    logger.info(
        f"Top-k by counts reduced from {len(file_results)} to {len(filtered)} samples"
    )
    return filtered


def _subsample_by_cath_code_dict_count(
    file_results: Dict[str, Dict[str, Any]],
    sample_count_by_level: Dict[str, int],
    seed: int = 0,
) -> Dict[str, Dict[str, Any]]:
    """
    Randomly subsample a fixed count per class, where the count depends on class level (C/A/T).
    Deterministic with seed. Always keeps at least 1 sample if requested count <= 0 or missing.
    """
    rng = np.random.RandomState(seed)
    cath_code_groups: Dict[Any, List[Tuple[str, Dict[str, Any]]]] = defaultdict(list)
    for file_name, result in file_results.items():
        cath_code = result["cath_code"]
        cath_code_groups[cath_code].append((file_name, result))

    filtered: Dict[str, Dict[str, Any]] = {}
    for cath_code, samples in cath_code_groups.items():
        parts = str(cath_code).split(".")
        if len(parts) >= 3:
            level = "T"
        elif len(parts) == 2:
            level = "A"
        else:
            level = "C"
        n = len(samples)
        k = sample_count_by_level.get(level, None)
        if k is None:
            # keep all
            indices = np.arange(n)
        else:
            k_eff = max(1, int(k))
            k_eff = min(k_eff, n)
            indices = rng.permutation(n)[:k_eff]
        for idx in indices:
            file_name, result = samples[idx]
            filtered[file_name] = result

    logger.info(
        f"Subsample by counts reduced from {len(file_results)} to {len(filtered)} samples"
    )
    return filtered


class GenerationMetricFactory(ModuleList):
    """
    Factory class for creating and managing metrics for generated structures
    """

    def __init__(
        self,
        metrics: List[str],
        fold_classifier_type: str = "graph",
        ckpt_path: str = data_dir / "metric_factory/model_weights/gearnet.pth",
        device: torch.device = torch.device("cuda"),
        cath_code_frequency_groups=None,
        subsample_seed: int = 0,
        sample_count_by_level: Optional[Dict[str, int]] = None,
        best_of_n_count_by_level: Optional[Dict[str, int]] = None,
        **kwargs: Any,
    ) -> None:
        """
        Initialize the GenerationMetric Factory with specified fold classifier metrics.

        Args:
            metrics (List[str]): List of metric names to be included.
            fold_classifier_type (str): Type of fold classifier - "token" or "gearnet"
            ckpt_path (str): Path to the checkpoint of the fold classifier.
            device (torch.device): Device to run computations on
            cath_code_frequency_group

        Raises:
            ValueError: If metric is not supported.
        """
        super().__init__(**kwargs)

        self.device = device
        self.metrics = metrics
        self.fold_classifier_type = fold_classifier_type
        self.metric_modules = ModuleList()

        # Load appropriate fold classifier
        if fold_classifier_type == "token":
            from pdg.fold_class.generation.generation_utils import (
                load_structure_token_fold_classifier,
            )

            self.fold_classifier = load_structure_token_fold_classifier(
                ckpt_path=ckpt_path, device=device, one_hot_encode_input=False
            )
        elif fold_classifier_type == "graph":
            from proteinfoundation.metrics.gearnet_utils import NoTrainCAGearNet

            self.fold_classifier = NoTrainCAGearNet(ckpt_path)
        else:
            raise ValueError(
                f"Unsupported fold classifier type: {fold_classifier_type}"
            )

        # Prepare CATH code to label mapping for metrics
        self.cath_code_to_label_mapping = create_mapping_cath_code_to_label()
        # Initialize metrics
        for metric in metrics:
            if metric == "reclassification":
                _metric = ReclassificationMetric(
                    cath_code_to_label_mapping=self.cath_code_to_label_mapping,
                    cath_code_frequency_groups=cath_code_frequency_groups,
                    subsample_seed=subsample_seed,
                    sample_count_by_level=sample_count_by_level,
                    best_of_n_count_by_level=best_of_n_count_by_level,
                )
                self.metric_modules.append(_metric)
            else:
                raise ValueError(
                    f"{metric} is not supported in GenerationMetricFactory"
                )

        # Set prefix for metrics
        self.prefix = ""

    def update(self, batch):
        """
        Process batch and update metrics

        Args:
            batch: Data formatted according to fold_classifier_type:
                - For "token": dictionary with 'tokens', 'attention_mask', 'labels',
                  'all_domain_labels', and 'file_names'
                - For "gearnet": tuple of ((graph_batch, labels, cath_codes), file_names)
        """
        if self.fold_classifier_type == "token":
            # For token classifier
            tokens = batch["tokens"].to(self.device)
            labels = batch["labels"]
            # We use this field to store the original cath codes in string format
            cath_codes = batch["all_domain_labels"]
            file_names = batch.get("file_names", None)

            # Get token-based predictions
            predictions = get_token_fold_classifier_predictions(
                token_classifier=self.fold_classifier,
                tokens=tokens,
            )

        elif self.fold_classifier_type == "graph":
            # For gearnet classifier
            if isinstance(batch, tuple) and len(batch) == 2:
                (graphs, labels, cath_codes), file_names = batch
            else:
                graphs, labels, cath_codes = batch
                file_names = None

            graphs = graphs.to(self.device)

            # Get graph-based predictions
            predictions = get_gearnet_predictions(
                gearnet=self.fold_classifier, batch_graph=graphs
            )

        # Update all metrics
        for metric_module in self.metric_modules:
            metric_module.update(
                preds=predictions,
                labels=labels,
                cath_codes=cath_codes,
                file_names=file_names,
            )

    def compute(self) -> Dict:
        """Compute all metrics."""
        output = {}
        for metric, metric_module in zip(self.metrics, self.metric_modules):
            result = metric_module.compute()
            output[f"{self.prefix}{metric}"] = result
        return output

    def reset(self) -> None:
        """Reset all metric states."""
        for metric_module in self.metric_modules:
            metric_module.reset()


def _compute_metrics_from_cached_results(
    output_dir: Path,
    cath_code_frequency_groups=None,
    subsample_seed: int = 0,
    sample_count_by_level: Optional[Dict[str, int]] = None,
    best_of_n_count_by_level: Optional[Dict[str, int]] = None,
    classifier_eval: str = "clean",
) -> Dict:
    """Load cached per-sample results and compute aggregated metrics."""
    existing_results_file = output_dir / (
        "reclassification_results_noisy.json"
        if classifier_eval == "noisy"
        else "reclassification_results.json"
    )

    if cath_code_frequency_groups is None:
        cath_code_frequency_groups_fpath = (
            data_dir / "fold_classifier" / "selected_cath_codes.json"
        )
        with open(cath_code_frequency_groups_fpath, "r") as f:
            cath_code_frequency_groups = json.load(f)

    # Load existing file-level results
    with open(existing_results_file, "r") as f:
        file_results = json.load(f)

    # Create a ReclassificationMetric instance and populate it with loaded results
    metric = ReclassificationMetric(
        cath_code_frequency_groups=cath_code_frequency_groups,
        subsample_seed=subsample_seed,
        sample_count_by_level=sample_count_by_level,
        best_of_n_count_by_level=best_of_n_count_by_level,
    )
    metric.file_results = file_results

    # Compute aggregated results
    return {"reclassification": metric.compute()}


def compute_fold_class_generation_metrics(
    output_dir: str,
    fold_classifier_type: str = "token",
    ckpt_path: str = None,
    metrics: list[str] = ["reclassification"],
    batch_size: int = 64,
    num_workers: int = 0,
    verbose: bool = True,
    cath_code_frequency_groups=None,
    recompute_predictions: bool = True,
    subsample_seed: int = 0,
    sample_count_by_level: Optional[Dict[str, int]] = None,
    best_of_n_count_by_level: Optional[Dict[str, int]] = None,
    classifier_eval: str = "clean",
    noisy_ckpt_path: Optional[str] = None,
) -> Dict:
    """
    Compute reclassification metrics for a directory of PDBs

    Args:
        output_dir: Directory containing PDB files
        fold_classifier_type: Type of fold classifier to use ("token" or "graph")
        ckpt_path: Path to fold classifier checkpoint
        batch_size: Batch size for processing
        num_workers: Number of workers for data loading
        verbose: Whether to show progress bar
        cath_code_frequency_group: Data used to determine frequency groups
        best_of_n_fraction: If provided, compute metrics on top fraction of samples per CATH code
        recompute_predictions: If False, load existing reclassification_results.json instead of recomputing

    Returns:
        Dictionary of metrics
    """
    # Check if we should load existing results instead of recomputing
    output_dir = Path(output_dir)
    existing_results_file = output_dir / (
        "reclassification_results_noisy.json"
        if classifier_eval == "noisy"
        else "reclassification_results.json"
    )

    if not recompute_predictions and existing_results_file.exists():
        logger.info(f"Loading existing per-sample results from {existing_results_file}")
        results = _compute_metrics_from_cached_results(
            output_dir=output_dir,
            cath_code_frequency_groups=cath_code_frequency_groups,
            subsample_seed=subsample_seed,
            sample_count_by_level=sample_count_by_level,
            best_of_n_count_by_level=best_of_n_count_by_level,
            classifier_eval=classifier_eval,
        )
    else:
        # Original computation path
        pdb_dir = output_dir / "pdb_files"
        pdb_files = list(pdb_dir.glob("*.pdb"))
        if not pdb_files:
            raise ValueError(f"No PDB files found in {pdb_dir}")

        if cath_code_frequency_groups is None:
            cath_code_frequency_groups_fpath = (
                data_dir / "fold_classifier" / "selected_cath_codes.json"
            )
            with open(cath_code_frequency_groups_fpath, "r") as f:
                cath_code_frequency_groups = json.load(f)

        if verbose:
            logger.info(f"Found {len(pdb_files)} PDB files in {pdb_dir}")

        # Get default checkpoint path if not specified
        if ckpt_path is None:
            if fold_classifier_type == "token":
                # Choose clean vs noisy checkpoint
                if classifier_eval == "noisy" and noisy_ckpt_path is not None:
                    ckpt_path = noisy_ckpt_path
                    logger.info(
                        f"Using NOISY token classifier for evaluation, checkpoint from: {ckpt_path}"
                    )
                else:
                    ckpt_path = (
                        base_dir
                        / "outputs"
                        / "fold_classifier"
                        / "03312025"
                        / "checkpoints"
                        / "epoch=70-step=26057.ckpt"
                    )
                    logger.info(
                        f"Using token classifier for evaluation, checkpoint from: {ckpt_path}"
                    )
            else:
                ckpt_path = data_dir / "metric_factory/model_weights" / "gearnet_ca.pth"
                logger.info(f"Using GearNet for evaluation")

        # Create metric factory
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        metric_factory = GenerationMetricFactory(
            metrics=metrics,
            fold_classifier_type=fold_classifier_type,
            ckpt_path=ckpt_path,
            device=device,
            cath_code_frequency_groups=cath_code_frequency_groups,
            subsample_seed=subsample_seed,
            sample_count_by_level=sample_count_by_level,
            best_of_n_count_by_level=best_of_n_count_by_level,
        )

        # Create dataset of generated structures
        data_type = metric_factory.fold_classifier_type
        dataset = GeneratedDataset(
            pdb_list=pdb_files, data_type=data_type, parse_cath_code_from_file_name=True
        )

        # Define data loader depending on which model is used for evaluation
        if num_workers > 0:
            mp.set_start_method("spawn", force=True)

        if data_type == "token":
            # Custom collate function that includes file names
            def collate_fn(batch):
                # Extract tokens and cath codes
                tokens_cath = [(tokens, cath_code) for tokens, cath_code, _ in batch]
                # Extract file names
                file_names = [pdb_file for _, _, pdb_file in batch]
                # Use standard collator for tokens and cath codes
                standard_batch = ESMStructureTokensCATHLabelsCollator()(tokens_cath)
                # Add file names to the batch
                standard_batch["file_names"] = file_names
                return standard_batch

            dataloader = TorchDataLoader(
                dataset=dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                collate_fn=collate_fn,
                pin_memory=True,
            )
        elif data_type == "graph":
            # Custom collate function that includes file names
            def collate_fn(batch):
                # Extract graphs and cath codes
                graphs_cath = [(graph, cath_code) for graph, cath_code, _ in batch]
                # Extract file names
                file_names = [pdb_file for _, _, pdb_file in batch]
                # Use standard collator for graphs and cath codes
                graphs_batch = PyGCATHLabelsCollator()(graphs_cath)
                # Return as tuple with file names
                return (graphs_batch, file_names)

            dataloader = PyGDataLoader(
                dataset=dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                collate_fn=collate_fn,
                pin_memory=True,
            )

        for batch in tqdm(dataloader, disable=not verbose):
            # Update metrics
            metric_factory.update(batch)

        # Compute metrics
        results = metric_factory.compute()

    # Helper to build filename suffix composing sample and best-of
    def _build_suffix(sample_counts, best_counts):
        parts = []
        # Fractions deprecated – rely on count-based suffixes only

        # Count-based suffixes by level
        def _counts_to_part(prefix: str, d: Optional[Dict[str, int]]):
            if not d:
                return None
            # Encode only provided levels to keep names short, e.g., sampleC50A30T10
            order = ["C", "A", "T"]
            piece = prefix + "".join(
                [
                    f"{lvl}{int(d[lvl])}"
                    for lvl in order
                    if lvl in d and d[lvl] is not None
                ]
            )
            return piece if piece != prefix else None

        sp = _counts_to_part("sample", sample_counts)
        bp = _counts_to_part("best", best_counts)
        if sp:
            parts.append(sp)
        if bp:
            parts.append(bp)
        if parts:
            return "_".join(parts)
        return ""

    suffix = _build_suffix(sample_count_by_level, best_of_n_count_by_level)

    # Save results as JSON files
    if "reclassification" in results:
        # Always save all file-level results (not filtered)
        with open(
            output_dir
            / (
                "reclassification_results_noisy.json"
                if classifier_eval == "noisy"
                else "reclassification_results.json"
            ),
            "w",
        ) as f:
            json.dump(results["reclassification"]["file_results"], f, indent=2)

        # Save aggregated metrics with composed suffixes
        if suffix:
            if classifier_eval == "noisy":
                metrics_filename = f"reclassification_metrics_noisycls_{suffix}.json"
                per_class_filename = (
                    f"reclassification_metrics_per_class_noisycls_{suffix}.json"
                )
            else:
                metrics_filename = f"reclassification_metrics_{suffix}.json"
                per_class_filename = f"reclassification_metrics_per_class_{suffix}.json"
        else:
            if classifier_eval == "noisy":
                metrics_filename = "reclassification_metrics_noisycls.json"
                per_class_filename = "reclassification_metrics_per_class_noisycls.json"
            else:
                metrics_filename = "reclassification_metrics.json"
                per_class_filename = "reclassification_metrics_per_class.json"

        with open(output_dir / metrics_filename, "w") as f:
            json.dump(results["reclassification"]["aggregated"], f, indent=2)

        # Save per-class aggregated metrics
        with open(output_dir / per_class_filename, "w") as f:
            json.dump(results["reclassification"]["per_class"], f, indent=2)

    return results


def _parse_hyperparams_from_dirname(dir_name: str, sampler_name: str) -> dict:
    """
    Try to parse the sampling hyperparameters used for an experiment
    from the directory name
    Assume directory is named in the format like: dt_0p005-x1_temp_0p7-guide_temp_0p01-eta_0
    """

    def _str_to_float(param_str: str) -> float:
        """
        Convert string like "x1_temp_0p7" to 0.7
        """
        param_str_list = param_str.split("_")
        return float(param_str_list[-1].replace("p", "."))

    parts = dir_name.split("-")
    params = {"sampler": sampler_name}

    try:
        if sampler_name in ["guided", "guided_per_class"]:
            common_params_names = ["dt", "x1_temp", "guide_temp", "stochasticity"]
            for i, param_name in enumerate(common_params_names):
                if i < len(parts):
                    params[param_name] = _str_to_float(parts[i])
            params["sum_level"] = "sum_level" in dir_name
        elif sampler_name in ["cfg"]:
            common_params_names = ["dt", "x1_temp", "guide_temp", "stochasticity"]
            for i, param_name in enumerate(common_params_names):
                if i < len(parts):
                    params[param_name] = _str_to_float(parts[i + 1])
        elif sampler_name in ["esm_default", "esm_cond_annot", "esm_sft"]:
            # ESM default only has x1 temp as a hyperparam
            if len(parts) > 0:
                params["x1_temp"] = _str_to_float(parts[0])
        else:
            logger.warning(f"Unknown sampler_name={sampler_name}")
    except Exception as e:
        logger.warning(
            f"Error parsing hyperparameters from directory name {dir_name}: {e}"
        )

    return params


def compute_aggregate_metrics(
    reclassification_file: str,
    designability_file: str = None,
    output_file: str = None,
    scrmsd_cutoff: float = 2.0,
    compute_designability: bool = False,
    subsample_seed: int = 0,
    sample_count_by_level: Optional[Dict[str, int]] = None,
    best_of_n_count_by_level: Optional[Dict[str, int]] = None,
) -> Dict:
    """
    Compute aggregate metrics from reclassification and optionally designability results.

    Args:
        reclassification_file: Path to JSON file with reclassification results
        designability_file: Path to JSON file with scRMSD values (required if compute_designability=True)
        output_file: Path to save combined metrics (optional)
        scrmsd_cutoff: Cutoff value for designability (default: 2.0Å)
        compute_designability: Whether to compute designability and combined metrics (default: False)

    Returns:
        Dictionary with aggregated metrics
    """
    # Load reclassification results
    with open(reclassification_file, "r") as f:
        reclass_data = json.load(f)

    # Optionally subsample then filter to top-k per class (counts preferred)
    if sample_count_by_level is not None and any(
        (k in ["C", "A", "T"]) and (v is not None)
        for k, v in sample_count_by_level.items()
    ):
        reclass_data = _subsample_by_cath_code_dict_count(
            reclass_data, sample_count_by_level, seed=subsample_seed
        )

    if best_of_n_count_by_level is not None and any(
        (k in ["C", "A", "T"]) and (v is not None)
        for k, v in best_of_n_count_by_level.items()
    ):
        reclass_data = _filter_top_k_by_cath_code_dict_count(
            reclass_data, best_of_n_count_by_level
        )

    # Initialize result dictionary
    results = {"reclass": {}}

    # If not computing designability metrics, only process reclassification
    if not compute_designability:
        # Group results by level and group
        level_group_stats = defaultdict(
            lambda: defaultdict(lambda: {"total": 0, "correct": 0})
        )

        # Process each file
        for file_name, reclass_result in reclass_data.items():
            level = reclass_result["level"]
            group = reclass_result["group"]
            is_correct = reclass_result["correct"]

            # Update counters
            level_group_stats[level][group]["total"] += 1
            level_group_stats[level][group]["correct"] += is_correct

        # Calculate accuracies
        for level, groups in level_group_stats.items():
            results["reclass"][level] = {}

            # Track overall stats for this level
            level_total = 0
            level_correct = 0

            # Calculate group accuracies
            for group, stats in groups.items():
                total = stats["total"]
                correct = stats["correct"]
                accuracy = correct / total if total > 0 else 0.0

                results["reclass"][level][f"{group}_accuracy"] = accuracy
                results["reclass"][level][f"{group}_counts"] = total

                level_total += total
                level_correct += correct

            # Calculate overall accuracy for this level
            overall_accuracy = level_correct / level_total if level_total > 0 else 0.0
            results["reclass"][level]["overall_accuracy"] = overall_accuracy
            results["reclass"][level]["overall_counts"] = level_total

            logger.info(
                f"Reclassification - level {level}, overall: accuracy={overall_accuracy:.3f} ({level_total} samples)"
            )
            for group in groups.keys():
                logger.info(
                    f"Reclassification - level {level}, {group}: accuracy={results['reclass'][level][f'{group}_accuracy']:.3f} ({groups[group]['total']} samples)"
                )

    # If computing designability metrics, process both reclassification and designability
    else:
        if designability_file is None or not Path(designability_file).exists():
            logger.error(
                "Designability file is required but not provided or does not exist"
            )
            return results

        # Load designability results
        with open(designability_file, "r") as f:
            design_data = json.load(f)

        # # Find common files
        # common_files = set(reclass_data.keys()) & set(design_data.keys())
        # if not common_files:
        #     logger.error(
        #         "No common files found between reclassification and designability results"
        #     )
        #     return results

        # logger.info(f"Found {len(common_files)} common files for analysis")

        # Initialize counters for each metric type and group
        metrics = {
            "reclass": {"total": {}, "correct": {}},
            "design": {"total": {}, "designable": {}},
            "combined": {"total": {}, "both": {}},
        }

        # Process each file in reclassification results
        # Since we might only have designability computed for the once reclassified correctly
        # we need to make sure the overall count here is correct
        for file_name, reclass_result in reclass_data.items():
            reclass_result = reclass_data[file_name]
            design_result = design_data.get(file_name, None)

            level = reclass_result["level"]
            group = reclass_result["group"]

            # Initialize counters if needed
            for metric_type in ["reclass", "design", "combined"]:
                for count_type in metrics[metric_type]:
                    if level not in metrics[metric_type][count_type]:
                        metrics[metric_type][count_type][level] = {}

                    if group not in metrics[metric_type][count_type][level]:
                        metrics[metric_type][count_type][level][group] = 0

            # Reclassification metrics
            metrics["reclass"]["total"][level][group] += 1
            if reclass_result["correct"] == 1:
                metrics["reclass"]["correct"][level][group] += 1

            # Designability metrics
            metrics["design"]["total"][level][group] += 1
            if design_result is not None and design_result <= scrmsd_cutoff:
                metrics["design"]["designable"][level][group] += 1

            # Combined metrics
            metrics["combined"]["total"][level][group] += 1
            if (
                reclass_result["correct"] == 1
                and design_result is not None
                and design_result <= scrmsd_cutoff
            ):
                metrics["combined"]["both"][level][group] += 1

        # Calculate percentages
        results = {}

        for metric_type, counts in metrics.items():
            results[metric_type] = {}

            # Find all unique levels based on the reclassification file
            for level in set(
                file["level"]
                for file in reclass_data.values()
                if file_name in set(reclass_data.keys())
            ):
                results[metric_type][level] = {}

                # Calculate overall percentage
                total_all = (
                    sum(counts["total"][level].values())
                    if level in counts["total"]
                    else 0
                )
                if total_all == 0:
                    continue

                if metric_type == "reclass":
                    success_all = sum(counts["correct"][level].values())
                    metric_name = "accuracy"
                elif metric_type == "design":
                    success_all = sum(counts["designable"][level].values())
                    metric_name = "designability"
                else:  # combined
                    success_all = sum(counts["both"][level].values())
                    metric_name = "combined_success"

                overall_percentage = success_all / total_all
                results[metric_type][level][
                    "overall_" + metric_name
                ] = overall_percentage
                results[metric_type][level]["overall_counts"] = total_all

                # Calculate group percentages
                # Find all unique groups based on the reclassification file
                for group in set(
                    file["group"]
                    for file in reclass_data.values()
                    if file["level"] == level and file_name in set(reclass_data.keys())
                ):
                    total = counts["total"][level].get(group, 0)
                    if total == 0:
                        continue

                    if metric_type == "reclass":
                        success = counts["correct"][level].get(group, 0)
                    elif metric_type == "design":
                        success = counts["designable"][level].get(group, 0)
                    else:  # combined
                        success = counts["both"][level].get(group, 0)

                    percentage = success / total
                    results[metric_type][level][f"{group}_{metric_name}"] = percentage
                    results[metric_type][level][f"{group}_counts"] = total

                    # Log results
                    if metric_type == "reclass":
                        logger.info(
                            f"Reclassification - level {level}, {group}, accuracy={percentage:.3f} ({total} samples)"
                        )
                    elif metric_type == "design":
                        logger.info(
                            f"Designability - level {level}, {group}, designability={percentage:.3f} ({total} samples)"
                        )
                    else:  # combined
                        logger.info(
                            f"Combined - level {level}, {group}, success={percentage:.3f} ({total} samples)"
                        )

    # Save results if output file is specified
    if output_file:
        with open(output_file, "w") as f:
            json.dump(results, f, indent=2)
        logger.info(f"Aggregated metrics saved to {output_file}")

    return results


def compute_aggregate_metrics_per_class(
    reclassification_file: str,
    output_file: str = None,
    cath_code_frequency_groups=None,
    compute_designability: bool = False,
    designability_file: Optional[str] = None,
    scrmsd_cutoff: float = 2.0,
    subsample_seed: int = 0,
    sample_count_by_level: Optional[Dict[str, int]] = None,
    best_of_n_count_by_level: Optional[Dict[str, int]] = None,
):
    """
    Aggregate per-class (per CATH code) metrics from file-level results.

    Args:
        reclassification_file: Path to JSON file with per-file reclassification results
        output_file: Optional path to save per-class aggregated metrics
        best_of_n_fraction: If provided, compute metrics on top fraction of samples per CATH code
        cath_code_frequency_groups: Optional frequency groups; used only for logging consistency

    Returns:
        Dict[level][cath_code] ->
            {"accuracy": float, "counts": int, ["designability": float], ["combined_success": float]}
    """
    # Load reclassification file-level results
    with open(reclassification_file, "r") as f:
        file_results = json.load(f)

    # Optionally load designability per-file results
    design_data = None
    if compute_designability:
        if designability_file is None or not Path(designability_file).exists():
            logger.warning(
                "compute_designability=True but designability file missing; skipping per-class design/combined"
            )
            compute_designability = False
        else:
            with open(designability_file, "r") as f:
                design_data = json.load(f)

    # Optionally subsample then filter to top-k per class using predicted probability if present
    # Build a light-weight filter similar to ReclassificationMetric._filter_top_k_by_cath_code
    def _filter_top_k_by_cath_code_local(_file_results: Dict, fraction: float) -> Dict:
        cath_code_groups = defaultdict(list)
        for file_name, result in _file_results.items():
            cath_code = result.get("cath_code", None)
            pred_prob = result.get("pred_prob", None)
            if cath_code is None or pred_prob is None:
                # If missing info, include as-is
                cath_code_groups[("__no_code__", file_name)].append((file_name, result))
            else:
                cath_code_groups[cath_code].append((file_name, result))

        filtered = {}
        for key, samples in cath_code_groups.items():
            # If key is tuple, keep all (edge case)
            if isinstance(key, tuple):
                for file_name, result in samples:
                    filtered[file_name] = result
                continue
            samples_sorted = sorted(
                samples, key=lambda x: x[1].get("pred_prob", 0.0), reverse=True
            )
            n = len(samples_sorted)
            n_keep = max(1, int(n * fraction))
            for file_name, result in samples_sorted[:n_keep]:
                filtered[file_name] = result
        return filtered

    # Apply subsample then best-of (counts preferred)
    if sample_count_by_level is not None and any(
        (k in ["C", "A", "T"]) and (v is not None)
        for k, v in sample_count_by_level.items()
    ):
        file_results = _subsample_by_cath_code_dict_count(
            file_results, sample_count_by_level, seed=subsample_seed
        )

    if best_of_n_count_by_level is not None and any(
        (k in ["C", "A", "T"]) and (v is not None)
        for k, v in best_of_n_count_by_level.items()
    ):
        logger.info("Aggregating per-class with count-based top-k filtering...")
        filtered_results = _filter_top_k_by_cath_code_dict_count(
            file_results, best_of_n_count_by_level
        )

    else:
        filtered_results = file_results

    # Count per level and per cath code
    per_class_counts = {}
    for file_name, result in filtered_results.items():
        level = result.get("level")
        cath_code = result.get("cath_code")
        correct = int(result.get("correct", 0))
        if level is None or cath_code is None:
            continue
        if level not in per_class_counts:
            per_class_counts[level] = {}
        if cath_code not in per_class_counts[level]:
            per_class_counts[level][cath_code] = {
                "correct": 0,
                "total": 0,
                "designable": 0,
                "both": 0,
            }
        per_class_counts[level][cath_code]["correct"] += correct
        per_class_counts[level][cath_code]["total"] += 1

        # Track designability and combined if available
        if compute_designability and design_data is not None:
            design_value = design_data.get(file_name, None)
            if design_value is not None and design_value <= scrmsd_cutoff:
                per_class_counts[level][cath_code]["designable"] += 1
                if correct == 1:
                    per_class_counts[level][cath_code]["both"] += 1

    per_class_metrics = {}
    for level, code_stats in per_class_counts.items():
        per_class_metrics[level] = {}
        for cath_code, stats in code_stats.items():
            total = stats["total"]
            correct = stats["correct"]
            acc = correct / total if total > 0 else 0.0
            entry = {"accuracy": acc, "counts": total}
            if compute_designability:
                designable = stats.get("designable", 0)
                both = stats.get("both", 0)
                entry["designability"] = designable / total if total > 0 else 0.0
                entry["combined_success"] = both / total if total > 0 else 0.0
            per_class_metrics[level][cath_code] = entry

    if output_file:
        with open(output_file, "w") as f:
            json.dump(per_class_metrics, f, indent=2)
        logger.info(f"Per-class aggregated metrics saved to {output_file}")

    return per_class_metrics


def process_generation_metrics(
    sampler_name: str = "guided",
    output_parent_dir: str = base_dir / "outputs" / "generated",
    experiment_names: list[str] = None,
    fold_classifier_type: str = "token",
    metric_names: list[str] = ["reclassification"],
    compute_designability: bool = False,
    dir_names: list[str] = None,
    per_class: bool = False,
    subsample_seed: int = 0,
    sample_count_by_level: Optional[Dict[str, int]] = None,
    best_of_n_count_by_level: Optional[Dict[str, int]] = None,
    classifier_eval: str = "clean",
    noisy_ckpt_path: Optional[str] = None,
):
    """
    Process metrics from multiple generation experiments

    Args:
        output_parent_dir: The directory where the experiments to be processed are
            located
        experiment_names: Names of the directories storing the experiments
            Each can have multiple sampling configurations
        compute_designability: Whether to compute designability and combined metrics (default: False)
        Only count-based filters are supported (sample_count_by_level, best_of_n_count_by_level)

    Returns:
        DataFrame with metrics for all experiments
    """
    output_parent_dir = Path(output_parent_dir) / sampler_name
    if not output_parent_dir.is_dir():
        raise ValueError(f"{output_parent_dir} does not exist")
    logger.info(f"Process generation results in {output_parent_dir}")

    if experiment_names is None:
        # If names are not provided, look for all directories
        experiment_names = list_directories(output_parent_dir)
    logger.info(f"Experiments: {experiment_names}")

    all_results = []

    # Each experiment has multiple sampling configurations
    for experiment in experiment_names:
        experiment_dir = output_parent_dir / experiment
        # Each directory in an experiment has a different sampling configuration
        if dir_names is None:
            dir_names = list_directories(experiment_dir)
        logger.info(f"Experiment={experiment} has directories={dir_names}")

        for dir_name in dir_names:
            logger.info(f"Processing directory={dir_name}...")
            # For each sampling config, we will store the sampling hyperparam
            # and all metrics
            sample_dir = experiment_dir / dir_name

            # Extract hyperparameters from directory name
            params = _parse_hyperparams_from_dirname(
                dir_name=dir_name, sampler_name=sampler_name
            )

            # File-level results depend on classifier_eval
            reclass_file = sample_dir / (
                "reclassification_results_noisy.json"
                if classifier_eval == "noisy"
                else "reclassification_results.json"
            )

            # Determine metrics file name based on count-based controls
            def _suffix(sc, bc):
                parts = []
                # Fractions deprecated – use count-based suffixes only

                # Count-based by level
                def _counts_to_part(prefix: str, d: Optional[Dict[str, int]]):
                    if not d:
                        return None
                    order = ["C", "A", "T"]
                    piece = prefix + "".join(
                        [
                            f"{lvl}{int(d[lvl])}"
                            for lvl in order
                            if lvl in d and d[lvl] is not None
                        ]
                    )
                    return piece if piece != prefix else None

                sp = _counts_to_part("sample", sc)
                bp = _counts_to_part("best", bc)
                if sp:
                    parts.append(sp)
                if bp:
                    parts.append(bp)
                return "_".join(parts)

            comp_suffix = _suffix(sample_count_by_level, best_of_n_count_by_level)
            if comp_suffix:
                if classifier_eval == "noisy":
                    reclass_metrics_file = (
                        sample_dir
                        / f"reclassification_metrics_noisycls_{comp_suffix}.json"
                    )
                    reclass_metrics_per_class_file = (
                        sample_dir
                        / f"reclassification_metrics_per_class_noisycls_{comp_suffix}.json"
                    )
                else:
                    reclass_metrics_file = (
                        sample_dir / f"reclassification_metrics_{comp_suffix}.json"
                    )
                    reclass_metrics_per_class_file = (
                        sample_dir
                        / f"reclassification_metrics_per_class_{comp_suffix}.json"
                    )
            else:
                if classifier_eval == "noisy":
                    reclass_metrics_file = (
                        sample_dir / "reclassification_metrics_noisycls.json"
                    )
                    reclass_metrics_per_class_file = (
                        sample_dir / "reclassification_metrics_per_class_noisycls.json"
                    )
                else:
                    reclass_metrics_file = sample_dir / "reclassification_metrics.json"
                    reclass_metrics_per_class_file = (
                        sample_dir / "reclassification_metrics_per_class.json"
                    )

            # Compute reclassification metrics if not cached
            if (
                not reclass_file.exists()
                or not reclass_metrics_file.exists()
                or not reclass_metrics_per_class_file.exists()
            ):
                # If per-sample results exist but aggregated metrics don't, we can use cached predictions
                if reclass_file.exists() and (
                    not reclass_metrics_file.exists()
                    or not reclass_metrics_per_class_file.exists()
                ):
                    logger.info(
                        f"Using cached per-sample predictions, computing aggregated metrics for {sample_dir}..."
                    )
                    compute_fold_class_generation_metrics(
                        output_dir=sample_dir,
                        fold_classifier_type=fold_classifier_type,
                        metrics=metric_names,
                        recompute_predictions=False,
                        subsample_seed=subsample_seed,
                        sample_count_by_level=sample_count_by_level,
                        best_of_n_count_by_level=best_of_n_count_by_level,
                        classifier_eval=classifier_eval,
                        noisy_ckpt_path=noisy_ckpt_path,
                    )
                else:
                    logger.info(f"Computing metrics from scratch for {sample_dir}...")
                    compute_fold_class_generation_metrics(
                        output_dir=sample_dir,
                        fold_classifier_type=fold_classifier_type,
                        metrics=metric_names,
                        recompute_predictions=True,
                        subsample_seed=subsample_seed,
                        sample_count_by_level=sample_count_by_level,
                        best_of_n_count_by_level=best_of_n_count_by_level,
                        classifier_eval=classifier_eval,
                        noisy_ckpt_path=noisy_ckpt_path,
                    )

            # Process designability metrics if requested
            if compute_designability:
                design_file = sample_dir / "designability.json"

                # If both reclassification and designability files exist, compute combined metrics
                if reclass_file.exists() and design_file.exists():
                    if comp_suffix:
                        combined_file = (
                            sample_dir / f"combined_metrics_{comp_suffix}.json"
                        )
                        combined_per_class_file = (
                            sample_dir
                            / f"combined_metrics_per_class_{comp_suffix}.json"
                        )
                    else:
                        combined_file = sample_dir / "combined_metrics.json"
                        combined_per_class_file = (
                            sample_dir / "combined_metrics_per_class.json"
                        )
                    if not combined_file.exists():
                        logger.info(f"Computing combined metrics for {sample_dir}...")
                        combined_metrics = compute_aggregate_metrics(
                            reclassification_file=reclass_file,
                            designability_file=design_file,
                            output_file=combined_file,
                            compute_designability=True,
                            subsample_seed=subsample_seed,
                            sample_count_by_level=sample_count_by_level,
                            best_of_n_count_by_level=best_of_n_count_by_level,
                        )
                    else:
                        logger.info(
                            f"Using cached combined metrics for {sample_dir}..."
                        )
                        with open(combined_file, "r") as f:
                            combined_metrics = json.load(f)

                    # Add combined metrics to parameters
                    for metric_type, level_data in combined_metrics.items():
                        for level, metrics in level_data.items():
                            for metric_name, value in metrics.items():
                                params[f"{level}_{metric_name}"] = value

                    # Also compute and cache per-class combined metrics
                    if not combined_per_class_file.exists():
                        logger.info(
                            f"Computing per-class combined metrics for {sample_dir}..."
                        )
                        per_class_combined = compute_aggregate_metrics_per_class(
                            reclassification_file=str(reclass_file),
                            output_file=str(combined_per_class_file),
                            compute_designability=True,
                            designability_file=str(design_file),
                            scrmsd_cutoff=2.0,
                            subsample_seed=subsample_seed,
                            sample_count_by_level=sample_count_by_level,
                            best_of_n_count_by_level=best_of_n_count_by_level,
                        )
                    else:
                        logger.info(
                            f"Using cached per-class combined metrics for {sample_dir}..."
                        )
                        with open(combined_per_class_file, "r") as f:
                            per_class_combined = json.load(f)

                elif reclass_file.exists() and not design_file.exists():
                    logger.warning(
                        f"Designability file not found for {sample_dir}, skipping combined metrics"
                    )
                    # Always load reclassification metrics
                    if reclass_metrics_file.exists():
                        with open(reclass_metrics_file, "r") as f:
                            metrics_data = json.load(f)
                        # Add metrics to parameters
                        flattened = flatten_dict(metrics_data)
                        for key, value in flattened.items():
                            params[key] = value

            else:
                # Always load reclassification metrics
                if reclass_metrics_file.exists():
                    with open(reclass_metrics_file, "r") as f:
                        metrics_data = json.load(f)
                    # Add metrics to parameters
                    flattened = flatten_dict(metrics_data)
                    for key, value in flattened.items():
                        params[key] = value

            # Optionally include per-class metrics in the row (accuracy, counts, and combined if available)
            if per_class and reclass_metrics_per_class_file.exists():
                with open(reclass_metrics_per_class_file, "r") as f:
                    per_class_metrics = json.load(f)
                for level, code_dict in per_class_metrics.items():
                    for cath_code, stats in code_dict.items():
                        params[f"per_class.{level}.{cath_code}.accuracy"] = stats.get(
                            "accuracy", 0.0
                        )
                        params[f"per_class.{level}.{cath_code}.counts"] = stats.get(
                            "counts", 0
                        )

                # If combined per-class metrics were cached, load and add them
                if compute_designability:
                    if comp_suffix:
                        combined_per_class_file = (
                            sample_dir
                            / f"combined_metrics_per_class_{comp_suffix}.json"
                        )
                    else:
                        combined_per_class_file = (
                            sample_dir / "combined_metrics_per_class.json"
                        )
                    if combined_per_class_file.exists():
                        with open(combined_per_class_file, "r") as f:
                            per_class_combined = json.load(f)
                        for level, code_dict in per_class_combined.items():
                            for cath_code, stats in code_dict.items():
                                if "combined_success" in stats:
                                    params[
                                        f"per_class.{level}.{cath_code}.combined_success"
                                    ] = stats["combined_success"]
                                if "designability" in stats:
                                    params[
                                        f"per_class.{level}.{cath_code}.designability"
                                    ] = stats["designability"]

            all_results.append(params)

    # Sort results
    if sampler_name in ["guided", "guided_per_class", "cfg"]:
        sort_cols_orders = ["dt", "x1_temp", "guide_temp", "stochasticity"]
    elif sampler_name in ["esm_default", "esm_cond_annot", "esm_sft"]:
        sort_cols_orders = ["x1_temp"]
    else:
        raise NotImplementedError(f"sampler_name={sampler_name}")

    all_results = pd.DataFrame(all_results)

    # Only sort if all columns exist
    if all(col in all_results.columns for col in sort_cols_orders):
        all_results = all_results.sort_values(by=sort_cols_orders, ascending=True)

    all_results = all_results.reset_index(drop=True)
    return all_results
