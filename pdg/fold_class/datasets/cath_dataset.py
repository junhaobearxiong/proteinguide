"""
Helper functions to construct dataset for training the fold classifier
Partly copied from proteina repo
"""

from pathlib import Path
from typing import Callable, Dict, List, Literal, Optional, Tuple, Union
import pandas as pd
import torch
from loguru import logger
from torch.utils.data import DataLoader, Dataset
from torch_geometric.data import Data, Batch
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm
import os
import numpy as np
import re
import gzip
import wget
from collections import defaultdict
import pytorch_lightning as pl
import random
from functools import partial
import pickle
import argparse
import json
from collections import Counter

from esm.models.esm3 import ESM3
from esm.sdk.api import ESMProtein
from esm.utils.constants.esm3 import (
    STRUCTURE_MASK_TOKEN,
    STRUCTURE_PAD_TOKEN,
)

from pdg.fold_class.models import fold_classifier
from pdg.fold_class.utils.globals import (
    base_dir_proteina,
    data_dir,
    CATH_LABEL_NULL_IDX,
    CATH_ALL_LEVELS,
)
from pdg.fold_class.utils.io import write_list, read_list

from proteinfoundation.utils.constants import PDB_TO_OPENFOLD_INDEX_TENSOR

##### Functions to convert Proteina data to ESM structure tokens #####


class PDBDataset(Dataset):
    """
    From proteinfoundation/datasets/pdb_data.py
    """

    def __init__(
        self,
        pdb_codes: List[str],
        chains: Optional[List[str]] = None,
        data_dir: Optional[str] = None,
        transform: Optional[Callable] = None,
        format: Literal["mmtf", "pdb", "cif", "ent"] = "cif",
        in_memory: bool = False,
        file_names: Optional[List[str]] = None,
        num_workers: int = 64,
    ):
        """
        Args:
            pdb_codes (List[str]): List of PDB codes or identifiers specific to your
                filenames for the structures to load.
            chains (List[str], optional): List of chains to load for each PDB code.
                Defaults to None.
            data_dir (str, optional): Path to the data directory. Defaults to None.
            transform (Callable, optional): Transform to apply to each
                example. Defaults to None.
            format (str, optional): Format to save structures in. Can be one of
                "mmtf", "pdb", "cif" or "ent". Defaults to "cif".
            in_memory (bool, optional): Whether to load data into memory.
                Defaults to False.
            file_names (List[str], optional): How to name the processed data files. By default '{pdb_code}.pt'.
            num_workers (int, optional): How many workers to use for pdb data downloads.
                Defaults to 8.
        """
        self.database = "pdb"
        self.pdb_codes = [pdb.lower() for pdb in pdb_codes]
        self.chains = chains
        self.format = format
        self.data_dir = Path(data_dir)
        self.processed_dir = self.data_dir / "processed"
        self.in_memory = in_memory
        self.file_names = file_names
        self.num_workers = num_workers
        self.transform = transform
        self.sequence_id_to_idx = None

        if self.in_memory:
            logger.info("Reading data into memory")
            self.data = [torch.load(self.processed_dir / f) for f in tqdm(file_names)]

    def __len__(self):
        return len(self.file_names)

    def __getitem__(self, idx: int) -> Data:
        """Return PyTorch Geometric Data object for a given index.

        Args:
            idx (int): Index to retrieve.

        Returns:
            Data: PyTorch Geometric Data object.
        """
        if self.in_memory:
            graph = self.data[idx]
        else:
            if self.file_names is not None:
                fname = f"{self.file_names[idx]}.pt"
            elif self.chains is not None:
                fname = f"{self.pdb_codes[idx]}_{self.chains[idx]}.pt"
            else:
                fname = f"{self.pdb_codes[idx]}.pt"

            graph = torch.load(self.data_dir / "processed" / fname, weights_only=False)

        # reorder coords to be in OpenFold and not PDB convention
        graph.coords = graph.coords[:, PDB_TO_OPENFOLD_INDEX_TENSOR, :]
        graph.coord_mask = graph.coord_mask[:, PDB_TO_OPENFOLD_INDEX_TENSOR]

        if self.transform:
            graph = self.transform(graph)

        return graph


class CATHLabelTransform:
    """Adds CATH labels if available to the protein."""

    def __init__(self, root_dir: str):
        """Initialize the transform with the root directory of the CATH data.

        Args:
            root_dir (str): where the CATH data is/should be stored
        """
        self.root_dir = Path(root_dir)
        self.pdb_chain_cath_uniprot_url = "https://ftp.ebi.ac.uk/pub/databases/msd/sifts/flatfiles/tsv/pdb_chain_cath_uniprot.tsv.gz"
        self.cath_id_cath_code_url = "http://download.cathdb.info/cath/releases/daily-release/newest/cath-b-newest-all.gz"
        self.cath_id_cath_code_filename = Path(self.cath_id_cath_code_url).name
        self.pdb_chain_cath_uniprot_filename = Path(
            self.pdb_chain_cath_uniprot_url
        ).name

        if not os.path.exists(self.root_dir):
            os.makedirs(self.root_dir, exist_ok=True)

        if not os.path.exists(self.root_dir / self.pdb_chain_cath_uniprot_filename):
            logger.info("Downloading Uniprot/PDB CATH map...")
            wget.download(self.pdb_chain_cath_uniprot_url, out=str(self.root_dir))

        if not os.path.exists(self.root_dir / self.cath_id_cath_code_filename):
            logger.info("Downloading CATH ID to CATH code map...")
            wget.download(self.cath_id_cath_code_url, out=str(self.root_dir))

        # logger.info("Processing Uniprot/PDB CATH map...")
        self.pdbchain_to_cathid_mapping = self._parse_cath_id()
        # logger.info("Processing CATH ID to CATH code map...")
        self.cathid_to_cathcode_mapping, self.cathid_to_segment_mapping = (
            self._parse_cath_code()
        )

    def __call__(self, id: str) -> list[str]:
        """Map each PDB chain to its CATH ID and CATH code.

        Args:
           graph (Data): A Data object containing a PDB chain ID.

        Returns:
            Data: A Data object with the CATH ID and CATH code mapped to each PDB chain.
        """
        cath_ids = self.pdbchain_to_cathid_mapping.get(id, None)
        if cath_ids:
            cath_code = [
                self.cathid_to_cathcode_mapping.get(cath_id, None)
                for cath_id in cath_ids
            ]
        else:
            cath_code = None
        if cath_code:  # check for list of Nones in cath code list
            return cath_code
        else:
            return []

    def _parse_cath_id(self) -> Dict[str, str]:
        """Parse the CATH ID for all PDB chains.

        Args:
            None

        Returns:
            Dict[str, str]: Dictionary of PDB chain ID with their
            corresponding CATH ID.
        """
        pdbchain_to_cathid_mapping = defaultdict(list)
        with gzip.open(self.root_dir / self.pdb_chain_cath_uniprot_filename, "rt") as f:
            next(f)  # Skip header line
            for line in f:
                try:
                    pdb, chain, uniprot_id, cath_id = line.strip().split("\t")
                    key = f"{pdb}_{chain}"
                    pdbchain_to_cathid_mapping[key].append(cath_id)
                except ValueError as e:
                    logger.warning(e)
                    continue
        return pdbchain_to_cathid_mapping

    def _parse_cath_code(self) -> Dict[str, str]:
        """Parse CATH codes and segment information from the CATH database file.

        Processes the CATH database file to extract CATH IDs, codes, and segment information.
        Handles both single and multiple segment cases, parsing the chain and position
        information for each segment.

        Args:
            None

        Returns:
            tuple:
                - Dict[str, str]: Mapping of CATH IDs to their CATH codes
                - Dict[str, list]: Mapping of CATH IDs to lists of segment information tuples
                                Each tuple contains (chain, segment_start, segment_end)

        Raises:
            ValueError: If the line format is invalid or cannot be parsed
        """
        cathid_to_cathcode_mapping = {}
        cathid_to_segment_mapping = {}

        with gzip.open(self.root_dir / self.cath_id_cath_code_filename, "rt") as f:
            for line in f:
                try:
                    # Split line into components
                    cath_id, cath_version, cath_code, cath_segment_and_chain = (
                        line.strip().split()
                    )

                    # Process segments
                    cath_segments_and_chains = []
                    if "," in cath_segment_and_chain:
                        segments = cath_segment_and_chain.split(",")
                        for segment in segments:
                            cath_segments_and_chains.append(segment)
                    else:
                        cath_segments_and_chains.append(cath_segment_and_chain)

                    # Separate segments and chains
                    cath_segments = []
                    cath_chains = []
                    for item in cath_segments_and_chains:
                        segment, chain = item.split(":")
                        cath_segments.append(segment)
                        cath_chains.append(chain)

                    # Process start and end positions
                    cath_segments_start = []
                    cath_segments_end = []
                    for segment in cath_segments:
                        start, end = self.split_segment(segment)
                        cath_segments_start.append(start)
                        cath_segments_end.append(end)

                    # Store mappings
                    cathid_to_cathcode_mapping[cath_id] = cath_code

                    # Create segment info list
                    segment_info = []
                    for i in range(len(cath_chains)):
                        segment_info.append(
                            (
                                cath_chains[i],
                                cath_segments_start[i],
                                cath_segments_end[i],
                            )
                        )
                    cathid_to_segment_mapping[cath_id] = segment_info

                except ValueError as e:
                    logger.warning(e)
                    continue

        return cathid_to_cathcode_mapping, cathid_to_segment_mapping

    def split_segment(self, segment: str) -> Tuple[str, str]:
        """Split a segment into start position and end position.

        Handles cases where start or end position are negative numbers.

        Args:
            segment (str): segment description, for example `1-48` or `-2-36` or `1T-14M`.

        Returns:
            Tuple[str, str]: tuple containing start and end position, for example `(1, 48)` or `(-2, 36)` or `(1T, 14M)`.
        """
        # This regex pattern matches (potentially negative) numbers with potentially letters after them and separates segments by hyphen
        pattern = r"(-?\d+[A-Za-z]*)-(-?\d+[A-Za-z]*)"
        match = re.match(pattern, segment)
        if match:
            return match.groups()
        raise ValueError(f"Segment {segment} is not in the correct format")


def pyg_to_esm_structure_tokens(model: torch.nn.Module, graph: Data) -> torch.Tensor:
    """
    Procecss a PyG data instance into a ESMProtein, then to structure tokens
    ESM structure encoder only uses the N, CA, C:
    https://github.com/evolutionaryscale/esm/blob/3e7acde90a110659720741c09df2f40089a99fd1/esm/models/vqvae.py#L301
    Note: OpenFold ordering is the same as the ESM3 ordering for the backbone atoms
    """
    # Shape: (L, 3, 3)
    coords = graph.coords[:, :3, :]
    # Shape: (L,), True if a residue has coordinates for all 3 backbone atoms
    coord_mask = graph.coord_mask[:, :3].all(dim=1)
    # Fill in nan for unavailable coordinates
    coords = torch.where(coord_mask.view(-1, 1, 1), coords, np.nan)
    protein = ESMProtein(coordinates=coords)
    protein_tensor = model.encode(protein)
    return protein_tensor.structure


def save_esm_tokens_for_all_structures(
    df: pd.DataFrame,
    input_dir: str,
    output_dir: str,
    num_workers: int = 32,
    use_cache: bool = True,
    max_seq_len: int = 1024,
):
    """
    Args:
        df: Output from proteina data processing pipeline that contains all
            the entry information for a particular processing settings
            with file names like:
            df_pdb_f0.0005_minl50_maxl1000_mtprotein_etdiffractionEM_minoNone_maxo10_minr0.0_maxr5.0_hl_rl_rnsrTrue_rpuTrue_l_rcuFalse.csv
    """
    # Load ESM3
    import warnings
    from huggingface_hub import login

    warnings.simplefilter(action="ignore", category=FutureWarning)
    login(token=os.environ["HF_TOKEN"])
    model = ESM3.from_pretrained("esm3_sm_open_v1", device=torch.device("cuda"))

    pdb_codes = df["pdb"].tolist()
    # Check if 'chain' column exists in the DataFrame
    if "chain" in df.columns:
        chains = df["chain"].tolist()
        file_names = [f"{pdb}_{chain}" for pdb, chain in zip(pdb_codes, chains)]
    else:
        chains = None
        file_names = [f"{pdb}" for pdb in pdb_codes]

    # Get dataset object for loading torch geometric objects
    dataset = PDBDataset(
        pdb_codes=pdb_codes,
        chains=chains,
        data_dir=input_dir,
        in_memory=False,
        file_names=file_names,
        num_workers=num_workers,
    )

    valid_file_names = []
    for idx, data in enumerate(tqdm(dataset)):
        fname = file_names[idx]
        output_fpath = Path(output_dir) / f"{fname}.pt"
        if output_fpath.exists() and use_cache:
            logger.info(f"{fname} exists in {output_dir}, skipping")
        else:
            if len(data) > max_seq_len:
                logger.info(f"{fname} is too long, skipping")
            tokens = pyg_to_esm_structure_tokens(model=model, graph=data)
            torch.save(tokens, output_fpath)
            valid_file_names.append(fname)

    # Write the list of file names
    write_list(output_list=valid_file_names, output_path=output_dir / "file_names.txt")


##### Datamodules for training fold classifier with ESM structure tokens #####


class ESMStructureTokensCATHLabelsDataset(Dataset):
    """
    Dataset of ESM structure tokens paired with CATH labels
    """

    def __init__(
        self,
        file_names: List[str],
        cath_label_transform: CATHLabelTransform,
        data_dir: Optional[str] = None,
        in_memory: bool = False,
        num_workers: int = 64,
        device=torch.device("cpu"),
    ):
        """
        Args:
            file_names (List[str]): List of file names for the structures to load.
            data_dir (str, optional): Path to the data directory. Defaults to None.
            in_memory (bool, optional): Whether to load data into memory. Defaults to False.
            num_workers (int, optional): How many workers to use for data loading. Defaults to 64.
            cath_root_dir (str, optional): Root directory for CATH data. Defaults to None.
            device (torch.device, optional): Device to load tensors to. Defaults to CPU.
        """
        self.data_dir = Path(data_dir) if data_dir else Path(".")
        self.in_memory = in_memory
        self.file_names = file_names
        self.num_workers = num_workers
        self.sequence_id_to_idx = None
        self.cath_label_transform = cath_label_transform
        self.device = device

        # Cache data in memory if requested
        self.cached_data = {}
        if self.in_memory:
            for idx in range(len(self)):
                id = self.file_names[idx]
                self.cached_data[idx] = {
                    "tokens": torch.load(
                        self.data_dir / f"{id}.pt", weights_only=False
                    ).to(self.device),
                    "labels": self.cath_label_transform(id=id),
                }

    def __len__(self):
        return len(self.file_names)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, List[str]]:
        """Return tokens and CATH labels for a given index.

        Args:
            idx (int): Index to retrieve.

        Returns:
            tuple(tokens, cath_labels): Structure tokens and corresponding CATH labels.
        """
        if self.in_memory and idx in self.cached_data:
            return self.cached_data[idx]["tokens"], self.cached_data[idx]["labels"]

        # Load structure tokens
        id = self.file_names[idx]
        tokens = torch.load(self.data_dir / f"{id}.pt", weights_only=False).to(
            self.device
        )

        # Get CATH labels
        labels = self.cath_label_transform(id=id)

        return tokens, labels


def create_mapping_cath_code_to_label(cath_code_dir: str = data_dir / "pdb_raw"):
    """Create cath label vocabulary for C, A, T levels."""
    mapping_file = os.path.join(cath_code_dir, "cath_label_mapping.pt")
    if os.path.exists(mapping_file):
        class_mapping = torch.load(mapping_file, weights_only=False)
    else:
        raise IOError(f"{mapping_file} does not exist...")
    return class_mapping


def create_mapping_label_to_cath_code(cath_code_dir: str = data_dir / "pdb_raw"):
    """Create mapping from cath label to cath code"""
    mapping_file = os.path.join(cath_code_dir, "cath_label_mapping.pt")
    if os.path.exists(mapping_file):
        class_mapping = torch.load(mapping_file, weights_only=False)
    else:
        raise IOError(f"{mapping_file} does not exist...")

    reverse_mapping = dict()
    for level in CATH_ALL_LEVELS:
        reverse_mapping[level] = {
            v: k
            for k, v in zip(class_mapping[level].keys(), class_mapping[level].values())
        }
    return reverse_mapping


def get_cath_code_of_level(cath_code: str, level: str) -> str:
    """
    Extract a particular level of a cath code
    Example: if cath_code is 2.60.40:
        level = T will return 2.60.40
        level = A will return 2.60
        level = C will return 2
    """
    parts = cath_code.split(".")
    if level == "C":
        assert len(parts) >= 1, f"cath code {cath_code} does not have level C"
        return parts[0]
    elif level == "A":
        assert len(parts) >= 2, f"cath code {cath_code} does not have level A"
        return f"{parts[0]}.{parts[1]}"
    elif level == "T":
        assert len(parts) >= 3, f"cath code {cath_code} does not have level T"
        return f"{parts[0]}.{parts[1]}.{parts[2]}"
    else:
        raise NotImplementedError(f"level={level}")


def get_label_for_cath_code(
    cath_code: str, cath_code_to_label_mapping: dict = None
) -> list[int]:
    """
    Convert a CATH code string to a list of integers representing labels.

    Args:
        cath_code: A string containing the CATH code (e.g., "2.60.40", "2.60", or "2")

    Returns:
        A list of integers representing the labels for each level (C, A, T)
    """
    if cath_code_to_label_mapping is None:
        cath_code_to_label_mapping = create_mapping_cath_code_to_label()

    # Initialize the result with null labels
    labels = [CATH_LABEL_NULL_IDX] * 3

    if cath_code is None:
        return labels

    # Split the input code by '.' to get individual level values
    parts = cath_code.split(".")

    # Process Class level (C)
    if len(parts) >= 1:
        c_code = parts[0]
        labels[0] = cath_code_to_label_mapping["C"][c_code]

    # Process Architecture level (A)
    if len(parts) >= 2:
        a_code = f"{parts[0]}.{parts[1]}"
        labels[1] = cath_code_to_label_mapping["A"][a_code]

    # Process Topology level (T)
    if len(parts) >= 3:
        t_code = f"{parts[0]}.{parts[1]}.{parts[2]}"
        t_label = cath_code_to_label_mapping["T"][t_code]
        # Gearnet's output dimension and the number of unique T-level labels
        # don't match exactly. Labels < 1336 are kept as-is; labels >= 1336
        # are treated as null.
        if t_label >= 1336:
            t_label = CATH_LABEL_NULL_IDX
        labels[2] = t_label

    return labels


def setup_cath_frequency_groups(
    len_cath_codes=None, output_fpath=data_dir / "cath_code_frequency_groups.pkl"
):
    """
    Set up frequency groups for each CATH level
    Used for stratifying generation tasks and reclassification metrics
    """
    logger.info("Counting occurrence of cath class to form frequency groups")
    if len_cath_codes is None:
        length_cath_distribution_file = (
            data_dir / "metric_factory/features/D_FS_afdb_cath_codes.pth"
        )
        logger.info(
            f"Loading length distribution file from {length_cath_distribution_file}"
        )
        with open(length_cath_distribution_file, "rb") as f:
            len_cath_codes = torch.load(f, weights_only=False)

    # C-level always has the same grouping
    class_frequency_groups = {
        "C": {
            "mainly_alpha": ["1"],
            "mainly_beta": ["2"],
            "mixed_alpha_beta": ["3"],
            "other": ["4", "5"],
        },
        "A": {
            "common": [],  # >500K samples
            "regular": [],  # 10K-500K samples
            "rare": [],  # <10K samples
        },
        "T": {
            "common": [],  # >100K samples
            "regular": [],  # 5K-100K samples
            "rare": [],  # <5K samples
        },
    }

    # If we have len_cath_codes, compute frequency for A and T levels
    if len_cath_codes is not None:
        # Count occurrences of each CATH code
        a_counts = defaultdict(int)
        t_counts = defaultdict(int)

        for _, cath_codes in len_cath_codes:
            for cath_code in cath_codes:
                # Extract A and T level codes
                parts = cath_code.split(".")

                a_code = f"{parts[0]}.{parts[1]}"
                a_counts[a_code] += 1

                t_code = f"{parts[0]}.{parts[1]}.{parts[2]}"
                t_counts[t_code] += 1

        # Group A-level classes by frequency
        for a_code, count in a_counts.items():
            if count > 500000:
                class_frequency_groups["A"]["common"].append(a_code)
            elif count > 10000:
                class_frequency_groups["A"]["regular"].append(a_code)
            else:
                class_frequency_groups["A"]["rare"].append(a_code)

        # Group T-level classes by frequency
        for t_code, count in t_counts.items():
            if count > 100000:
                class_frequency_groups["T"]["common"].append(t_code)
            elif count > 5000:
                class_frequency_groups["T"]["regular"].append(t_code)
            else:
                class_frequency_groups["T"]["rare"].append(t_code)

    logger.info("------Frequency group sizes-------")
    for level in ["A", "T"]:
        for class_type in ["common", "regular", "rare"]:
            classes = class_frequency_groups[level][class_type]
            logger.info(f"Level {level}, {class_type}: # codes = {len(classes)}")
    logger.info("------Frequency group sizes-------")

    if output_fpath is not None:
        logger.info(f"Caching class frequency group to {output_fpath}")
        with open(output_fpath, "wb") as f:
            pickle.dump(class_frequency_groups, f)

    return class_frequency_groups


class ESMStructureTokensCATHLabelsCollator:
    def __init__(
        self,
        device: torch.device = torch.device("cpu"),
        cath_code_dir=data_dir / "pdb_raw",
    ):
        self.device = device
        self.cath_code_to_label_mapping = create_mapping_cath_code_to_label(
            cath_code_dir
        )
        self.parse_cath_labels = partial(
            get_label_for_cath_code,
            cath_code_to_label_mapping=self.cath_code_to_label_mapping,
        )

    def __call__(self, batch):
        """
        Custom collate function for batching ESM structure tokens with variable lengths
        and their corresponding CATH codes.

        Args:
            batch: List of (tokens, cath_codes) tuples.
                Each `cath_codes` is a list with length being the number of
                cath codes of a protein

        Returns:
            Dictionary with batched tokens, attention masks, and labels.
        """
        tokens_list, cath_code_list = zip(*batch)
        # Use the first element to check if cath_code_list is list[list[str]]
        # or list[str]
        sample_has_multiple_cath_codes = isinstance(cath_code_list[0], list)

        # Pad sequences to the same length
        padded_tokens = pad_sequence(
            tokens_list, batch_first=True, padding_value=STRUCTURE_PAD_TOKEN
        )

        # Create attention masks (1 for real tokens, 0 for padding)
        attention_mask = (padded_tokens != STRUCTURE_PAD_TOKEN).long()

        # Process CATH labels
        if sample_has_multiple_cath_codes:
            # If each sample has a list of cath codes
            # sample one cath code for training
            sampled_cath_codes = []
            for cath_codes in cath_code_list:
                if isinstance(cath_codes, list):
                    idx = random.randint(0, len(cath_codes) - 1)
                    sampled_cath_codes.append(cath_codes[idx])
        else:
            assert isinstance(
                cath_code_list[0], str
            ), "cath_code_list should either of list[list[str]] or list[str]"
            sampled_cath_codes = cath_code_list

        # Convert cath codes to labels, format as tensor, shape (B, 3)
        sampled_cath_labels = torch.tensor(
            [
                self.parse_cath_labels(cath_code=cath_code)
                for cath_code in sampled_cath_codes
            ]
        )

        if sample_has_multiple_cath_codes:
            # If each sample has multiple cath codes
            # Convert the all domains catch codes to labels
            # Shape: (B, num_label, 3)
            all_domain_labels = [
                [self.parse_cath_labels(cath_code) for cath_code in cath_codes]
                for cath_codes in cath_code_list
            ]
        else:
            # Shape: list[str], used for evaluation
            # I know this is confusing... but I want to use this collator in both
            # training (where each sample can have multiple labels)
            # and for evaluating generated structures (where each sample always
            # have one label)
            all_domain_labels = cath_code_list

        return {
            "tokens": padded_tokens.to(self.device),
            "attention_mask": attention_mask.to(self.device),
            "labels": sampled_cath_labels.to(self.device),
            "all_domain_labels": all_domain_labels,
        }


class PyGCATHLabelsCollator:
    def __init__(
        self,
        device: torch.device = torch.device("cpu"),
        cath_code_dir=data_dir / "pdb_raw",
    ):
        self.device = device
        self.cath_code_to_label_mapping = create_mapping_cath_code_to_label(
            cath_code_dir
        )
        self.parse_cath_labels = partial(
            get_label_for_cath_code,
            cath_code_to_label_mapping=self.cath_code_to_label_mapping,
        )

    def __call__(self, batch):
        """
        Custom collate function for batching PyG graphs and their corresponding CATH codes.

        Args:
            batch: List of (graph, cath_code) tuples.
                cath_codes is one string, since this collator is only going to be
                used for evaluation where each structure will be associated with
                one cath label

        Returns:
            labels: Shape (B, 3) tensors
        """
        graphs, cath_codes = zip(*batch)
        labels = torch.tensor(
            [self.parse_cath_labels(cath_code=cath_code) for cath_code in cath_codes]
        )
        # PyG's DataLoader will handle the batching of graphs
        return Batch.from_data_list(graphs), labels, cath_codes


class ESMStructureTokensCATHLabelsDataModule(pl.LightningDataModule):
    """
    PyTorch Lightning DataModule for ESM structure tokens with CATH labels.
    """

    def __init__(
        self,
        data_dir: str,
        file_names: List[str] = None,
        train_file_names: List[str] = None,
        val_file_names: List[str] = None,
        test_file_names: List[str] = None,
        batch_size: int = 32,
        num_workers: int = 1,
        in_memory: bool = False,
        val_split: float = 0.1,
        test_split: float = 0.1,
        cath_root_dir: Path = data_dir / "cathdata",
        seed: int = 42,
        device: torch.device = torch.device("cpu"),
        output_dir: str = None,
    ):
        """
        Args:
            data_dir (str): Directory with the structure token files.
            file_names (List[str], optional): List of all file names. If provided along with
                val_split and test_split, the data will be split accordingly.
            train_file_names (List[str], optional): List of training file names.
            val_file_names (List[str], optional): List of validation file names.
            test_file_names (List[str], optional): List of test file names.
            batch_size (int, optional): Batch size. Defaults to 32.
            num_workers (int, optional): Number of workers for data loading. Defaults to 4.
            in_memory (bool, optional): Whether to load data into memory. Defaults to False.
            val_split (float, optional): Validation split ratio. Defaults to 0.1.
            test_split (float, optional): Test split ratio. Defaults to 0.1.
            cath_root_dir (str, optional): Root directory for CATH data.
            seed (int, optional): Random seed for reproducibility. Defaults to 42.
            output_dir (str, optional): Directory to write the split output if provided
        """
        super().__init__()
        self.data_dir = Path(data_dir)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.in_memory = in_memory
        self.val_split = val_split
        self.test_split = test_split
        self.seed = seed
        self.cath_label_transform = CATHLabelTransform(root_dir=cath_root_dir)
        self.collate_fn = ESMStructureTokensCATHLabelsCollator(device=device)
        self.output_dir = Path(output_dir) if output_dir else None

        # Set random seed for reproducibility
        pl.seed_everything(seed)

        if file_names is not None:
            self.file_names = file_names
            self.train_file_names = None
            self.val_file_names = None
            self.test_file_names = None
        else:
            self.file_names = None
            self.train_file_names = train_file_names
            self.val_file_names = val_file_names
            self.test_file_names = test_file_names

    def setup(self, stage: Optional[str] = None):
        """
        Set up the datasets for the given stage.

        Args:
            stage (str, optional): Stage to set up ('fit', 'validate', 'test').
        """
        # If file_names is provided, split the data
        if self.file_names is not None:
            # Get class information for each file
            file_to_classes = self._get_file_class_mapping()

            # Perform class-aware random split
            self.train_file_names, self.val_file_names, self.test_file_names = (
                self._simple_class_aware_split(file_to_classes)
            )
        if self.output_dir:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            if self.train_file_names is not None:
                write_list(
                    self.train_file_names, self.output_dir / "train_file_names.txt"
                )
            if self.val_file_names is not None:
                write_list(self.val_file_names, self.output_dir / "val_file_names.txt")
            if self.test_file_names is not None:
                write_list(
                    self.test_file_names, self.output_dir / "test_file_names.txt"
                )

        # Set up datasets for each stage
        if stage == "fit" or stage is None:
            self.train_dataset = ESMStructureTokensCATHLabelsDataset(
                file_names=self.train_file_names,
                data_dir=self.data_dir,
                in_memory=self.in_memory,
                num_workers=self.num_workers,
                cath_label_transform=self.cath_label_transform,
            )

            self.val_dataset = ESMStructureTokensCATHLabelsDataset(
                file_names=self.val_file_names,
                data_dir=self.data_dir,
                in_memory=self.in_memory,
                num_workers=self.num_workers,
                cath_label_transform=self.cath_label_transform,
            )

        if stage == "test" or stage is None:
            self.test_dataset = ESMStructureTokensCATHLabelsDataset(
                file_names=self.test_file_names,
                data_dir=self.data_dir,
                in_memory=self.in_memory,
                num_workers=self.num_workers,
                cath_label_transform=self.cath_label_transform,
            )

    def _get_file_class_mapping(self):
        """
        Create a mapping from files to their classes (C, A, T levels).

        Returns:
            Dict[str, List[str]]: Dictionary mapping file names to their CATH classes.
        """
        # Create a temporary dataset to access labels
        temp_dataset = ESMStructureTokensCATHLabelsDataset(
            file_names=self.file_names,
            data_dir=self.data_dir,
            in_memory=False,
            num_workers=1,
            cath_label_transform=self.cath_label_transform,
        )

        # Map files to classes
        file_to_classes = {}
        for idx, file_name in enumerate(self.file_names):
            # Get labels for this file
            _, labels = temp_dataset[idx]

            # Skip files without any labels
            if len(labels) == 0:
                continue

            # Store classes for this file
            file_classes = []
            for label in labels:
                if label is None:
                    continue
                parts = label.split(".")
                if len(parts) >= 3:  # We need at least C.A.T components
                    file_classes.extend(
                        [
                            parts[0],  # Class (C)
                            f"{parts[0]}.{parts[1]}",  # Architecture (C.A)
                            f"{parts[0]}.{parts[1]}.{parts[2]}",  # Topology (C.A.T)
                        ]
                    )

            if file_classes:
                file_to_classes[file_name] = file_classes

        return file_to_classes

    def _simple_class_aware_split(self, file_to_classes):
        """
        Perform a randomized split while ensuring each class has at least one example in the test set.

        Args:
            file_to_classes (Dict[str, List[str]]): Mapping of file names to their classes.

        Returns:
            Tuple[List[str], List[str], List[str]]: Lists of file names for train, val, and test sets.
        """
        random.seed(self.seed)

        # Create reverse mapping from classes to files
        class_to_files = defaultdict(list)
        for file_name, classes in file_to_classes.items():
            for class_name in classes:
                class_to_files[class_name].append(file_name)

        # Ensure test set has at least one example per class
        test_files = set()
        for class_name, files in class_to_files.items():
            if files:  # If this class has any files
                # Randomly select one file for this class
                selected_file = random.choice(files)
                test_files.add(selected_file)

        # Calculate total sizes based on split ratios
        total_files = len(self.file_names)
        desired_test_size = max(len(test_files), int(self.test_split * total_files))
        desired_val_size = int(self.val_split * total_files)

        # Get remaining files that aren't already in the test set
        remaining_files = [f for f in self.file_names if f not in test_files]
        random.shuffle(remaining_files)

        # Add more files to test set if needed
        additional_test_files_needed = desired_test_size - len(test_files)
        if additional_test_files_needed > 0 and remaining_files:
            test_files.update(remaining_files[:additional_test_files_needed])
            remaining_files = remaining_files[additional_test_files_needed:]

        # Create validation set
        val_files = set(remaining_files[:desired_val_size])

        # Create training set from remaining files
        train_files = set(remaining_files[desired_val_size:])

        # Convert to lists and shuffle
        train_files_list = list(train_files)
        val_files_list = list(val_files)
        test_files_list = list(test_files)
        random.shuffle(train_files_list)
        random.shuffle(val_files_list)
        random.shuffle(test_files_list)

        return train_files_list, val_files_list, test_files_list

    def train_dataloader(self):
        """
        Get the train dataloader.

        Returns:
            DataLoader: Train dataloader.
        """
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            collate_fn=self.collate_fn,
            pin_memory=True,
            persistent_workers=True,
        )

    def val_dataloader(self):
        """
        Get the validation dataloader.

        Returns:
            DataLoader: Validation dataloader.
        """
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=self.collate_fn,
            pin_memory=True,
            persistent_workers=True,
        )

    def test_dataloader(self):
        """
        Get the test dataloader.

        Returns:
            DataLoader: Test dataloader.
        """
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=self.collate_fn,
            pin_memory=True,
        )


def analyze_dataset_class_distribution(
    data_dir: str,
    file_names: List[str],
    cath_root_dir: Path,
    batch_size: int = 32,
    num_workers: int = 1,
    in_memory: bool = False,
    val_split: float = 0.1,
    test_split: float = 0.1,
    seed: int = 42,
):
    """
    Analyze the class distribution of a dataset across train/val/test splits.
    
    Args:
        data_dir: Directory with structure token files
        file_names: List of all file names
        cath_root_dir: Root directory for CATH data
        batch_size: Batch size for data loading
        num_workers: Number of workers for data loading
        in_memory: Whether to load data into memory
        val_split: Validation split ratio
        test_split: Test split ratio
        seed: Random seed for reproducibility
        
    Returns:
        Dictionary containing class distribution statistics for each split
    """
    # Create data module to get the splits
    data_module = ESMStructureTokensCATHLabelsDataModule(
        data_dir=data_dir,
        file_names=file_names,
        batch_size=batch_size,
        num_workers=num_workers,
        in_memory=in_memory,
        val_split=val_split,
        test_split=test_split,
        cath_root_dir=cath_root_dir,
        seed=seed,
    )
    
    # Setup the data module to get the splits
    data_module.setup()
    
    # Get the split file names
    train_files = data_module.train_file_names
    val_files = data_module.val_file_names
    test_files = data_module.test_file_names
    
    # Analyze each split
    train_stats = _analyze_split_class_distribution(
        data_module.cath_label_transform, train_files
    )
    val_stats = _analyze_split_class_distribution(
        data_module.cath_label_transform, val_files
    )
    test_stats = _analyze_split_class_distribution(
        data_module.cath_label_transform, test_files
    )
    
    # Compile results
    results = {
        "train": train_stats,
        "val": val_stats,
        "test": test_stats,
        "total_samples": {
            "train": len(train_files),
            "val": len(val_files),
            "test": len(test_files)
        }
    }
    
    return results


def _analyze_split_class_distribution(
    cath_label_transform: CATHLabelTransform,
    file_names: List[str],
) -> Dict[str, Dict[str, int]]:
    """
    Analyze class distribution for a single split.
    
    Args:
        cath_label_transform: CATH label transform object
        file_names: List of file names in the split
        
    Returns:
        Dictionary with class counts for each CATH level
    """
    # Initialize counters for each CATH level
    c_counts = Counter()
    a_counts = Counter()
    t_counts = Counter()
    
    # Count classes for each file
    for file_name in file_names:
        labels = cath_label_transform(id=file_name)
        
        for label in labels:
            if label is None:
                continue
                
            parts = label.split(".")
            
            # Count Class level (C)
            if len(parts) >= 1:
                c_counts[parts[0]] += 1
                
            # Count Architecture level (A)
            if len(parts) >= 2:
                a_code = f"{parts[0]}.{parts[1]}"
                a_counts[a_code] += 1
                
            # Count Topology level (T)
            if len(parts) >= 3:
                t_code = f"{parts[0]}.{parts[1]}.{parts[2]}"
                t_counts[t_code] += 1
    
    return {
        "C": dict(c_counts),
        "A": dict(a_counts),
        "T": dict(t_counts)
    }


def save_class_distribution_stats(
    stats: Dict,
    output_path: Path,
):
    """
    Save class distribution statistics to a JSON file.
    
    Args:
        stats: Dictionary containing class distribution statistics
        output_path: Path where to save the JSON file
    """
    # Ensure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Save to JSON
    with open(output_path, 'w') as f:
        json.dump(stats, f, indent=2)
    
    logger.info(f"Class distribution statistics saved to {output_path}")


def main():
    """Main function with support for both dataset creation and analysis modes."""
    parser = argparse.ArgumentParser(description="CATH Dataset Tools")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["create_dataset", "analyze_dataset"],
        default="create_dataset",
        help="Mode to run: create_dataset or analyze_dataset"
    )
    
    args = parser.parse_args()
    
    if args.mode == "create_dataset":
        # Original dataset creation logic
        fold_classifier_data_dir = data_dir / "fold_classifier"
        df = pd.read_csv(
            fold_classifier_data_dir
            / "df_pdb_f1.0_minl50_maxl1000_mtprotein_etdiffractionEM_minoNone_maxo10_minr0.0_maxr5.0_hl_rl_rnsrTrue_rpuTrue_lcath_code_rcuTrue.csv"
        )
        save_esm_tokens_for_all_structures(
            df=df,
            input_dir=fold_classifier_data_dir,
            output_dir=fold_classifier_data_dir / "esm_structure_tokens",
        )
        
    elif args.mode == "analyze_dataset":
        # Dataset analysis mode - use same defaults as train_fold_classifier.py
        data_dir_path = data_dir / "fold_classifier"
        file_list_path = data_dir_path / "esm_structure_tokens" / "file_names.txt"
        cath_root_dir_path = data_dir / "cathdata"
        
        # Read file names
        file_names = read_list(file_list_path)
        
        # Analyze dataset
        logger.info("Analyzing dataset class distribution...")
        stats = analyze_dataset_class_distribution(
            data_dir=str(data_dir_path),
            file_names=file_names,
            cath_root_dir=cath_root_dir_path,
            val_split=0.1,  # Same as train_fold_classifier.py default
            test_split=0.1,  # Same as train_fold_classifier.py default
            seed=42,  # Same as train_fold_classifier.py default
        )
        
        # Save statistics
        output_path = data_dir_path / "class_distribution_stats.json"
        save_class_distribution_stats(stats, output_path)
        
        # Print summary
        logger.info("Dataset Analysis Summary:")
        for split_name, split_stats in [("Train", stats["train"]), ("Val", stats["val"]), ("Test", stats["test"])]:
            logger.info(f"{split_name} set:")
            for level in ["C", "A", "T"]:
                num_classes = len(split_stats[level])
                total_samples = sum(split_stats[level].values())
                logger.info(f"  Level {level}: {num_classes} classes, {total_samples} total samples")


if __name__ == "__main__":
    main()
