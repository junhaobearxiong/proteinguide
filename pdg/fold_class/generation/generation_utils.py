import torch
import torch.nn as nn
import torch_geometric
import torch_geometric.data
from pathlib import Path
import numpy as np
import torch.nn.functional as F
import os
import py3Dmol
import matplotlib.colors as mcolors
from tqdm import tqdm
from typing import Callable, Dict, List, Any, Optional
import random
from collections import defaultdict
import pickle
from loguru import logger
import json

from proteinfoundation.utils.ff_utils.pdb_utils import write_prot_to_pdb
from graphein_utils.graphein_utils import protein_to_pyg
from openfold.np.residue_constants import resname_to_idx
from proteinfoundation.utils.constants import PDB_TO_OPENFOLD_INDEX_TENSOR

from esm.sdk.api import ESMProteinTensor, ESMProtein
from esm.utils.constants.esm3 import STRUCTURE_PAD_TOKEN, STRUCTURE_MASK_TOKEN

from pdg.fold_class.utils.globals import (
    VQVAE_VOCAB_SIZE,
    data_dir,
    CATH_ALL_LEVELS,
    CATH_LABEL_NULL_IDX,
)
from pdg.fold_class.datasets.cath_dataset import (
    ESMStructureTokensCATHLabelsDataModule,
    create_mapping_cath_code_to_label,
)
from pdg.fold_class.models.fold_classifier import CATHMetrics, CATHClassifier
from pdg.fold_class.models.train_fold_classifier_per_class import (
    CATHClassifierPerClass,
)
from pdg.utils.fm_utils import sample_xt


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def get_token_fold_classifier_predictions(
    token_classifier: nn.Module,
    tokens: torch.Tensor | list[torch.Tensor],
    argmax: bool = False,
) -> dict[str, torch.Tensor]:
    """
    Get prediction for each level

    Args:
        tokens: Shape (B, D) if batched or list[tensor(L,)] if unbatched

    Returns:
        Prediction for each of key in [C, A, T] level
            If argmax = True, each of shape (B,)
            Else, each of shape (B, num_classes)
    """
    if isinstance(tokens, list):
        tokens = nn.utils.rnn.pad_sequence(
            tokens, batch_first=True, padding_value=STRUCTURE_PAD_TOKEN
        )
    device = next(token_classifier.parameters()).device
    with torch.no_grad():
        if len(tokens.shape) == 3:
            # One-hot encoded
            attention_mask = tokens.argmax(dim=-1) != STRUCTURE_PAD_TOKEN
        else:
            attention_mask = tokens != STRUCTURE_PAD_TOKEN

        predictions = token_classifier(
            tokens=tokens.to(device), attention_mask=attention_mask.to(device)
        )
    if argmax:
        predictions = {
            level: preds.argmax(dim=1) for level, preds in predictions.items()
        }

    return predictions


def compute_accuracies_on_test_set(
    token_classifier,
    test_file_names: list[str],
    input_data_dir: str = data_dir / "fold_classifier" / "esm_structure_tokens",
    noisy_input_eval: bool = False,
):
    """
    Evaluate accuraries on C, A, T levels on the test set
    Compute both micro and macro averaged accuracies (as reported in Proteina Appendix G)
    When a sample as multiple labels (for multiple domains), a prediction is
    considered correct is it matches any of the labels

    Args:
        eval_on_noisy_input: If True, for every sample x0, sample t ~ Unif(0, 1)
            xt ~ p(xt | x0), then evaluate p(y | xt)
    """
    # Load test set
    test_dm = ESMStructureTokensCATHLabelsDataModule(
        data_dir=input_data_dir, test_file_names=test_file_names, num_workers=0
    )
    test_dm.setup("test")
    logger.info(f"Test size: {len(test_dm.test_dataset)}")
    test_loader = test_dm.test_dataloader()

    one_hot_input = hasattr(token_classifier.encoder, "one_hot_linear")

    cath_metrics = CATHMetrics()
    for batch in tqdm(test_loader):
        tokens = batch["tokens"]
        all_domain_labels = batch["all_domain_labels"]

        # The tokens should not already have MASK
        assert STRUCTURE_MASK_TOKEN not in tokens
        if noisy_input_eval:
            batch_size = tokens.shape[0]
            t = torch.rand((batch_size,)).to(tokens.device)
            # Note: for simplicity, BOS and EOS can also be noised, which we might not want
            tokens = sample_xt(
                x1=tokens,
                t=t,
                mask_idx=STRUCTURE_MASK_TOKEN,
                pad_idx=STRUCTURE_PAD_TOKEN,
            )

        if one_hot_input:
            # Check if model takes one-hot encoded input
            tokens = F.one_hot(tokens, num_classes=VQVAE_VOCAB_SIZE).float()

        # Get predictions on test set
        predictions = get_token_fold_classifier_predictions(
            token_classifier=token_classifier, tokens=tokens
        )
        # Only compute the metrics based on all domain labels
        cath_metrics.update_domain_metrics(
            predictions=predictions, domain_labels=all_domain_labels
        )

    # Compute overall metrics
    metrics_results = cath_metrics.compute()
    return {"metrics": metrics_results, "loader": test_loader}


def esm_structure_tokens_to_pyg(
    esm_model, tokens: torch.Tensor, output_dir: str, output_name: str
) -> torch_geometric.data.Data:
    """
    Convert ESM structure tokens to PyG data object
    Mostly so we can feed it Gearnet for re-classification
    """
    output_dir = Path(output_dir)
    device = next(esm_model.parameters()).device

    # Decode structure tokens into atom37 coordinates
    # These should only have N, CA, C, O coordinates
    # Other coordinates are inf
    protein_tensor = ESMProteinTensor(structure=tokens.to(device))
    protein = esm_model.decode(protein_tensor)

    # Put plddt in the bfactor. This is not necessary, just in case we need it later on
    # Need to expand for every atom in each residue
    plddt_as_bfactors = protein.plddt.numpy()[:, np.newaxis].repeat(repeats=37, axis=1)

    # Save the coordinates to a pdb file in a temporary directory
    # so we can use the same processing function from proteina
    # `write_prot_to_pdb` uses atom37_mask = np.sum(np.abs(prot_pos), axis=-1) > 1e-7
    # to determine if an atom has a coordinate
    # By default, esm fills invalid positions with inf, we reset these to nan
    coords = protein.coordinates.numpy()
    mask_pos = coords == np.inf
    coords[mask_pos] = np.nan

    temp_pdb_dir = output_dir / "temp_pdb"
    temp_pdb_dir.mkdir(exist_ok=True, parents=True)
    pdb_fpath = write_prot_to_pdb(
        prot_pos=coords,
        file_path=str(temp_pdb_dir / f"{output_name}.pdb"),
        b_factors=plddt_as_bfactors,
    )

    # Get PyG object
    fill_value_coords = 1e-5
    graph = protein_to_pyg(
        path=pdb_fpath, fill_value_coords=fill_value_coords, store_bfactor=True
    )
    # Add additional information
    # from https://github.com/NVIDIA-Digital-Bio/proteina/blob/15e5b5e2935a5f4d81e32dd4987a903eef352bcb/proteinfoundation/datasets/pdb_data.py#L634
    graph.id = output_name
    coord_mask = graph.coords != fill_value_coords
    graph.coord_mask = coord_mask[..., 0]
    graph.residue_type = torch.tensor(
        [resname_to_idx[residue] for residue in graph.residues]
    ).long()
    graph.database = "pdb"
    graph.bfactor_avg = torch.mean(graph.bfactor, dim=-1)
    graph.residue_pdb_idx = torch.tensor(
        [int(s.split(":")[2]) for s in graph.residue_id], dtype=torch.long
    )
    graph.seq_pos = torch.arange(graph.coords.shape[0]).unsqueeze(-1)

    # Reorder coords to be in OpenFold and not PDB convention
    # to align with proteina model format
    graph.coords = graph.coords[:, PDB_TO_OPENFOLD_INDEX_TENSOR, :]
    graph.coord_mask = graph.coord_mask[:, PDB_TO_OPENFOLD_INDEX_TENSOR]
    return graph.to(device)


def batch_structure_tokens_to_graphs(
    esm_model,
    tokens: torch.Tensor | list[torch.Tensor],
    output_dir: str,
    device: torch.device = torch.device("cuda"),
):
    # Create output directory if it doesn't exist
    output_dir = Path(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    if not isinstance(tokens, list):
        # Get sequence lengths from tokens themselves
        lengths = (tokens != STRUCTURE_PAD_TOKEN).sum(dim=1)
        # Unpad the sequences based on their actual lengths
        tokens_list = nn.utils.rnn.unpad_sequence(
            tokens, lengths=lengths, batch_first=True
        )
    else:
        tokens_list = tokens

    # Process each example in the batch
    graphs = []
    for idx, sample_tokens in enumerate(tokens_list):
        # Generate a unique name for each graph
        output_name = f"graph_{idx}"

        # Convert tokens to graph using the ESM structure model
        graph = esm_structure_tokens_to_pyg(
            esm_model=esm_model,
            tokens=sample_tokens,
            output_dir=output_dir,
            output_name=output_name,
        )

        # Make sure each graph knows which batch element it belongs to
        num_nodes = graph.coords.shape[0]
        batch_idx = torch.full(
            (num_nodes,), fill_value=idx, dtype=torch.long, device=device
        )
        graph.batch = batch_idx

        # Store the graph for potential further processing
        graphs.append(graph)

    batch = torch_geometric.data.Batch.from_data_list(graphs)
    return batch


def get_gearnet_predictions(
    gearnet: torch.nn.Module,
    batch_graph: torch_geometric.data.batch,
    argmax: bool = False,
) -> dict[str, torch.Tensor]:
    """
    Get Gearnet predictions of a set of structure tokens converted to batched graph

    Returns:
        Prediction for each of key in [C, A, T] level
            If argmax = True, each of shape (B,)
            Else, each of shape (B, num_classes)
    """
    predictions = gearnet(batch_graph)
    if argmax:
        predictions = {
            key[-1]: preds.argmax(dim=1)
            for key, preds in predictions.items()
            if "pred" in key
        }
    else:
        predictions = {
            key[-1]: preds for key, preds in predictions.items() if "pred" in key
        }
    return predictions


def visualize_structures(coords_list: list[torch.Tensor]):
    # Set up a colormap for different proteins
    colors = list(mcolors.TABLEAU_COLORS.values())

    # Calculate number of rows and columns for the grid
    num_structures = len(coords_list)
    num_cols = 5
    num_rows = (num_structures + num_cols - 1) // num_cols  # Ceiling division

    # Create the viewer with appropriate dimensions
    view = py3Dmol.view(
        width=1000, height=300 * num_rows, viewergrid=(num_rows, num_cols)
    )

    for i, coords in enumerate(coords_list):
        if i >= num_structures:
            break

        # Calculate row and column for this structure
        row = i // num_cols
        col = i % num_cols

        # Convert coordinates to protein chain
        protein_chain = ESMProtein(coordinates=coords).to_protein_chain()

        # Get protein length
        protein_length = coords.shape[0]

        # Add the model to the viewer
        view.addModel(protein_chain.to_pdb_string(), "pdb", viewer=(row, col))

        # Use a different color for each protein
        color = colors[i % len(colors)]
        view.setStyle({"cartoon": {"color": color}}, viewer=(row, col))

        # Add a title showing the protein length
        view.addLabel(
            f"Length: {protein_length}",
            {
                "position": {"x": 0, "y": 0, "z": -20},
                "backgroundColor": "lightgray",
                "fontColor": "black",
                "fontSize": 14,
            },
            viewer=(row, col),
        )

    # Set consistent view for all proteins
    view.zoomTo()

    # Add animation for a rotating view (optional)
    view.animate({"loop": "forward", "reps": 1})

    return view


def load_structure_token_fold_classifier(
    ckpt_path: str,
    device: torch.device = torch.device("cuda"),
    one_hot_encode_input: bool = False,
    per_class: bool = False,
):
    """
    Load a trained fold classifier that takes as input ESM structure tokens
    """
    # Load the checkpoint
    ckpt = torch.load(ckpt_path, weights_only=False, map_location=device)

    # Initialize module with hyperparameters
    hparams = ckpt["hyper_parameters"]
    if not per_class:
        model = CATHClassifier(**hparams)
    else:
        model = CATHClassifierPerClass(**hparams)

    # Load weights
    model.load_state_dict(ckpt["state_dict"])

    if one_hot_encode_input:
        # Create a wrapper for the encoder
        original_encoder = model.encoder

        class OneHotEncoderWrapper(nn.Module):
            def __init__(self, original):
                super().__init__()
                self.original = original
                # Create embedding-equivalent linear layer
                self.one_hot_linear = nn.Linear(
                    VQVAE_VOCAB_SIZE, hparams["d_model"], bias=False
                )
                # Copy weights from the original embedding
                self.one_hot_linear.weight.data = (
                    original.token_embedding.weight.data.T.clone()
                )

                # Copy all other attributes from the original encoder
                for name, attr in original.__dict__.items():
                    if name != "token_embedding" and not name.startswith("_"):
                        setattr(self, name, attr)

            def forward(self, tokens, attention_mask):
                """
                Forward method that accepts one-hot encoded inputs
                """
                batch_size, seq_len, vocab_size = tokens.size()

                # Limit sequence length
                if seq_len > self.original.max_seq_length:
                    tokens = tokens[:, : self.original.max_seq_length, :]
                    attention_mask = attention_mask[:, : self.original.max_seq_length]
                    seq_len = self.original.max_seq_length

                # Apply linear transformation
                x = self.one_hot_linear(tokens)  # [batch_size, seq_len, d_model]

                # Add position embeddings
                x = x + self.original.pos_embedding[:, :seq_len, :]

                # Convert attention mask to transformer format
                padding_mask = attention_mask == 0

                # Apply transformer encoder
                encoded = self.original.transformer_encoder(
                    x, src_key_padding_mask=padding_mask
                )

                return encoded

        # Replace the encoder with our wrapper
        model.encoder = OneHotEncoderWrapper(original_encoder)

    return model.eval().to(device)


def get_token_fold_classifier_log_prob(
    token_classifier: nn.Module,
    tokens: torch.Tensor,
    labels: torch.Tensor,
    batch_size: int = 128,
    device: torch.device = torch.device("cuda"),
    sum_level: bool = False,
) -> torch.Tensor:
    """
    Calculate the log probability of labels given the structure tokens

    Example: If label is y=([{c}.{a}.{CATH_LABEL_NULL_IDX})
    If sum_level = True, lp(y | x) = lp(C=c | x) + lp(A={c.a} | x)
    Else, lp(y | x) = lp(A={c.a})

    Args:
        tokens: Shape (N, D) or (N, D, S), the current structure tokens
        labels: Shape (N, 3), the desired conditional label for each sample
    """
    num_samples = tokens.shape[0]
    if batch_size > num_samples:
        batch_size = num_samples

    all_ll = []
    for i in range(0, num_samples, batch_size):
        batch_tokens = tokens[i : i + batch_size].to(device)
        batch_labels = labels[i : i + batch_size].to(device)
        # Get model predictions for all levels
        if len(batch_tokens.shape) == 3:
            # One-hot encoded
            attention_mask = batch_tokens.argmax(dim=-1) != STRUCTURE_PAD_TOKEN
        else:
            attention_mask = batch_tokens != STRUCTURE_PAD_TOKEN

        # Dict[str, torch.Tensor]
        predictions = token_classifier(batch_tokens, attention_mask)
        batch_ll = torch.zeros(batch_tokens.shape[0]).to(device)
        for j, level in enumerate(CATH_ALL_LEVELS):
            level_pred = predictions[level]  # Shape (B, num_classes)
            level_labels = batch_labels[:, j]  # Shape (B,)
            # Log likelihood is the negative cross entropy, shape (B,)
            level_ll = -F.cross_entropy(
                level_pred,
                level_labels,
                ignore_index=CATH_LABEL_NULL_IDX,
                reduction="none",
            )
            # Shape (B,), True for sample that has a valid label for this level
            valid_level_labels = level_labels != CATH_LABEL_NULL_IDX
            if sum_level:
                # Increment the log likelihood for this level
                batch_ll[valid_level_labels] += level_ll[valid_level_labels]
            else:
                # If a more specific level is available, use this level instead
                batch_ll[valid_level_labels] = level_ll[valid_level_labels]
        all_ll.append(batch_ll)
    all_ll = torch.cat(all_ll, dim=0)
    return all_ll


def get_fold_class_predictor_log_prob_func(
    noisy_classifier,
    labels: torch.Tensor,
    batch_size: int = 128,
    sum_level: bool = False,
) -> Callable:
    # Define predictor_log_prob
    predictor_log_prob = lambda xt, t: get_token_fold_classifier_log_prob(
        token_classifier=noisy_classifier,
        tokens=xt,
        labels=labels,
        batch_size=batch_size,
        sum_level=sum_level,
    )
    return predictor_log_prob


class FoldClassGenDataset:
    """
    Dataset that handles length distributions for CATH code-conditioned generation.
    Simplified to focus on just mapping CATH codes to appropriate lengths.
    """

    # Length bucketing parameters
    bucket_min_len = 50
    bucket_max_len = 274
    bucket_step_size = 25

    def __init__(
        self,
        length_cath_distribution_file: str,
        max_batch_size: int = 16,
        seed: int = 42,
        cath_code_frequency_groups_file: str = data_dir
        / "fold_classifier"
        / "selected_cath_codes.json",
    ):
        """
        Initialize the dataset with length-CATH code distribution data.
        If need to sample cath code, sample according the frequency groups

        Args:
            length_cath_distribution_file: Path to the file containing (length, cath_codes) pairs
            max_batch_size: Maximum batch size for generation
        """
        self.seed = seed
        self.max_batch_size = max_batch_size

        # Load length-CATH code distribution
        with open(length_cath_distribution_file, "rb") as f:
            self.len_cath_codes = torch.load(f, weights_only=False)

        # Build length and CATH code distributions
        self.cath_codes_given_len_bucket, self.len_bucket_given_cath_codes = (
            self._bucketize()
        )

        # Cache the mapping from cath code to labels
        self.cath_code_to_label_mapping = create_mapping_cath_code_to_label()

        # Cache the frequency groups
        if cath_code_frequency_groups_file.endswith(".json"):
            with open(cath_code_frequency_groups_file, "r") as f:
                self.cath_code_frequency_groups = json.load(f)
        elif cath_code_frequency_groups_file.endswith(".pkl"):
            with open(cath_code_frequency_groups_file, "rb") as f:
                self.cath_code_frequency_groups = pickle.load(f)
        else:
            raise ValueError(
                f"Unsupported file extension for cath_code_frequency_groups_file: {cath_code_frequency_groups_file}"
            )

    def _bucketize(self):
        """Build length buckets for CATH codes and vice versa."""
        bucket = list(
            range(self.bucket_min_len, self.bucket_max_len, self.bucket_step_size)
        )
        cath_codes_given_len_bucket = [[] for _ in range(len(bucket))]
        _len_bucket_given_cath_codes = defaultdict(set)

        for _len, codes in self.len_cath_codes:
            if len(codes) == 0:
                continue

            bucket_idx = (_len - self.bucket_min_len) // self.bucket_step_size
            bucket_idx = min(bucket_idx, len(bucket) - 1)  # Boundary cutoff
            bucket_idx = max(bucket_idx, 0)

            # Record all possible CATH codes for each bucket
            cath_codes_given_len_bucket[bucket_idx].append(codes)

            # Record all possible length buckets for each CATH code
            for code in codes:
                parts = code.split(".")

                # Add C level (e.g., "2")
                if len(parts) >= 1:
                    c_code = parts[0]
                    _len_bucket_given_cath_codes[c_code].add(bucket_idx)

                # Add A level (e.g., "2.40")
                if len(parts) >= 2:
                    a_code = f"{parts[0]}.{parts[1]}"
                    _len_bucket_given_cath_codes[a_code].add(bucket_idx)

                # Add T level (e.g., "2.40.70")
                if len(parts) >= 3:
                    t_code = f"{parts[0]}.{parts[1]}.{parts[2]}"
                    _len_bucket_given_cath_codes[t_code].add(bucket_idx)

        len_bucket_given_cath_codes = {}
        for k, v in _len_bucket_given_cath_codes.items():
            len_bucket_given_cath_codes[k] = tuple(v)

        return cath_codes_given_len_bucket, len_bucket_given_cath_codes

    def sample_lengths_for_cath_code(self, cath_code: str, n_samples: int) -> List[int]:
        """
        Sample protein lengths according to the empirical length distribution for a CATH code.

        Args:
            cath_code: CATH code to sample lengths for (e.g., "2.40.70")
            n_samples: Number of lengths to sample

        Returns:
            List of sampled lengths
        """
        if cath_code not in self.len_bucket_given_cath_codes:
            raise ValueError(
                f"CATH code {cath_code} not found in the distribution data"
            )

        # Create local RNG to ensure consistent results
        local_random = random.Random(self.seed)

        lengths = []
        for _ in range(n_samples):
            bucket_idx = local_random.choice(
                self.len_bucket_given_cath_codes[cath_code]
            )
            length = self.bucket_min_len + bucket_idx * self.bucket_step_size
            lengths.append(length)

        return lengths

    def prepare_batches_for_generation(
        self,
        cath_codes: List[str],
        samples_per_code: List[int],
        fixed_length: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Prepare batches for generation based on specified CATH codes and sample counts.
        Groups proteins by length for efficient batched generation.

        Args:
            cath_codes: List of CATH codes to generate
            samples_per_code: List of numbers of samples to generate per CATH code
            fixed_length: If provided, use this sequence length for all samples in this
                request. If None, lengths are sampled from the empirical distribution.

        Returns:
            List of batch dictionaries with keys:
                - nres: Tensor of sequence lengths
                - cath_code: List of CATH codes (one per sample)
        """
        # Validate fixed_length if provided
        if fixed_length is not None:
            if not isinstance(fixed_length, int) or fixed_length <= 0:
                raise ValueError(
                    f"fixed_length must be a positive int, got {fixed_length}"
                )
            if fixed_length < self.bucket_min_len or fixed_length > self.bucket_max_len:
                logger.warning(
                    f"fixed_length={fixed_length} is outside empirical bucket range "
                    f"[{self.bucket_min_len}, {self.bucket_max_len}]. Proceeding anyway."
                )
            # Note: do not snap to bucket grid; only log if off-grid
            if (fixed_length - self.bucket_min_len) % self.bucket_step_size != 0:
                logger.info(
                    f"fixed_length={fixed_length} is not aligned to bucket step size "
                    f"{self.bucket_step_size} from start {self.bucket_min_len}."
                )

        # Sample or set lengths for each CATH code
        all_lengths = []
        all_codes = []

        for code, n_samples in zip(cath_codes, samples_per_code):
            if fixed_length is not None:
                lengths = [fixed_length] * n_samples
            else:
                lengths = self.sample_lengths_for_cath_code(code, n_samples)
            all_lengths.extend(lengths)
            all_codes.extend([code] * n_samples)

        # Group by length
        length_to_codes = defaultdict(list)
        for length, code in zip(all_lengths, all_codes):
            length_to_codes[length].append(code)

        # Create batches
        batches = []
        for length, codes in length_to_codes.items():
            # Split into batches of max_batch_size
            for i in range(0, len(codes), self.max_batch_size):
                batch_codes = codes[i : i + self.max_batch_size]
                batch = {
                    "nres": torch.tensor([length] * len(batch_codes)),
                    "cath_code": batch_codes,
                }
                batches.append(batch)

        return batches

    def get_random_cath_codes(self, level: str, num_codes: int) -> List[str]:
        """Get random cath codes at the specified level, excluding untrained classes for level T"""
        if level not in ["C", "A", "T"]:
            raise ValueError(f"Invalid level: {level}. Must be one of C, A, T")

        logger.info(f"Sampling {num_codes} cath codes for each group of level {level}")
        sampled_codes = []

        # Create local RNG to ensure consistent results
        local_random = random.Random(self.seed)

        for group, available_codes in self.cath_code_frequency_groups[level].items():
            filtered_codes = available_codes

            # Filter out T level classes not in training data
            if level == "T":
                # Exclude T level classes with indices >= 1336 which aren't in the classifier training
                filtered_codes = [
                    code
                    for code in available_codes
                    if self.cath_code_to_label_mapping["T"].get(code, 1336) < 1336
                ]

            if num_codes > len(filtered_codes):
                logger.warning(
                    f"Requested {num_codes} codes but only {len(filtered_codes)} are available at level {level}"
                )
                sample_size = len(filtered_codes)
            else:
                sample_size = num_codes

            codes = local_random.sample(filtered_codes, sample_size)
            logger.info(f"Level {level}, {group}, cath codes: {codes}")
            sampled_codes.extend(codes)

        return sampled_codes

    def get_all_cath_codes(self, level: str) -> list[str]:
        """Get all cath codes for a specificed level"""
        if level not in ["C", "A", "T"]:
            raise ValueError(f"Invalid level: {level}. Must be one of C, A, T")
        all_codes = []
        # Include all codes for all frequency groups at this level
        for _, codes in self.cath_code_frequency_groups[level].items():
            all_codes.extend(codes)

        if level == "T":
            # Exclude T level classes with indices >= 1336 which aren't in the classifier training
            all_codes = [
                code
                for code in all_codes
                if self.cath_code_to_label_mapping["T"].get(code, 1336) < 1336
            ]
        logger.info(
            f"Get all cath code for level {level}, # cath codes = {len(all_codes)}"
        )
        return all_codes


def tokens_to_pdb(
    esm_model,
    tokens: torch.Tensor,
    output_path: str,
):
    """
    Convert ESM structure tokens to a PDB file.

    Args:
        esm_model: ESM structure model that can decode tokens
        tokens: Structure tokens to decode
        output_path: Path to save the PDB file
    """
    # Ensure tokens are on the correct device
    device = next(esm_model.parameters()).device
    tokens = tokens.to(device)

    # Decode structure tokens into atom37 coordinates
    protein_tensor = ESMProteinTensor(structure=tokens)
    protein = esm_model.decode(protein_tensor)
    # To convert to pdb file, need a sequence, fill with ALA
    protein.sequence = "".join(["A" for _ in range(len(protein))])
    protein.to_pdb(output_path)
