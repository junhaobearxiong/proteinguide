import numpy as np
import torch

from esm.sdk.api import ESMProtein, GenerationConfig, ESMProteinError
from esm.utils.constants.esm3 import CHAIN_BREAK_STR  # This is the '|' character
from esm.utils.structure.aligner import Aligner

device = "cuda" if torch.cuda.is_available() else "cpu"


def format_coords_to_esm3(coords: torch.Tensor, device: str = "cuda") -> torch.Tensor:
    """
    Convert atomic coordinates to ESM3's atom37 encoding format.

    Args:
        coords: Input coordinates tensor of shape (batch_size, n_atoms, 3)
        device: Target device for the output tensor

    Returns:
        Tensor of shape (batch_size, 37, 3) in ESM3's atom37 encoding
    """
    if isinstance(coords, np.ndarray):
        coords = torch.from_numpy(coords)

    batch_size = coords.shape[0]

    # Initialize target tensor directly with correct dtype
    coords_esm = torch.full(
        (batch_size, 37, 3), float("nan"), dtype=torch.float32, device=device
    )

    # Create mapping for atom positions
    # Input indices -> ESM3 indices
    atom_mapping = {
        0: 0,  # N
        1: 1,  # CA
        2: 2,  # C
        3: 4,  # O
    }

    # Convert and copy coordinates in one operation
    coords = coords.to(dtype=torch.float32, device=device)
    for src_idx, tgt_idx in atom_mapping.items():
        coords_esm[:, tgt_idx, :] = coords[:, src_idx, :]

    return coords_esm


def hamming_distance(s1, s2):
    return sum(c1 != c2 for c1, c2 in zip(s1, s2))


def get_sequence(sampled_proteins):
    """
    Get a list of strings for the sampled sequences
    """
    return [s.sequence for s in sampled_proteins]


def pairwise_hamming(seqs, mean=True):
    dists = []
    for i in range(len(seqs) - 1):
        for j in range(i + 1, len(seqs)):
            s1 = seqs[i]
            s2 = seqs[j]
            dist = hamming_distance(s1, s2)
            dists.append(dist)
    dists = np.asarray(dists)
    if mean:
        return dists.mean()
    else:
        return dists


def compute_seq_id(seq1, seq2):
    """
    Compute the sequence identity between two sequences of the same lengths
    as 1 minus the lenghth-normalized hamming distance
    """
    assert len(seq1) == len(seq2)
    return 1 - hamming_distance(seq1, seq2) / len(seq1)


def compute_rmsd(structure_prediction, wt_coords):
    """
    Compute the RMSD to WT for a single predicted structure
    """
    # Convert the generated structure to a back into a ProteinChain object
    structure_prediction_chain = structure_prediction.to_protein_chain()
    wt_protein_chain = ESMProtein(coordinates=wt_coords).to_protein_chain()
    # Align the generated structure to the original structure on all coordinates
    structure_prediction_chain.align(
        wt_protein_chain, target_inds=np.arange(len(wt_protein_chain))
    )
    # Compute RMSD
    rmsd = structure_prediction_chain.rmsd(
        wt_protein_chain, target_inds=np.arange(len(wt_protein_chain))
    )
    return rmsd


def esm_refold(model, sampled_proteins, wt_coords, batch_size=100):
    """
    Refold a batch of sampled proteins with ESM

    Args:
        sampled_proteins (List[ESMProtein])
        wt_coords (torch.tensor): Backbone coordinates of the WT protein
            in Atom37 format
    Returns:
        (List[ESMProtein]): The refold structure of each sample
    """
    outputs = dict(structures=[], rmsds=[])
    for i in range(0, len(sampled_proteins), batch_size):
        # Predict structure for batch
        batch_samples = sampled_proteins[i : i + batch_size]
        prompts = [
            ESMProtein(sequence=batch_samples[j].sequence)
            for j in range(len(batch_samples))
        ]
        # Assume the samples all have the same length
        length = len(batch_samples[0])
        # ESM3 refolding config
        configs = [
            GenerationConfig(
                track="structure",  # We want ESM3 to generate tokens for the structure track
                num_steps=length // 8,
                temperature=0.7,
            )
            for _ in range(len(batch_samples))
        ]
        batch_structures = model.batch_generate(prompts, configs)
        # Iterate over samples in batch to log outputs
        for b in batch_structures:
            outputs["structures"].append(b)
            outputs["rmsds"].append(compute_rmsd(b, wt_coords))
    outputs["rmsds"] = np.array(outputs["rmsds"])
    return outputs


def esm_refold_complex(
    model,
    seqs_dict: dict[str, str],
    batch_size: int = 10,
    temp: float = 0.7,
):
    """
    Refold a batch of sampled complex proteins with ESM using individual chain sequences

    Args:
        seqs_dict (dict[str, list[str]]): Dictionary mapping chain IDs to lists of generated sequences
            Example: {'A': ['MTVEER...', 'MTVEDR...'], 'B': ['KLLVVD...', 'KLLVED...']}
        wt_coords_dict (dict[str, torch.tensor]): Dictionary mapping chain IDs to WT backbone
            coordinates in Atom37 format
    Returns:
        (dict): Dictionary with refolded structures and RMSDs
    """
    pred_structures = []
    chain_ids_ordered = list(seqs_dict.keys())

    # Validate input
    num_samples = None
    for chain_id, sequences in seqs_dict.items():
        if num_samples is None:
            num_samples = len(sequences)
        elif len(sequences) != num_samples:
            raise ValueError(
                f"Number of sequences inconsistent across chains: {num_samples} vs {len(sequences)}"
            )

    if num_samples == 0:
        return pred_structures

    # Process batches of sequences
    for i in range(0, num_samples, batch_size):
        current_batch_size = min(batch_size, num_samples - i)

        # Assemble full sequences with chain breaks for this batch
        batch_full_sequences = []
        for j in range(i, i + current_batch_size):
            # Get the j-th sequence for each chain
            seq_parts = [seqs_dict[chain_id][j] for chain_id in chain_ids_ordered]
            # Join with chain break character
            full_sequence = CHAIN_BREAK_STR.join(seq_parts)
            batch_full_sequences.append(full_sequence)

        # Create prompts with assembled sequences
        prompts = [ESMProtein(sequence=seq) for seq in batch_full_sequences]

        # Determine length for generation steps (excluding chain breaks)
        first_seq = batch_full_sequences[0]
        adjusted_length = len(first_seq.replace(CHAIN_BREAK_STR, ""))

        # ESM3 refolding config
        configs = [
            GenerationConfig(
                track="structure",  # Generate structure track
                num_steps=adjusted_length // 8,
                temperature=temp,
            )
            for _ in range(current_batch_size)
        ]

        # Generate structures
        batch_structures = model.batch_generate(prompts, configs)

        # Process each predicted structure
        for structure in batch_structures:
            if isinstance(structure, ESMProteinError):
                # Store placeholder values for failed generations
                pred_structures.append(None)
                continue

            pred_structures.append(structure)

    return pred_structures


def parse_complex_coords_and_seqs_to_esm_protein(
    bb_coords: dict[str, torch.Tensor],
    wt_seqs: dict[str, str] = None,
    residue_indices_to_fix: dict[str, torch.Tensor] = None,
) -> ESMProtein:
    """
    Helper function to parse the backbone coordinates into a concatenated
    atom37 tensors that can be passed into ESMProtein

    Args:

        residue_indices_to_fix: The indices of the residues we will fix
            (this is imposed on top of the redesign region constraints)
    """
    # Check input types
    if residue_indices_to_fix is not None and wt_seqs is None:
        raise ValueError(
            "wt_seqs needs to be provided if residue_indices_to_fix is not None"
        )

    # Process and concatenate all chain coordinates
    all_coords = []
    chain_lengths = {}
    chain_ids_ordered = list(bb_coords.keys())

    for i, chain_id in enumerate(chain_ids_ordered):
        chain_coords = bb_coords[chain_id]
        if chain_coords.shape[-1] != 3 or chain_coords.shape[-2] != 4:
            raise ValueError(
                f"The last two dimensions of bb_coords for chain {chain_id} should be 4 and 3 "
                f"but is instead {chain_coords.shape}"
            )
        # Convert to atom37 formats
        chain_coords_atom37 = format_coords_to_esm3(chain_coords)
        all_coords.append(chain_coords_atom37)

        if i != len(chain_ids_ordered) - 1:
            # Add dummy coordinate for the chain break position
            all_coords.append(
                torch.full((1, 37, 3), torch.nan).to(chain_coords_atom37.device)
            )

        # Store chain length for later reference
        chain_lengths[chain_id] = len(chain_coords_atom37)

    # Join coordinates into a single tensor
    combined_coords = torch.cat(all_coords, dim=0)

    # Start with fully masked sequences for each chain
    masked_seq_parts = ["_" * chain_lengths[chain_id] for chain_id in chain_ids_ordered]

    # Prepare the combined sequence with appropriate masking
    combined_seqs = []
    # If both wt_seqs and residue_indices_to_fix are provided, we will not mask
    # the positions in residue_indices_to_fix, and will fill them in with wt_seqs
    if wt_seqs is not None and residue_indices_to_fix is not None:
        for i, chain_id in enumerate(chain_ids_ordered):
            # Get wild-type sequence for this chain
            if chain_id not in wt_seqs:
                raise ValueError(
                    f"Wild-type sequence for chain {chain_id} not provided"
                )

            chain_wt_seq = wt_seqs[chain_id]

            # Ensure length matches coordinates
            if len(chain_wt_seq) != chain_lengths[chain_id]:
                raise ValueError(
                    f"Length of wild-type sequence for chain {chain_id} ({len(chain_wt_seq)}) "
                    f"doesn't match number of residues in coordinates ({chain_lengths[chain_id]})"
                )

            # Default to not fix anything
            seq_chars = ["_" for _ in range(len(chain_wt_seq))]

            # If specific residues to fix are provided for this chain, don't mask them
            if chain_id in residue_indices_to_fix:
                for idx in residue_indices_to_fix[chain_id]:
                    if 0 <= idx < len(seq_chars):
                        # Set this position back to wildtype
                        seq_chars[idx] = chain_wt_seq[idx]

            combined_seqs.append("".join(seq_chars))
    else:
        # If not doing selective redesign, use fully masked sequences
        combined_seqs = masked_seq_parts

    # Join with chain break characters
    combined_seq = CHAIN_BREAK_STR.join(combined_seqs)

    protein = ESMProtein(coordinates=combined_coords, sequence=combined_seq)
    return protein


def compute_rmsd_for_complex(
    pred_structures: list[ESMProtein],
    reference_protein: ESMProtein,
):
    """
    Compute RMSD between predicted structures from esm_refold_complex and a reference complex

    Args:
        outputs: Dictionary output from esm_refold_complex containing 'structures' key
        reference_complex: ProteinComplex object representing the reference structure

    Returns:
        Dictionary with original outputs plus calculated RMSD values
    """

    # Convert the backbone coordinate tensors to ESMProtein, then to complex
    reference_complex = reference_protein.to_protein_complex()

    rmsds = []
    # Process each predicted structure
    for i, structure in enumerate(pred_structures):
        if structure is None:
            rmsds.append(float("nan"))
            continue

        # Convert ESMProtein to ProteinComplex
        predicted_complex = structure.to_protein_complex()

        # Align predicted structure to reference and get RMSD
        aligner = Aligner(predicted_complex, reference_complex, only_use_backbone=True)
        aligned_predicted = aligner.apply(predicted_complex)

        # Store the RMSD value
        rmsds.append(float(aligner.rmsd))

    return rmsds
