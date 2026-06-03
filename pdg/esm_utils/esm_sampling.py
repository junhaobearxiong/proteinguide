"""
Wrapper functions for sampling with ESM
"""

import attr
import torch
from typing import Callable
import torch.nn as nn
import torch.nn.functional as F
from collections import defaultdict
import numpy as np
from tqdm import tqdm

from esm.utils import generation
from esm.sdk.api import (
    LogitsConfig,
    ESMProtein,
    GenerationConfig,
    ESMProteinError,
    ESMProteinTensor,
)
from esm.utils.constants.esm3 import (
    STRUCTURE_MASK_TOKEN,
    STRUCTURE_PAD_TOKEN,
    STRUCTURE_BOS_TOKEN,
    STRUCTURE_EOS_TOKEN,
    SEQUENCE_MASK_TOKEN,
)
from esm.utils.types import FunctionAnnotation
from esm.tokenization import InterProQuantizedTokenizer
from pdg.fold_class.utils.globals import VQVAE_VOCAB_SIZE
from pdg.utils import flow_matching_sampling, flow_matching_sampling_with_constraints
from pdg.esm_utils.globals import ESM3_ALPHABET_SIZE

device = "cuda" if torch.cuda.is_available() else "cpu"


def esm_if_fm_sample(
    model,
    coords,
    num_samples=100,
    dt=0.01,
    x1_temp=0.1,
    stochasticity=0.0,
    predictor_log_prob=None,
    guide_temp=1.0,
    use_tag=True,
    use_cfg=False,
    gamma=1.0,
    batch_size=100,
    wt_protein_chain=None,
    **kwargs,
):
    """
    Main entry function for flow-matching sampling of ESM for inverse folding
    Wrapper function for sampling ESM inverse folding with rate matrix

    Returns:
        proteins (List[ESMProtein])
        tokens (List[torch.tensor])
    """

    # Check the input coords is already in ESM3's expected atom37 formats
    if coords.shape[-1] != 3 or coords.shape[-2] != 37:
        raise ValueError(
            "The last two dimensions of `coords` should be 37 and 3",
            f"following the atom37 positions, but is instead {coords.shape}",
        )

    if wt_protein_chain is not None:
        assert len(wt_protein_chain) == coords.shape[0]

    # Define input tokens for the batch input
    # Encode the coordinates into a ESMProtein object to feed in model
    # Note: this will also create the structure tokens
    # This also adds <cls> and <eos>
    batch_input_tokens = [
        model.encode(ESMProtein(coordinates=coords)) for _ in range(batch_size)
    ]
    # Assumes sequence length is uniform across the batch.
    input_tokens = batch_input_tokens[0]
    D = len(input_tokens)

    # Define wrapper denoising function that works for a batch
    if not use_cfg:
        denoising_model_func_raw = lambda xt, t: esm_if_forward(
            model, xt, batch_input_tokens
        )
    else:
        denoising_model_func_raw = lambda xt, t: (
            gamma * esm_if_forward(model, xt, batch_input_tokens)
            + (1 - gamma) * esm_if_forward(model, xt, batch_input_tokens, seq_only=True)
        )

    def denoising_model_func(xt, t):
        xt[:, 0] = 0  # Set first position to <cls>
        xt[:, -1] = 2  # Set last position to <eos>
        logits = denoising_model_func_raw(xt, t)
        logits[:, 0, 0] = 0.0  # Set <cls> to 0
        logits[:, 0, 1:] = -float("inf")  # Mask out rest
        logits[:, -1, 0] = 0.0  # Set <eos> to 0
        logits[:, -1, 1:] = -float("inf")  # Mask out rest
        logits[:, 1:-1, 0:4] = -float("inf")  # Mask out special tokens
        logits[:, 1:-1, 24:] = -float(
            "inf"
        )  # Mask out <mask> and non-standard amino acids
        return logits

    # Call fm_utils sampling
    samples = flow_matching_sampling(
        num_samples=num_samples,
        denoising_model=denoising_model_func,
        S=ESM3_ALPHABET_SIZE,
        D=D,
        device=device,
        dt=dt,
        mask_idx=SEQUENCE_MASK_TOKEN,
        batch_size=batch_size,
        stochasticity=stochasticity,
        x1_temp=x1_temp,
        predictor_log_prob=predictor_log_prob,
        guide_temp=guide_temp,
        use_tag=use_tag,
        **kwargs,
    )

    # True for residues with missing coordinates
    missing_residues = coords.isnan().all(dim=(1, 2))  # Shape (L,)
    sampled_proteins = dict(proteins=[], tokens=[])
    for i in range(num_samples):
        # Copy the input tokens to initialize the other attributes
        sampled_tokens = attr.evolve(input_tokens)
        # Copy the sampled sequence to the sequence track
        setattr(
            sampled_tokens, "sequence", torch.tensor(samples[i].flatten(), dtype=int)
        )
        if len(sampled_tokens.sequence) != D:
            print(f"Skip sample {i} due to length mismatch..")
            continue

        if missing_residues.any():
            assert wt_protein_chain is not None
            # If there are missing coordinates, fill in the missing residues
            # with wildtype residues
            imputed_sequence = torch.zeros_like(sampled_tokens.sequence)
            for i, residue in enumerate(sampled_tokens.sequence):
                if i == 0 or i == sampled_tokens.sequence.shape[0] - 1:
                    # Special tokens are set later
                    continue
                else:
                    # The sampled sequences has <cls> and <eos>
                    # so wt_protein_chain is 2 residues shorter
                    index_orig = i - 1
                    if missing_residues[index_orig]:
                        wt_residue = wt_protein_chain.sequence[index_orig]
                        # Convert character to token
                        imputed_sequence[i] = model.tokenizers.sequence.get_vocab()[
                            wt_residue
                        ]
                    else:
                        imputed_sequence[i] = residue
            sampled_tokens.sequence = imputed_sequence

        # Set special tokens
        sampled_tokens.sequence[0] = model.tokenizers.sequence.cls_token_id  # type: ignore
        sampled_tokens.sequence[-1] = model.tokenizers.sequence.eos_token_id  # type: ignore

        # Store the tokens and protein object of each sample separately
        sampled_proteins["tokens"].append(sampled_tokens.sequence)
        # try:
        # sampled_tokens.sequence += 4 # ESM has 4 special tokens before the amino acids
        if torch.any(sampled_tokens.sequence == 32):
            raise ValueError("Mask token found in the sampled sequence after FM end!")
        protein_sequence = model.decode(sampled_tokens)
        sampled_proteins["proteins"].append(protein_sequence)

    sampled_proteins["tokens"] = torch.vstack(sampled_proteins["tokens"])
    return sampled_proteins


def esm_inverse_fold(
    model,
    coords,
    num_samples=100,
    x1_temp=1.0,
    num_steps=100,
    batch_size=100,
    wt_protein_chain=None,
):
    """
    Run ESM with the inverse folding prompt with default API
    Generates num_samples in batches of size batch_size
    """

    # Check the input coords is already in ESM3's expected atom37 formats
    if coords.shape[-1] != 3 or coords.shape[-2] != 37:
        raise ValueError(
            "The last two dimensions of `coords` should be 37 and 3",
            f"following the atom37 positions, but is instead {coords.shape}",
        )

    if wt_protein_chain is not None:
        assert len(wt_protein_chain) == coords.shape[0]
    seq_len = coords.shape[0]
    samples = dict(proteins=[], tokens=[])

    for start_idx in tqdm(range(0, num_samples, batch_size)):
        end_idx = min(start_idx + batch_size, num_samples)
        current_batch_size = end_idx - start_idx

        # Allow ESM3 to use the structure tokens to make comparison consistent
        configs = [
            GenerationConfig(
                track="sequence",
                num_steps=min(
                    num_steps, seq_len
                ),  # With no remasking, we can at most take L steps, ESM also enforces this
                temperature=x1_temp,
                schedule="cosine",
                top_p=1.0,
                condition_on_coordinates_only=False,
            )
            for _ in range(current_batch_size)
        ]
        prompts = [ESMProtein(coordinates=coords) for _ in range(current_batch_size)]
        proteins = model.batch_generate(prompts, configs)

        # True for residues with missing coordinates
        missing_residues = coords.isnan().all(dim=(1, 2))  # Shape (L,)

        for protein in proteins:
            if isinstance(protein, ESMProteinError):
                # If generation errored out, continue
                continue
            if missing_residues.any():
                assert wt_protein_chain is not None
                # If there are missing coordinates, fill in the missing residues
                # with wildtype residues
                imputed_sequence = []
                for i, residue in enumerate(protein.sequence):
                    if missing_residues[i]:
                        imputed_sequence.append(wt_protein_chain.sequence[i])
                    else:
                        imputed_sequence.append(residue)
                protein.sequence = "".join(imputed_sequence)
            samples["proteins"].append(protein)
            samples["tokens"].append(model.encode(protein).sequence)

    samples["tokens"] = torch.vstack(samples["tokens"])
    return samples


def esm_if_forward(model, xt, input_tokens, seq_only=False):
    """
    Wrapper function for a forward pass of ESM as an inverse folding model
    The function takes in xt (indices of a partially masked sequence)
    and the structure we want to condition on
    Returns the predicted logits for the unmasked sequence

    Args:
        model: ESM3
        xt (torch.tensor): Partially masked sequence, shape (B, D)
        input_tokens (ESMProteinTensor): model.encode(ESMProtein(coordinates=coords))
    Returns:
        logits (torch.tensor): Output logits of the predicted clean sequence
            shape (B, D, S)
    """
    tokenizers = model.tokenizers

    # Make a copy of inputs for all tracks
    sampled_tokens = [attr.evolve(tokens) for tokens in input_tokens]
    device = sampled_tokens[0].device

    # Batch inputs
    sequence_lengths = [len(tokens) for tokens in sampled_tokens]
    batched_tokens = generation._stack_protein_tensors(
        sampled_tokens, sequence_lengths, tokenizers, device
    )

    # Set sequence track
    xt_copy = xt.clone()
    # Set the special tokens. Assumes uniform sequence length across the batch
    # (no trailing padding).
    xt_copy[..., 0] = tokenizers.sequence.cls_token_id  # type: ignore
    xt_copy[..., -1] = tokenizers.sequence.eos_token_id  # type: ignore
    # Set the sequence track to the current state
    setattr(batched_tokens, "sequence", xt_copy)
    if seq_only:
        setattr(batched_tokens, "structure", None)
        setattr(batched_tokens, "secondary_structure", None)
        setattr(batched_tokens, "function", None)
        setattr(batched_tokens, "residue_annotations", None)
        setattr(batched_tokens, "coordinates", None)
        setattr(batched_tokens, "potential_sequence_of_concern", None)

    # Forward pass
    # We only need the sequence logits
    forward_output = model.logits(batched_tokens, LogitsConfig(sequence=True))
    # Only need to go up to vocab size
    logits = forward_output.logits.sequence[..., : model.tokenizers.sequence.vocab_size]
    # logits[..., 1] = -float("inf")  # Mask out special tokens
    # but leave cls/eos
    # logits[..., 3] = -float("inf")  # Mask out special tokens
    # logits[..., 24:] = -float("inf")  # Mask out special tokens and non-standard amino acids
    # logits = forward_output.logits.sequence[..., 4:24] # Only the standard amino acids
    # logits = torch.concat([logits, forward_output.logits.sequence[..., 32:33]], dim=-1) # Add the mask token
    return logits


def _initialize_structure_tokens_with_length(
    batch_lengths: torch.Tensor, device: torch.device = torch.device("cuda")
) -> list[ESMProteinError]:
    """
    Initialize a list of structure tokens with specific lengths
    """
    # Initialize the structure tokens to be MASK at the positions corresponding
    # to the protein length
    input_tokens_list = [
        torch.full((l,), STRUCTURE_MASK_TOKEN).to(device) for l in batch_lengths
    ]
    # Add BOS and EOS
    input_tokens_list = [
        F.pad(tokens, (1, 0), value=STRUCTURE_BOS_TOKEN) for tokens in input_tokens_list
    ]
    input_tokens_list = [
        F.pad(tokens, (0, 1), value=STRUCTURE_EOS_TOKEN) for tokens in input_tokens_list
    ]
    # Convert to ESMProteinTensor, batch
    input_tokens_list = [
        ESMProteinTensor(structure=tokens) for tokens in input_tokens_list
    ]
    return input_tokens_list


def esm_structure_default_sample(
    model,
    batch_lengths: torch.Tensor,
    num_samples: int = 10,
    x1_temp: float = 0.7,
    return_decoded_tokens: bool = True,
):
    """
    Default ESM sampling for backbone structures

    Args:
        batch_lengths: Shape (B,), specify the length of the generated proteins for each
            sample in a batch
    """
    batch_size = batch_lengths.shape[0]
    max_seq_length = batch_lengths.max().item()
    outputs = defaultdict(list)

    for idx in range(0, num_samples, batch_size):
        # Use num_steps = max length. Proteina Appendix P claims L * 3 / 2,
        # but ESM3 only allows num_steps <= L.
        configs = [
            GenerationConfig(
                track="structure",
                num_steps=max_seq_length,
                temperature=x1_temp,
                schedule="cosine",
                top_p=1.0,
            )
            for _ in range(batch_size)
        ]
        prompts = _initialize_structure_tokens_with_length(
            batch_lengths=batch_lengths, device=device
        )
        protein_tensors = model.batch_generate(prompts, configs)
        for i, protein_tensor in enumerate(protein_tensors):
            tokens = protein_tensor.structure
            outputs["structure_tokens"].append(tokens)
            outputs["lengths"].append(batch_lengths[i])
            if return_decoded_tokens:
                protein = model.decode(ESMProteinTensor(structure=tokens))
                outputs["coords"].append(protein.coordinates)
                outputs["plddt"].append(protein.plddt)
                outputs["ptm"].append(protein.ptm)

    return outputs


def esm_structure_forward(model, xt: torch.Tensor):
    """
    Wrapper function for a forward pass of ESM3 for the structure tokens track
    Returns the predicted logits for the unmasked structure tokens

    Args:
        model: ESM3
        xt (torch.tensor): Partially masked structure, shape (B, D)
    Returns:
        logits (torch.tensor): Output logits of the predicted clean structure tokens
            shape (B, D, S)
    """
    B, D = xt.shape
    # Convert to ESMProteinTensor, batch
    input_tokens_list = [ESMProteinTensor(structure=xt[i]) for i in range(B)]
    # Shape (B,)
    batch_lengths = (xt != STRUCTURE_PAD_TOKEN).sum(dim=1)
    batch_input_tokens = generation._stack_protein_tensors(
        input_tokens=input_tokens_list,
        sequence_lengths=batch_lengths.tolist(),
        tokenizers=model.tokenizers,
        device=xt.device,
    )
    # Structure track output size is 4096
    forward_output = model.logits(batch_input_tokens, LogitsConfig(structure=True))
    logits = forward_output.logits.structure
    # Add dummy positions for 5 special tokens BOS, EOS, MASK, PAD, CHAIN_BREAK
    # so we never transition into these
    # They happen to be in the last 5 positions of the vocab
    logits = torch.cat([logits, torch.full((B, D, 5), -np.inf).to(xt.device)], dim=-1)
    return logits


def esm_structure_fm_sample(
    model,
    batch_lengths: torch.Tensor,
    num_samples: int = 100,
    dt: float = 0.01,
    x1_temp: float = 1.0,
    stochasticity: float = 0.0,
    predictor_log_prob: Callable | None = None,
    guide_temp: float = 1.0,
    use_tag: bool = True,
    batch_size: int = 100,
    device: torch.device = torch.device("cuda"),
    return_decoded_tokens: bool = True,
    **kwargs,
) -> dict[str, torch.Tensor]:
    """
    Main entry function for flow-matching sampling of ESM for backbone structure
    by generating structure tokens in the structure track.

    Allows for variable length sequences in a batch via the argument `batch_lengths`.
    (In practice, one can sample the lengths according to the data distribution)

    We deal with the special tokens BOS, EOS and PAD by providing a ESMProteinTensor
    object with the appropriate lengths (with special tokens added) to the `x1_cond`
    argument of `flow_matching_sampling_with_constraints(constraint_type="cond_inputs")`,
    which is a function that performs flow matching with partially fixed input
    (the fixed region are those that are not masked in `x1_cond`). The fixed positions
    will never be masked or remasked during sampling, hence will remain the same.

    Args:
        batch_lengths: Shape (B,), specify the length of the generated proteins for each
            sample in a batch
    """
    if batch_size != len(batch_lengths):
        batch_size = len(batch_lengths)

    input_tokens_list = _initialize_structure_tokens_with_length(
        batch_lengths=batch_lengths, device=device
    )
    batch_input_tokens = generation._stack_protein_tensors(
        input_tokens=input_tokens_list,
        sequence_lengths=batch_lengths.tolist(),
        tokenizers=model.tokenizers,
        device=device,
    )
    # We fix the BOS, EOS and PAD by providing them as initial inputs
    x1_cond = batch_input_tokens.structure
    max_length = batch_lengths.max().item()

    denoising_model_func = lambda xt, t: esm_structure_forward(model=model, xt=xt)
    # Note: we use x1_cond to specify padding,
    # We don't use the pad_idx argument since it is greater than S
    sampled_tokens = flow_matching_sampling_with_constraints(
        num_samples=num_samples,
        denoising_model=denoising_model_func,
        S=VQVAE_VOCAB_SIZE,  # +5 for BOS, EOS, MASK, PAD, CHAIN_BREAK
        D=max_length + 2,  # +2 for BOS and EOS
        device=device,
        dt=dt,
        mask_idx=STRUCTURE_MASK_TOKEN,
        batch_size=batch_size,
        stochasticity=stochasticity,
        x1_temp=x1_temp,
        predictor_log_prob=predictor_log_prob,
        guide_temp=guide_temp,
        use_tag=use_tag,
        constraint_type="cond_inputs",
        x1_cond=x1_cond,
        is_esm=True,
        **kwargs,
    )

    # Default output type is np.ndarray
    sampled_tokens = torch.from_numpy(sampled_tokens).int().to(device=device)
    # Get lengths for all samples
    all_lengths = (sampled_tokens != STRUCTURE_PAD_TOKEN).sum(dim=1)
    # Unpad the sequences based on their actual lengths
    tokens_list = nn.utils.rnn.unpad_sequence(
        sampled_tokens, lengths=all_lengths, batch_first=True
    )
    # Convert structure tokens to ESMProtein objects
    # Then store the relevant attribute to list
    outputs = defaultdict(list)
    for i, tokens in enumerate(tokens_list):
        outputs["structure_tokens"].append(tokens)
        outputs["lengths"].append(all_lengths[i] - 2)  # -2 for BOS and EOS
        if return_decoded_tokens:
            protein = model.decode(ESMProteinTensor(structure=tokens))
            outputs["coords"].append(protein.coordinates)
            outputs["plddt"].append(protein.plddt)
            outputs["ptm"].append(protein.ptm)

    return outputs


def get_keywords_from_interpro(
    interpro_annotations,
    interpro2keywords=InterProQuantizedTokenizer().interpro2keywords,
):
    """
    Convert InterPro annotations to ESM3-compatible keyword annotations.
    From https://github.com/evolutionaryscale/esm/blob/main/cookbook/tutorials/1_esmprotein.ipynb

    Args:
        interpro_annotations: List of FunctionAnnotation objects with InterPro labels
        interpro2keywords: InterPro to keywords mapping (from InterProQuantizedTokenizer)

    Returns:
        List of FunctionAnnotation objects with ESM3 keyword labels
    """
    keyword_annotations_list = []
    for interpro_annotation in interpro_annotations:
        keywords = interpro2keywords.get(interpro_annotation.label, [])
        keyword_annotations_list.extend(
            [
                FunctionAnnotation(
                    label=keyword,
                    start=interpro_annotation.start,
                    end=interpro_annotation.end,
                )
                for keyword in keywords
            ]
        )
    return keyword_annotations_list


def generate_secondary_structure_from_c_level(length: int, c_level_class: int) -> str:
    """
    Generate secondary structure pattern for given length and CATH C-level class.

    Ensures strict adherence to segment length constraints:
    - Structured segments (H/E): 5-20 residues
    - Gap segments (_): 3-10 residues

    Args:
        length: Protein sequence length
        c_level_class: CATH C-level class (1=alpha, 2=beta, 3=alphabeta)

    Returns:
        Secondary structure string with H/E/_ characters
    """
    if c_level_class not in [1, 2, 3]:
        return None

    # Define structure type based on class
    if c_level_class == 1:  # Alpha
        structure_chars = ["H"]
    elif c_level_class == 2:  # Beta
        structure_chars = ["E"]
    else:  # c_level_class == 3, Alpha-Beta
        structure_chars = ["H", "E"]

    # Handle very short sequences
    if length < 5:
        return "_" * length

    pattern = []
    remaining = length

    # Randomly decide whether to start with structure or gap
    start_with_structure = torch.rand(1).item() > 0.5
    last_was_structure = (
        not start_with_structure
    )  # This ensures we start with the desired type

    while remaining > 0:
        if last_was_structure:
            # Last segment was structure (H/E), now we need gap or check if we can finish
            if remaining <= 10:
                # Remaining length fits in a gap (or close enough), fill with gaps
                pattern.extend(["_"] * remaining)
                break
            else:
                # Sample a gap segment (3-10)
                gap_len = torch.randint(3, 11, (1,)).item()
                pattern.extend(["_"] * gap_len)
                remaining -= gap_len
                last_was_structure = False
        else:
            # Last segment was gap (or we're starting), now we need structure or check if we can finish
            if remaining <= 20 and remaining >= 5:
                # Remaining length fits in a structure, fill with structure
                struct_char = structure_chars[
                    torch.randint(0, len(structure_chars), (1,)).item()
                ]
                pattern.extend([struct_char] * remaining)
                break
            elif remaining < 5:
                # Too short for structure, fill with gaps
                pattern.extend(["_"] * remaining)
                break
            else:
                # Sample a structure segment (5-20)
                struct_len = torch.randint(5, 21, (1,)).item()
                struct_char = structure_chars[
                    torch.randint(0, len(structure_chars), (1,)).item()
                ]
                pattern.extend([struct_char] * struct_len)
                remaining -= struct_len
                last_was_structure = True

    return "".join(pattern)


def _initialize_structure_tokens_with_function_annotations(
    batch_lengths: torch.Tensor,
    batch_function_annotations: list[list[str]],
    batch_c_level_classes: list[int],
    model,
    annotation_is_interpro_tag: bool = True,
    use_secondary_structure_with_function_annotations: bool = False,
) -> list[ESMProteinTensor]:
    """
    Initialize a list of structure tokens with specific lengths, function annotations, and secondary structure

    Args:
        batch_lengths: Tensor of sequence lengths for each sample in the batch
        batch_function_annotations: List of lists of annotation strings, one list per sample
        batch_c_level_classes: List of CATH C-level classes (1, 2, or 3) for each sample
        model: ESM3 model instance
        annotation_is_interpro_tag: If True, annotations are InterPro labels that need conversion to ESM3 keywords.
            If False, annotations are direct ESM3 keywords (backward compatibility).
        use_secondary_structure_with_function_annotations: If True, use secondary structure with function annotations.
            If False, only use function annotations.
    """
    if len(batch_function_annotations) != len(batch_lengths):
        raise ValueError(
            f"Number of function annotation lists ({len(batch_function_annotations)}) "
            f"must match batch size ({len(batch_lengths)})"
        )
    if len(batch_c_level_classes) != len(batch_lengths):
        raise ValueError(
            f"Number of C-level classes ({len(batch_c_level_classes)}) "
            f"must match batch size ({len(batch_lengths)})"
        )

    input_tokens_list = []
    for length, annotations, c_level_class in zip(
        batch_lengths, batch_function_annotations, batch_c_level_classes
    ):
        # Create function annotations spanning the entire sequence
        # Use 1-indexed positions as per FunctionAnnotation spec
        if not annotations:
            # Empty annotation list (e.g., for C/H level codes) - set to None
            func_annotations = None
        elif annotation_is_interpro_tag:
            # Create InterPro annotations first
            interpro_func_annotations = [
                FunctionAnnotation(label=annotation, start=1, end=length.item())
                for annotation in annotations
            ]
            # Convert to ESM3 keywords
            func_annotations = get_keywords_from_interpro(interpro_func_annotations)
        else:
            # Direct ESM3 keywords (backward compatibility)
            func_annotations = [
                FunctionAnnotation(label=annotation, start=1, end=length.item())
                for annotation in annotations
            ]

        # Generate secondary structure pattern based on C-level class
        # Add SSE conditioning if there is no annotation provided (e.g. for C level code)
        # or if use_secondary_structure_with_function_annotations is True
        if use_secondary_structure_with_function_annotations or len(annotations) == 0:
            secondary_structure = generate_secondary_structure_from_c_level(
                length=length.item(), c_level_class=c_level_class
            )
        else:
            secondary_structure = None

        # Create masked sequence - model.encode will handle structure token creation
        sequence = "_" * length.item()

        # Create ESMProtein with function annotations and secondary structure
        protein = ESMProtein(
            sequence=sequence,
            function_annotations=func_annotations,
            secondary_structure=secondary_structure,
        )

        # Encode to get ESMProteinTensor with proper tensor representations
        # model.encode should automatically create appropriate structure tokens since
        # we're not providing coordinates
        protein_tensor = model.encode(protein)

        input_tokens_list.append(protein_tensor)

    return input_tokens_list


def esm_structure_cond_annot_sample(
    model,
    batch_lengths: torch.Tensor,
    batch_function_annotations: list[list[str]],
    batch_c_level_classes: list[int],
    num_samples: int = 10,
    x1_temp: float = 0.7,
    return_decoded_tokens: bool = True,
    annotation_is_interpro_tag: bool = True,
    use_secondary_structure_with_function_annotations: bool = False,
):
    """
    ESM structure sampling conditioned on function annotations and secondary structure

    Similar to esm_structure_default_sample but conditions on function annotations and
    secondary structure patterns based on CATH C-level classes.

    Args:
        model: ESM3 model instance
        batch_lengths: Shape (B,), specify the length of the generated proteins for each
            sample in a batch
        batch_function_annotations: List of lists of annotation strings (one list per sample)
            e.g., [["IPR001227", "IPR003374"], ["IPR000415"]] for InterPro labels
            or [["beta", "barrel"], ["alpha", "helix"]] for direct ESM3 keywords
        batch_c_level_classes: List of CATH C-level classes (1, 2, or 3) for each sample
        num_samples: Number of samples to generate (should equal len(batch_lengths))
        x1_temp: Temperature for sampling
        return_decoded_tokens: Whether to decode structure tokens to coordinates
        annotation_is_interpro_tag: If True, annotations are InterPro labels that need conversion to ESM3 keywords.
                                  If False, annotations are direct ESM3 keywords (backward compatibility).
        use_secondary_structure_with_function_annotations: If True, use secondary structure with function annotations.
            If False, only use function annotations.
    Returns:
        outputs: Dictionary with structure_tokens, lengths, and optionally coords/plddt/ptm
    """
    if len(batch_function_annotations) != len(batch_lengths):
        raise ValueError(
            f"Number of function annotation lists ({len(batch_function_annotations)}) "
            f"must match batch size ({len(batch_lengths)})"
        )
    if len(batch_c_level_classes) != len(batch_lengths):
        raise ValueError(
            f"Number of C-level classes ({len(batch_c_level_classes)}) "
            f"must match batch size ({len(batch_lengths)})"
        )

    batch_size = batch_lengths.shape[0]
    max_seq_length = batch_lengths.max().item()
    outputs = defaultdict(list)

    for idx in range(0, num_samples, batch_size):
        # Use the same approach as esm_structure_default_sample
        configs = [
            GenerationConfig(
                track="structure",
                num_steps=max_seq_length,
                temperature=x1_temp,
                schedule="cosine",
                top_p=1.0,
            )
            for _ in range(batch_size)
        ]

        # Initialize with function annotations and secondary structure instead of just structure tokens
        prompts = _initialize_structure_tokens_with_function_annotations(
            batch_lengths=batch_lengths,
            batch_function_annotations=batch_function_annotations,
            batch_c_level_classes=batch_c_level_classes,
            model=model,
            annotation_is_interpro_tag=annotation_is_interpro_tag,
            use_secondary_structure_with_function_annotations=use_secondary_structure_with_function_annotations,
        )

        protein_tensors = model.batch_generate(prompts, configs)
        for i, protein_tensor in enumerate(protein_tensors):
            tokens = protein_tensor.structure
            outputs["structure_tokens"].append(tokens)
            outputs["lengths"].append(batch_lengths[i])
            if return_decoded_tokens:
                protein = model.decode(ESMProteinTensor(structure=tokens))
                outputs["coords"].append(protein.coordinates)
                outputs["plddt"].append(protein.plddt)
                outputs["ptm"].append(protein.ptm)

    return outputs
