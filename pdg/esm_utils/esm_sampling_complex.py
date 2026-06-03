import attr
import torch
from copy import deepcopy
from typing import Callable
import numpy as np

from esm.utils import generation
from esm.sdk.api import (
    GenerationConfig,
    ESMProteinError,
    LogitsConfig,
    ESMProteinTensor,
)
from esm.utils.constants.esm3 import (
    CHAIN_BREAK_STR,
    SEQUENCE_MASK_TOKEN,
)  # This is the '|' character

from pdg.esm_utils.inverse_folding_utils import (
    parse_complex_coords_and_seqs_to_esm_protein,
)
from pdg.esm_utils import (
    esm_if_forward,
    ESM3_ALPHABET_SIZE,
    amino_acids,
)
from pdg.utils import flow_matching_sampling, flow_matching_sampling_with_constraints

device = "cuda" if torch.cuda.is_available() else "cpu"


def expand_input_to_homodimer(seq_tokens: torch.Tensor, tokenizers) -> torch.Tensor:
    """
    Expand the (B, D) seq_tokens tensor to shape (B, 2 * D + 3)
    by adding <cls>, chain break, <eos> and repeat the sequence
    """
    # Currently assume all sequences in the batch are of the same length
    # i.e. no paddings in the end
    B, D = seq_tokens.shape
    device = seq_tokens.device

    # Expand the input to a total length of 2D - 1
    # since we will repeat all tokens other than <cls> and <eos>
    # and introduce a chain break token
    cls_token = torch.full((B, 1), tokenizers.sequence.cls_token_id).to(device)
    eos_token = torch.full((B, 1), tokenizers.sequence.eos_token_id).to(device)
    chain_break_token = torch.full((B, 1), tokenizers.sequence.chain_break_token_id).to(
        device
    )
    seq_tokens_homodimer = torch.cat(
        [cls_token, seq_tokens, chain_break_token, seq_tokens, eos_token], dim=1
    )
    return seq_tokens_homodimer


def esm_if_forward_homodimer(
    model,
    xt: torch.Tensor,
    input_tokens: list[ESMProteinTensor],
    wt_seq_tokens: torch.Tensor | None,
    wt_weight: float = 0.0,
    renormalize_non_standard_states: bool = True,
):
    """
    Wrapper function for a forward pass of ESM as an inverse folding model
    The function takes in xt (indices of a partially masked sequence) of length L
    representing the input sequence of a single chain, expand it before feeding it
    to ESM.
    input_tokens has the structure we want to condition on.
    Returns the predicted logits for the unmasked sequence.

    Args:
        model: ESM3
        xt (torch.tensor): Partially masked sequence, shape (B, D)
        input_tokens: model.encode(ESMProtein(coordinates=coords))
    Returns:
        logits (torch.tensor): Output logits of the predicted clean sequence
            shape (B, D, S)
    """
    tokenizers = model.tokenizers

    # We want to inherit all attributes of input_tokens,
    # assign xt to the sequence attribute,
    # then batch the ESMProteinTensor.
    if isinstance(input_tokens, list):
        sampled_tokens = [attr.evolve(tokens) for tokens in input_tokens]
        device = sampled_tokens[0].device
        sequence_lengths = [len(tokens) for tokens in sampled_tokens]
        batched_tokens = generation._stack_protein_tensors(
            sampled_tokens, sequence_lengths, tokenizers, device
        )
    else:
        # Assume input is already batched
        batched_tokens = input_tokens

    # Shape (B, 2D + 3), [<cls>, xt, <chain_break>, xt, <eos>]
    xt_homodimer = expand_input_to_homodimer(seq_tokens=xt, tokenizers=tokenizers)
    # Set the sequence track to the current state
    setattr(batched_tokens, "sequence", xt_homodimer)

    # Forward pass
    # We only need the sequence logits
    forward_output = model.logits(batched_tokens, LogitsConfig(sequence=True))
    # Only need to go up to vocab size
    # Shape (B, 2D + 3, S)
    logits = forward_output.logits.sequence[..., : model.tokenizers.sequence.vocab_size]

    # Average the logits for the tied positions
    # chain_len ignores the <cls> and <eos>
    # since we don't want to change the <cls> and <eos> logits
    B, D = xt.shape
    logits_chain1 = logits[:, 1 : D + 1, :]
    logits_chain2 = logits[:, D + 2 : -1, :]
    # Shape (B, D, S)
    logits_avg = (logits_chain1 + logits_chain2) / 2

    # Set logits for all non-standard states to -np.inf
    if renormalize_non_standard_states:
        vocab = model.tokenizers.sequence.get_vocab()
        zero_idx = torch.tensor(
            [vocab[t] for t in vocab.keys() if t not in amino_acids]
        )
        logits_avg[:, :, zero_idx] = -np.inf

    # Add optional wildtype weighting, so logits_ds += wt_weight
    # where logits_ds where wt_seq[d] = s
    if wt_seq_tokens is not None:
        assert len(wt_seq_tokens) == D
        wt_weight = torch.full((B, D, 1), wt_weight).float().to(xt.device)
        logits_avg = torch.scatter_add(
            input=logits_avg,
            dim=-1,
            index=wt_seq_tokens.long().repeat(B, 1).unsqueeze(-1),
            src=wt_weight,
        )
    return logits_avg


def esm_if_fm_sample_homodimer(
    model,
    bb_coords: dict[str, torch.Tensor],
    wt_seqs: dict[str, str] = None,
    residue_indices_to_fix: dict[str, torch.Tensor] = None,
    num_samples: int = 100,
    dt: float = 0.01,
    x1_temp: float = 0.1,
    stochasticity: float = 1.0,
    predictor_log_prob: Callable | None = None,
    guide_temp: float = 1.0,
    use_tag: bool = True,
    batch_size: int = 100,
    constraint_type: str | None = None,
    wt_weight: float = 0.0,
    **kwargs,
) -> list[str]:
    """
    Main entry function for flow-matching sampling of ESM for inverse folding
    Wrapper function for sampling ESM inverse folding with rate matrix

    Returns:
        proteins (List[ESMProtein])
        tokens (List[torch.tensor])
    """

    # Parse the input backbone coordinates into concatenated coordinates
    # that can be fed into ESMProtein
    protein_complex = parse_complex_coords_and_seqs_to_esm_protein(
        bb_coords=bb_coords,
        wt_seqs=wt_seqs,
        residue_indices_to_fix=residue_indices_to_fix,
    )

    # Define input tokens for the batch input
    # Encode the coordinates into a ESMProtein object to feed in model
    # Note: this will also create the structure tokens
    # This also adds <cls> and <eos>
    input_tokens_list = [model.encode(protein_complex) for _ in range(batch_size)]
    # Currently assume sequence length in a batch is the same
    input_tokens = input_tokens_list[0]
    sequence_lengths = [len(tokens) for tokens in input_tokens_list]
    # Batch the tokens
    batched_tokens = generation._stack_protein_tensors(
        input_tokens_list, sequence_lengths, model.tokenizers, device
    )

    # Define wrapper denoising function that works for a batch
    if constraint_type == "cond_inputs":
        # When using cond_inputs to sample homodimer, xt is half the chain length
        # we need to adjust the forward pass to internally expand it
        # x1_cond should also only be half the length with no chain breaks
        # xt also doesn't include <cls> and <eos>
        wt_seq_tokens = (
            torch.tensor(model.tokenizers.sequence.encode(wt_seqs["A"])[1:-1])
            .long()
            .to(device)
            if wt_weight > 0
            else None
        )

        denoising_model_func = lambda xt, t: esm_if_forward_homodimer(
            model=model,
            xt=xt,
            input_tokens=batched_tokens,  # input_tokens_list,
            wt_seq_tokens=wt_seq_tokens,
            wt_weight=wt_weight,
        )
        # Assume chain length is (L - 3) / 2: exclude <cls>, <eos> and chain break
        # since the input_tokens have special tokens added
        D = (len(input_tokens) - 3) // 2
        # Input is only the chain without special tokens
        x1_cond = batched_tokens.sequence[:, 1 : D + 1]

    else:
        D = len(input_tokens)
        denoising_model_func = lambda xt, t: esm_if_forward(
            model, xt, input_tokens_list
        )
        x1_cond = batched_tokens.sequence

    # Call fm_utils sampling
    if constraint_type is None:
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
    else:
        samples = flow_matching_sampling_with_constraints(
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
            constraint_type=constraint_type,
            x1_cond=x1_cond,
            is_esm=True,
            **kwargs,
        )

    sequences = []

    for i in range(num_samples):
        if constraint_type == "cond_inputs":
            seq_tokens = torch.tensor(samples[i], dtype=int)
            # Directly decode the sequence
            # We don't need to add special tokens or map back to multimer
            # since we don't need to keep the ESMProtein object around
            seq_str = model.tokenizers.sequence.decode(seq_tokens).replace(" ", "")
            sequences.append(seq_str)

        else:
            # Note: this implementation keep the ESMProtein object for legacy reasons
            # we don't need to go token -> ESMProtein -> string
            # can directly do token -> string

            # Copy the input tokens to initialize the other attributes
            sampled_tokens = attr.evolve(input_tokens)
            # Copy the sampled sequence to the sequence track
            setattr(
                sampled_tokens,
                "sequence",
                torch.tensor(samples[i].flatten(), dtype=int),
            )
            if len(sampled_tokens.sequence) != D:
                print(f"Skip sample {i} due to length mismatch..")
                continue

            # tokens -> ESMProtein
            sampled_protein = model.decode(sampled_tokens)
            # Split by chain and store individual chain sequences
            full_sequence = sampled_protein.sequence
            seq_parts = full_sequence.split(CHAIN_BREAK_STR)
            if constraint_type == "homodimer_cond_inputs":
                # Check the sequences of the 2 chains are identical
                assert len(seq_parts) == 2
                assert seq_parts[0] == seq_parts[1]
                sequences.append(seq_parts[0])

    return sequences


def esm_inverse_fold_complex(
    model,
    bb_coords: dict[str, torch.Tensor],
    wt_seqs: dict[str, str] = None,
    residue_indices_to_fix: dict[str, torch.Tensor] = None,
    num_samples: int = 100,
    x1_temp: float = 1.0,
    num_steps: int = 100,
    batch_size: int = 100,
):
    """
    Run ESM3 inverse folding on a complex using the default sampling scheme
    Generates num_samples in batches of size batch_size

    Args:
        bb_coords: Dictionary mapping chain IDs to backbone coordinates
        wt_seqs: The wild-type sequences of each chain
        residue_indices_to_fix: The residue indices we wish to fix on each chain
            If not provided but wt_seqs is, we design the entire sequence
    """
    if batch_size > num_samples:
        batch_size = num_samples

    # Parse the input backbone coordinates into concatenated coordinates
    # that can be fed into ESMProtein
    chain_ids_ordered = list(bb_coords.keys())
    protein_complex = parse_complex_coords_and_seqs_to_esm_protein(
        bb_coords=bb_coords,
        wt_seqs=wt_seqs,
        residue_indices_to_fix=residue_indices_to_fix,
    )

    # Run sampling
    outputs = dict(proteins=[], tokens=[], sequences_by_chain={})
    for chain_id in chain_ids_ordered:
        outputs["sequences_by_chain"][chain_id] = []

    for start_idx in range(0, num_samples, batch_size):
        end_idx = min(start_idx + batch_size, num_samples)
        current_batch_size = end_idx - start_idx

        # Create generation configs
        configs = [
            GenerationConfig(
                track="sequence",
                num_steps=num_steps,
                temperature=x1_temp,
                schedule="cosine",
                top_p=1.0,
                condition_on_coordinates_only=True,  # For inverse folding
            )
            for _ in range(current_batch_size)
        ]

        # Create ESMProtein objects with the prepared sequence and coordinates
        prompts = [deepcopy(protein_complex) for _ in range(current_batch_size)]

        # Generate sequences
        proteins = model.batch_generate(prompts, configs)

        for protein in proteins:
            if isinstance(protein, ESMProteinError):
                # If generation errored out, continue
                continue

            # Split by chain and store individual chain sequences
            full_sequence = protein.sequence
            seq_parts = full_sequence.split(CHAIN_BREAK_STR)

            for i, chain_id in enumerate(chain_ids_ordered):
                if i < len(seq_parts):
                    outputs["sequences_by_chain"][chain_id].append(seq_parts[i])

    # Explicit cleanup
    import gc

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return outputs
