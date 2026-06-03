import os
import math
import torch

from pdg.fitness.constants import (
    get_wt_seq,
    get_mutated_region,
    get_default_alphabet,
)
from pdg.utils.model_utils import load_esm3_pretrained
from pdg.fitness.utils import (
    esm_tokenize_seqs,
    create_esm_x1_cond,
    esm_tokenize_seqs_with_model,
    map_esm_to_default_alphabet,
    _tokenize_with_alphabet,
    prepare_sequence_and_fixed_positions,
    get_guidance_log_prob,
)
from esm.utils.constants.esm3 import (
    SEQUENCE_MASK_TOKEN,
    SEQUENCE_BOS_TOKEN,
    SEQUENCE_EOS_TOKEN,
    SEQUENCE_PAD_TOKEN,
)


def test_esm_tokenize_seqs():
    dataset_name = "gfp"
    wt_seq = get_wt_seq(dataset_name)
    model = load_esm3_pretrained()

    batch_size = 4
    seqs = [wt_seq for _ in range(batch_size)]
    tokens = esm_tokenize_seqs(
        seqs, device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    tokens_model = esm_tokenize_seqs_with_model(
        seqs,
        model=model,
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    )
    L = len(wt_seq)
    assert tokens.shape == (batch_size, L + 2)
    assert tokens_model.shape == (batch_size, L + 2)
    assert torch.all(tokens == tokens_model)


def test_create_esm_x1_cond_masking_and_fixed_positions():
    dataset_name = "gfp"
    wt_seq = get_wt_seq(dataset_name)
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    batch_size = 16
    mask_fraction = 0.2

    # Choose a few interior fixed positions (avoid special tokens at 0 and -1)
    L = len(wt_seq)
    fixed_positions = [5, 10, 15]
    assert all(1 <= p <= L for p in fixed_positions)

    # Reference clean tokens
    ref_tokens = esm_tokenize_seqs([wt_seq for _ in range(batch_size)], device=device)
    ref_tokens = ref_tokens[:, 1:-1]

    x1_cond = create_esm_x1_cond(
        wt_seq=wt_seq,
        fixed_positions=fixed_positions,
        mask_fraction=mask_fraction,
        batch_size=batch_size,
        device=device,
    )
    x1_cond = x1_cond[:, 1:-1]
    for pos in fixed_positions:
        assert torch.all(x1_cond[:, pos] == ref_tokens[:, pos])

    # 3) Approximate masking fraction on non-special, non-fixed positions
    maskable = torch.ones_like(ref_tokens, dtype=torch.bool, device=ref_tokens.device)
    # Exclude fixed positions
    for pos in fixed_positions:
        maskable[:, pos] = False

    masked = (x1_cond == SEQUENCE_MASK_TOKEN) & maskable
    masked_count = masked.sum().item()
    total_maskable = maskable.sum().item()
    # Guard against degenerate case
    assert total_maskable > 0
    frac = masked_count / total_maskable
    assert math.isclose(frac, mask_fraction, rel_tol=0.15, abs_tol=0.05)


def test_map_esm_to_default_alphabet_2d_and_3d():
    dataset_name = "gfp"
    wt_seq = get_wt_seq(dataset_name)
    alphabet = get_default_alphabet(dataset_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Build a small batch of sequences
    seqs = [wt_seq[:12], wt_seq[:12]]
    # ESM tokenization (includes BOS/EOS)
    tokens_esm = esm_tokenize_seqs(seqs, device=device)  # (B, L+2)
    xt_2d = tokens_esm[:, 1:-1]  # strip BOS/EOS
    # Default-alphabet tokenization (no BOS/EOS)
    tokens_default = _tokenize_with_alphabet(seqs, alphabet).to(device)

    # 2D correctness: mapped ESM integer ids must equal default ids
    mapped_2d = map_esm_to_default_alphabet(xt_2d, dataset_name=dataset_name)
    assert torch.equal(mapped_2d, tokens_default)

    # 3D correctness: one-hot mapping must equal default one-hot
    V_esm = 64  # ESM3 sequence vocab upper bound used in code
    xt_3d = torch.nn.functional.one_hot(xt_2d.to(torch.long), num_classes=V_esm).float()
    mapped_3d = map_esm_to_default_alphabet(xt_3d, dataset_name=dataset_name)
    V_default = len(alphabet)
    tokens_default_oh = torch.nn.functional.one_hot(
        tokens_default, num_classes=V_default
    ).float()
    assert torch.equal(mapped_3d, tokens_default_oh)


def test_prepare_sequence_and_fixed_positions():
    """Test prepare_sequence_and_fixed_positions with both full_length_input modes."""
    dataset_name = "pabp"
    wt_seq = get_wt_seq(dataset_name)
    mutated_region = get_mutated_region(dataset_name)
    start_idx, end_idx = mutated_region[0], mutated_region[1]

    # Test full_length_input=True
    input_seq_full, fixed_positions_full, mutated_region_full = (
        prepare_sequence_and_fixed_positions(
            dataset_name=dataset_name,
            full_length_input=True,
            wt_seq=wt_seq,
        )
    )
    assert input_seq_full == wt_seq
    assert mutated_region_full == (start_idx, end_idx)
    assert fixed_positions_full is not None
    assert len(fixed_positions_full) == len(wt_seq) - (end_idx - start_idx)
    # Verify fixed positions don't include mutated region
    for pos in fixed_positions_full:
        assert pos < start_idx or pos >= end_idx

    # Test full_length_input=False
    input_seq_mut, fixed_positions_mut, mutated_region_mut = (
        prepare_sequence_and_fixed_positions(
            dataset_name=dataset_name,
            full_length_input=False,
            wt_seq=wt_seq,
        )
    )
    assert input_seq_mut == wt_seq[start_idx:end_idx]
    assert fixed_positions_mut is None
    assert mutated_region_mut == (start_idx, end_idx)
    assert len(input_seq_mut) == end_idx - start_idx


def test_get_guidance_log_prob_full_length_input():
    """Test get_guidance_log_prob with full_length_input=True verifies subsetting."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset_name = "pabp"
    mutated_region = get_mutated_region(dataset_name)
    start_idx, end_idx = mutated_region[0], mutated_region[1]
    mutated_length = end_idx - start_idx

    # Create a simple mock predictor model that expects mutated region length
    class MockPredictor(torch.nn.Module):
        def __init__(self, expected_length):
            super().__init__()
            self.expected_length = expected_length
            self.variance_prediction_type = "mean_only"
            # Simple linear layer that operates on sequence mean
            self.fc = torch.nn.Linear(1, 1)

        def forward(self, x):
            # x should be (B, L) where L is the mutated region length after mapping to default alphabet
            # Verify input shape matches expected length
            assert (
                x.shape[1] == self.expected_length
            ), f"Expected length {self.expected_length}, got {x.shape[1]}"
            # Return mean prediction (B, 1)
            return self.fc(x.float().mean(dim=1, keepdim=True))

    # Create full-length ESM tokens (simulate full sequence)
    wt_seq = get_wt_seq(dataset_name)
    full_length_tokens = esm_tokenize_seqs([wt_seq], device=device)[
        :, 1:-1
    ]  # Remove BOS/EOS
    batch_size = 2
    full_length_tokens = full_length_tokens.repeat(batch_size, 1)

    # Verify full length tokens have correct shape
    assert full_length_tokens.shape == (batch_size, len(wt_seq))

    # Create mock models expecting mutated region length (after alphabet mapping)
    # Note: alphabet mapping doesn't change sequence length, so mutated_length is correct
    models = [MockPredictor(mutated_length) for _ in range(2)]  # Ensemble of 2

    # Test with full_length_input=True - should subset correctly
    _ = get_guidance_log_prob(
        models=models,
        xt=full_length_tokens,
        y_star=0.0,
        dataset_name=dataset_name,
        full_length_input=True,
        mutated_region=(start_idx, end_idx),
    )

    # Test with full_length_input=False - should use input as-is
    mutated_tokens = full_length_tokens[:, start_idx:end_idx]
    assert mutated_tokens.shape == (batch_size, mutated_length)
    _ = get_guidance_log_prob(
        models=models,
        xt=mutated_tokens,
        y_star=0.0,
        dataset_name=dataset_name,
        full_length_input=False,
    )
