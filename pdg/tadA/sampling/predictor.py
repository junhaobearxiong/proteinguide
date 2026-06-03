import torch
import torch.nn.utils.parametrize as parametrize
import torch.nn as nn
import torch.nn.functional as F
from potts import Potts

from esm.sdk.api import ESMProtein
from esm.utils import generation

from pdg.tadA.utils import base_dir_tadA
from pdg.tadA.utils.globals import ESM_TO_PMPNN_MAPPING, PMPNN_ALPHABET


class PottsClassifier(nn.Module):
    def __init__(self, L, A, contact_mask=None):
        super(PottsClassifier, self).__init__()
        self.offset = nn.Parameter(torch.tensor(0.0))
        self.potts = Potts(L, A)

    def forward(self, X):
        logit = self.potts(X) + self.offset
        return logit


class LastAlphabetMask(nn.Module):
    """
    Parametrization module that only allows training of parameters related to the last alphabet
    """

    def __init__(self, L, A):
        super().__init__()

        # Create mask for weights (1 where parameters should be trainable, 0 otherwise)
        W_mask = torch.zeros(L * A, L * A)

        # For each position, set mask to 1 for parameters involving the last alphabet
        for i in range(L):
            last_alphabet_idx = i * A + (A - 1)

            # Set rows corresponding to last alphabet to trainable
            W_mask[last_alphabet_idx, :] = 1.0

            # Set columns corresponding to last alphabet to trainable
            W_mask[:, last_alphabet_idx] = 1.0

        self.register_buffer("W_mask", W_mask)

    def forward(self, X):
        # During forward pass, X is the original weight
        # We only want to train the parts specified by the mask
        # For other parts, return the original weight value (frozen)
        return X * self.W_mask + X.detach() * (1 - self.W_mask)


def freeze_except_last_alphabet(model):
    """
    Freeze all parameters in the Potts model except those related to the last alphabet
    """
    L, A = model.L, model.A

    # 1. Handle single site terms (self.h)
    # Create a mask for h (1 where parameters should be trainable, 0 otherwise)
    h_mask = torch.zeros_like(model.h)

    # Only allow training of the last alphabet for each position
    for i in range(L):
        last_alphabet_idx = i * A + (A - 1)
        h_mask[last_alphabet_idx] = 1.0

    # Apply the mask to h using a gradient hook
    model.h.register_hook(lambda grad: grad * h_mask)

    # 2. Handle pairwise terms (self.W.weight)
    # Create LastAlphabetMask parametrization
    last_alphabet_mask = LastAlphabetMask(L, A)

    # Check if parametrizations exist and handle them appropriately
    has_sym = hasattr(model, "sym")
    has_wt_gauge = hasattr(model, "wt_gauge")
    has_weight_mask = hasattr(model, "weight_mask")

    # Store original parametrizations if any
    original_parametrizations = []
    if has_sym:
        original_parametrizations.append(model.sym)
    if has_wt_gauge:
        original_parametrizations.append(model.wt_gauge)
    if has_weight_mask:
        original_parametrizations.append(model.weight_mask)

    # Remove existing parametrizations if any
    try:
        parametrize.remove_parametrizations(model.W, "weight", leave_parametrized=True)
    except:
        # For older PyTorch versions that don't have remove_parametrizations
        try:
            if hasattr(model.W, "parametrizations"):
                delattr(model.W, "parametrizations")
                delattr(model.W, "original")
        except:
            pass

    # Register our last alphabet mask first
    parametrize.register_parametrization(model.W, "weight", last_alphabet_mask)

    # Re-add the original parametrizations in order
    for param in original_parametrizations:
        parametrize.register_parametrization(model.W, "weight", param)

    print(
        f"Model parameters frozen. Only training parameters for alphabet index {A-1}."
    )
    print(
        f"Trainable parameters: {h_mask.sum().item()} in h, {L*A*2 - L} in W (approximate)"
    )

    return model


def map_esm_to_pmpnn_alphabet(xt):
    # Create a mapping tensor (ensure it's large enough for all indices)
    mapping = ESM_TO_PMPNN_MAPPING
    max_index = max(mapping.keys())
    map_tensor = torch.zeros(max_index + 1, dtype=torch.long).to(xt.device)

    # Fill the mapping tensor
    for idx, val in mapping.items():
        map_tensor[idx] = val

    xt_out = map_tensor[xt.to(torch.int)]
    return xt_out


def get_predictor_log_prob():
    model = PottsClassifier(86, 21)
    model.potts = freeze_except_last_alphabet(model.potts)
    model.load_state_dict(
        torch.load(
            base_dir_tadA / "data" / "potts_classifier_noisy.pt",
            weights_only=True,
        )
    )
    model.to("cuda")

    def predictor_log_prob(Xt, t):
        """
        Need to map the ESM alphabet to PMPNN alphabet
        """
        # Xt is in the ESM3 alphabet
        Xt = Xt[:, 81:]
        Xt = map_esm_to_pmpnn_alphabet(Xt)
        if Xt.ndim == 2:
            Xt = F.one_hot(Xt, num_classes=21).to(torch.float)
        with torch.no_grad():
            logits = model(Xt)
        probs = F.sigmoid(logits)
        log_probs = torch.log(probs)
        return log_probs

    return predictor_log_prob


def get_predictor_probs_of_sequences(
    seqs, model, predictor_log_prob, device=torch.device("cuda")
):
    """
    Get the predictor probs of a list of sequences
    """
    input_tokens_list = [model.encode(ESMProtein(sequence=seq)) for seq in seqs]
    # Currently assume sequence length in a batch is the same
    sequence_lengths = [len(tokens) for tokens in input_tokens_list]
    # Exclude special tokens
    seq_tokens = generation._stack_protein_tensors(
        input_tokens_list, sequence_lengths, model.tokenizers, device
    ).sequence[:, 1:-1]
    probs = torch.exp(predictor_log_prob(seq_tokens, None)).detach().cpu().numpy()
    return probs


def get_clean_predictor_log_prob_of_sequences(seqs, model):
    """
    Get the clean predictor log prob of a list of sequences
    """
    device = next(model.parameters()).device
    seq_tokens = torch.stack(
        [torch.tensor([PMPNN_ALPHABET.index(aa) for aa in seq]) for seq in seqs]
    ).to(device)
    if seq_tokens.ndim == 2:
        seq_tokens = F.one_hot(seq_tokens, num_classes=21).to(torch.float)
    with torch.no_grad():
        logits = model(seq_tokens)
    probs = F.sigmoid(logits)
    log_probs = torch.log(probs)
    return log_probs


def load_predictor_model(clean: bool = True, device=torch.device("cuda")):
    if clean:
        model = PottsClassifier(86, 21)
        model.load_state_dict(
            torch.load(
                base_dir_tadA / "data" / f"potts_classifier_clean.pt",
                weights_only=True,
            )
        )
    else:
        model = PottsClassifier(86, 21)
        model.potts = freeze_except_last_alphabet(model.potts)
        model.load_state_dict(
            torch.load(
                base_dir_tadA / "data" / f"potts_classifier_noisy.pt",
                weights_only=True,
            )
        )
    model.to(device)
    model.eval()
    return model
