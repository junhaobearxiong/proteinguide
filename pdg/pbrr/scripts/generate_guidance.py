import argparse
from pathlib import Path
from typing import Tuple

from pdg.pbrr.constants import (
    CHECKPOINT_FOLDER,
    GUIDED_DECODE_ORDERS_PATH,
    GUIDED_GENERATIONS_PATH,
    GUIDED_LOGPX_PATH,
    GUIDED_PY_PATH,
    PREDICTOR_CHECKPOINT,
    SSM_MASKED_WT_TOKENIZED_SEQ_PATH,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate PbrR sequences with ProteinGuide.")
    sft_group = parser.add_mutually_exclusive_group()
    sft_group.add_argument("--use-sft-basemodel", dest="use_sft_basemodel", action="store_true")
    sft_group.add_argument("--no-use-sft-basemodel", dest="use_sft_basemodel", action="store_false")
    parser.set_defaults(use_sft_basemodel=True)
    parser.add_argument("--wandb-run-id", default="kl3ys7aj", help="Run id under DATA_FOLDER/checkpoints/run_<id>.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Explicit SFT checkpoint path.")
    parser.add_argument("--total-sequences", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--n-samples-per-mutant", type=int, default=50)
    parser.add_argument("--threshold-pb", type=float, default=2.0)
    parser.add_argument("--threshold-zn", type=float, default=-0.6)
    return parser.parse_args()


def make_output_paths(args: argparse.Namespace) -> Tuple[Path, Path, Path, Path]:
    suffix = (
        f"_Pb_{args.threshold_pb}_Zn_{args.threshold_zn}"
        f"_n_samples_{args.n_samples_per_mutant}_n_gen_{args.total_sequences}"
    )
    if args.use_sft_basemodel:
        suffix += "_sft_basemodel"

    return (
        GUIDED_GENERATIONS_PATH.with_stem(GUIDED_GENERATIONS_PATH.stem + suffix),
        GUIDED_DECODE_ORDERS_PATH.with_stem(GUIDED_DECODE_ORDERS_PATH.stem + suffix),
        GUIDED_LOGPX_PATH.with_stem(GUIDED_LOGPX_PATH.stem + suffix),
        GUIDED_PY_PATH.with_stem(GUIDED_PY_PATH.stem + suffix),
    )


def load_base_model(args: argparse.Namespace):
    if not args.use_sft_basemodel:
        from esm.models.esmc import ESMC

        return ESMC.from_pretrained("esmc_300m")

    from pdg.pbrr.src.models import ESMC_LoRA

    checkpoint = args.checkpoint or CHECKPOINT_FOLDER / f"run_{args.wandb_run_id}" / "best_model.pt"
    model, _ = ESMC_LoRA.from_checkpoint(checkpoint)
    model.merge_and_unload()
    return model


def main() -> None:
    args = parse_args()

    import numpy as np
    import torch
    import torch.nn.functional as F
    from esm.tokenization.sequence_tokenizer import EsmSequenceTokenizer
    from tqdm import tqdm

    from pdg.pbrr.src.data import NoisySequenceDataset
    from pdg.pbrr.src.models import KernelPredictorWSoftplus

    generation_path, orders_path, logpx_path, py_path = make_output_paths(args)

    masked_token = EsmSequenceTokenizer().mask_token_id
    _ = len(NoisySequenceDataset(mask_token=masked_token, split="train")[0][0])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    predictor = KernelPredictorWSoftplus.from_checkpoint(PREDICTOR_CHECKPOINT)
    predictor.eval()
    predictor.to(device)

    model = load_base_model(args)
    model.eval()
    model.to(device)

    generated_sequences = []
    generated_decode_orders = []
    logp_trace_batches = []
    py_trace_batches = []
    start_sequence = torch.load(SSM_MASKED_WT_TOKENIZED_SEQ_PATH).to(device)
    n_masked = (start_sequence == masked_token).sum().item()
    aa_tokens = torch.arange(4, 24, device=device)
    num_aa_tokens = aa_tokens.numel()

    for b in tqdm(range(0, args.total_sequences, args.batch_size)):
        batch_sequences = torch.stack([start_sequence.clone() for _ in range(args.batch_size)], dim=0)
        batch_sequences = batch_sequences[:min(args.batch_size, args.total_sequences - b)]
        batch_sequences[:, 0] = 0  # start token
        batch_sequences[:, -1] = 2  # end token
        current_batch = batch_sequences.size(0)
        batch_logp_trace = torch.empty(current_batch, n_masked, num_aa_tokens, device=device)
        batch_py_trace = torch.empty(current_batch, n_masked, device=device)

        batch_decode_orders = [[] for _ in range(batch_sequences.size(0))]
        non_special_positions = torch.arange(1, batch_sequences.size(1) - 1, device=batch_sequences.device)
        for i in range(batch_sequences.size(0)):
            already_unmasked = non_special_positions[
                batch_sequences[i, non_special_positions] != masked_token
            ]
            if already_unmasked.numel() > 0:
                permuted = already_unmasked[
                    torch.randperm(already_unmasked.numel(), device=already_unmasked.device)
                ]
                batch_decode_orders[i].extend(permuted.cpu().tolist())

        for t in range(n_masked):
            with torch.no_grad():
                if args.use_sft_basemodel:
                    logp_x_tilde_g_xt_BSA = model.forward_padded_tokenized(batch_sequences)
                else:
                    logp_x_tilde_g_xt_BSA = F.log_softmax(
                        model(batch_sequences).sequence_logits,
                        dim=-1,
                    )
            for i in range(batch_sequences.size(0)):
                masked_positions = (batch_sequences[i] == masked_token).nonzero(as_tuple=True)[0]
                masked_probs = logp_x_tilde_g_xt_BSA[i, masked_positions].exp()
                masked_probs[:, :4] = 0.0  # disallow special tokens
                masked_probs[:, 4 + 20:] = 0.0  # disallow non-amino acid tokens
                masked_probs = masked_probs / masked_probs.sum(dim=1, keepdim=True)
                pos_to_unmask = np.random.choice(masked_positions.cpu().numpy())

                p_y_g_x_tilde_A = torch.zeros(logp_x_tilde_g_xt_BSA.shape[2]).to(device)
                for aa in aa_tokens:
                    mutants = torch.stack(
                        [batch_sequences[i].clone() for _ in range(args.n_samples_per_mutant)],
                        dim=0,
                    )
                    mutants[:, masked_positions] = torch.multinomial(
                        masked_probs,
                        args.n_samples_per_mutant,
                        replacement=True,
                    ).T
                    mutants[:, pos_to_unmask] = aa
                    y_mutant = predictor(predictor.preprocess_inputs(mutants))
                    pb_positive = torch.where(y_mutant[:, 0] >= args.threshold_pb, 1, 0)
                    zn_positive = torch.where(y_mutant[:, 1] <= args.threshold_zn, 1, 0)
                    p_y_g_x_tilde_A[aa] = (pb_positive * zn_positive).float().mean().item()

                logp_y_g_x_tilde_A = torch.log(p_y_g_x_tilde_A + 1e-10)
                logp_x_tilde_g_xt_A = logp_x_tilde_g_xt_BSA[i, pos_to_unmask]
                logp_y_g_x_A = logp_y_g_x_tilde_A + logp_x_tilde_g_xt_A
                logp_x_g_xt_y = logp_y_g_x_A - logp_y_g_x_A.logsumexp(dim=0)
                batch_py_trace[i, t] = logp_y_g_x_A.logsumexp(dim=0).exp().detach()
                batch_logp_trace[i, t] = logp_x_g_xt_y[aa_tokens].detach()
                token_probs = logp_x_g_xt_y.exp().cpu().numpy()

                token_probs[:4] = 0.0  # disallow special tokens
                token_probs[4 + 20:] = 0.0  # disallow non-amino acid tokens
                token_probs = token_probs / token_probs.sum()
                sampled_token = np.random.choice(len(token_probs), p=token_probs)
                batch_sequences[i, pos_to_unmask] = sampled_token
                batch_decode_orders[i].append(int(pos_to_unmask))

        assert torch.all(batch_sequences != masked_token), "Some sequences still have masked tokens!"
        print(predictor(predictor.preprocess_inputs(batch_sequences)))
        generated_sequences.append(batch_sequences.cpu())
        logp_trace_batches.append(batch_logp_trace.cpu())
        py_trace_batches.append(batch_py_trace.cpu())

        for order in batch_decode_orders:
            assert len(order) == batch_sequences.size(1) - 2, "Decode order missing positions!"
        generated_decode_orders.append(torch.tensor(batch_decode_orders, dtype=torch.long))

        print(f"Processed batch {b // args.batch_size + 1}, Example Sequence: {batch_sequences[0].cpu().numpy()}")

    torch.save(torch.cat(generated_sequences, dim=0), generation_path)
    torch.save(torch.cat(generated_decode_orders, dim=0), orders_path)
    torch.save(torch.cat(logp_trace_batches, dim=0), logpx_path)
    torch.save(torch.cat(py_trace_batches, dim=0), py_path)

    print(f"Saved generated sequences to {generation_path}")


if __name__ == "__main__":
    main()
