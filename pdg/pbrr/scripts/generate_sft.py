import argparse
from pathlib import Path

from pdg.pbrr.constants import CHECKPOINT_FOLDER, DATA_FOLDER, SSM_MASKED_WT_TOKENIZED_SEQ_PATH


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate PbrR sequences from a LoRA-finetuned ESMC model.")
    parser.add_argument("--wandb-run-id", default="kl3ys7aj", help="Run id under DATA_FOLDER/checkpoints/run_<id>.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Explicit checkpoint path; overrides --wandb-run-id.")
    parser.add_argument("--total-sequences", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--output-path", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    import numpy as np
    import torch
    from esm.tokenization.sequence_tokenizer import EsmSequenceTokenizer
    from tqdm import tqdm

    from pdg.pbrr.src.data import NoisySequenceDataset
    from pdg.pbrr.src.models import ESMC_LoRA

    checkpoint = args.checkpoint or CHECKPOINT_FOLDER / f"run_{args.wandb_run_id}" / "best_model.pt"
    output_path = args.output_path or DATA_FOLDER / f"sft_generations_{args.wandb_run_id}.pt"

    masked_token = EsmSequenceTokenizer().mask_token_id
    _ = len(NoisySequenceDataset(mask_token=masked_token, split="train")[0][0])

    model, _ = ESMC_LoRA.from_checkpoint(checkpoint)
    model.merge_and_unload()
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    generated_sequences = []
    start_sequence = torch.load(SSM_MASKED_WT_TOKENIZED_SEQ_PATH).to(device)
    n_masked = (start_sequence == masked_token).sum().item()
    for b in tqdm(range(0, args.total_sequences, args.batch_size)):
        batch_sequences = torch.stack([start_sequence.clone() for _ in range(args.batch_size)], dim=0)
        batch_sequences = batch_sequences[:min(args.batch_size, args.total_sequences - b)]
        batch_sequences[:, 0] = 0  # start token
        batch_sequences[:, -1] = 2  # end token

        for _ in range(n_masked):
            with torch.no_grad():
                logp_x_g_xt_BSA = model.forward_padded_tokenized(batch_sequences)
            for i in range(batch_sequences.size(0)):
                masked_positions = (batch_sequences[i] == masked_token).nonzero(as_tuple=True)[0]
                pos_to_unmask = np.random.choice(masked_positions.cpu().numpy())
                token_probs = logp_x_g_xt_BSA[i, pos_to_unmask].exp().cpu().numpy()
                token_probs[:4] = 0.0  # disallow special tokens
                token_probs[4 + 20:] = 0.0  # disallow non-amino acid tokens
                token_probs = token_probs / token_probs.sum()
                sampled_token = np.random.choice(len(token_probs), p=token_probs)
                batch_sequences[i, pos_to_unmask] = sampled_token
        assert torch.all(batch_sequences != masked_token), "Some sequences still have masked tokens!"
        generated_sequences.append(batch_sequences.cpu())

        print(f"Processed batch {b // args.batch_size + 1}, Example Sequence: {batch_sequences[0].cpu().numpy()}")

    generated_sequences = torch.cat(generated_sequences, dim=0)
    torch.save(generated_sequences, output_path)
    print(f"Saved generated sequences to {output_path}")


if __name__ == "__main__":
    main()
