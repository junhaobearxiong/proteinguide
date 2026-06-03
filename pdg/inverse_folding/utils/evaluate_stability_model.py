"""
Evaluate an already trained stability predictor
"""

from pathlib import Path
import argparse
import torch
import numpy as np
import scipy.stats
from tqdm import tqdm
import json

from pdg.inverse_folding.utils.model_utils import (
    StabilityPMPNN,
    featurize,
)
from pdg.inverse_folding.utils.data import (
    ROCKLIN_DIR,
    process_rocklin_data,
    rocklin_df_to_dataset,
    generate_train_val_split,
)
from pdg.inverse_folding.utils.utils import StructureLoader


def parse_args():
    parser = argparse.ArgumentParser(description="Model validation configuration")
    parser.add_argument(
        "--ckpt_path",
        type=Path,
        required=True,
        help="Path to the trained model weights",
    )
    parser.add_argument(
        "--output_path", type=Path, required=True, help="Path to saving output"
    )
    parser.add_argument(
        "--vocab_size",
        type=int,
        default=21,
        help="Vocab size of the model: 21 for the original model, 33 for the ESM alphabet",
    )
    parser.add_argument("--batch_size", type=int, default=12000)
    return parser.parse_args()


def load_model(ckpt_path, vocab_size=33, device="cuda"):
    # Load the clean stability regression model to label the generated sequences
    stability_model = StabilityPMPNN.init(num_letters=vocab_size, vocab=vocab_size)
    stability_model.load_state_dict(torch.load(ckpt_path, weights_only=False))
    stability_model.to(device)
    return stability_model


def evaluate_model(model, dataloader, device="cuda"):
    """Evaluate model on a given dataloader and return predictions and ground truth."""
    model.eval()
    vocab_size = model.fm_mpnn.vocab_size
    use_esm_alphabet = vocab_size == 33
    ys, yhats = [], []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            (
                X,
                S1,
                mask,
                lengths,
                chain_M,
                residue_idx,
                mask_self,
                chain_encoding_all,
            ) = featurize(batch, device, use_esm=use_esm_alphabet)
            yhat = model(X, S1, mask, chain_M, residue_idx, chain_encoding_all).reshape(
                -1
            )
            y = torch.tensor([b["y"] for b in batch])

            ys.append(y.cpu().numpy())
            yhats.append(yhat.cpu().numpy())

    return np.concatenate(ys), np.concatenate(yhats)


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vocab_size = args.vocab_size
    use_esm_alphabet = vocab_size == 33
    seed = 42

    # Load model
    model = load_model(Path(args.ckpt_path), vocab_size=vocab_size, device=device)

    # Get validation clusters, will construct the data for each cluster separately
    rocklin_df = process_rocklin_data()
    _, val_ds, _, val_clusters = generate_train_val_split(
        rocklin_df, use_esm=use_esm_alphabet, seed=seed
    )

    # Evaluate per cluster
    results = {}
    for cluster in tqdm(val_clusters, desc="Processing clusters"):
        # Create dataset and loader for current cluster
        cluster_data = rocklin_df[rocklin_df.WT_cluster == cluster]
        cluster_dataset = rocklin_df_to_dataset(cluster_data, use_esm=use_esm_alphabet)
        cluster_loader = StructureLoader(cluster_dataset, batch_size=args.batch_size)

        # Get predictions
        ys, yhats = evaluate_model(model, cluster_loader, device)

        # Calculate metrics
        spearman_corr = scipy.stats.spearmanr(yhats, ys).statistic
        results[cluster] = {"spearman": spearman_corr, "num_samples": len(ys)}

    # Calculate and print overall results
    mean_spearman = np.mean([v["spearman"] for v in results.values()])
    print(f"\nOverall Results:")
    print(f"Mean Spearman correlation: {mean_spearman:.3f}")

    # Print per-cluster results
    print("\nPer-cluster Results:")
    for cluster, metrics in results.items():
        print(
            f"{cluster}: Spearman={metrics['spearman']:.3f} (n={metrics['num_samples']})"
        )
    with open(Path(args.output_path), "w") as f:
        json.dump(results, f)


if __name__ == "__main__":
    main()
