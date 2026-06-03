import argparse
from pathlib import Path
import torch
import scipy
import numpy as np
from tqdm import tqdm
from torch.optim import AdamW

from pdg.inverse_folding.utils.utils import StructureLoader
from pdg.inverse_folding.utils.model_utils import FlowMatchPMPNN, StabilityPMPNN
from pdg.inverse_folding.utils.data import (
    process_rocklin_data,
    rocklin_df_to_dataset,
    ROCKLIN_DIR,
)
from pdg.inverse_folding.utils.model_utils import featurize


def parse_args():
    parser = argparse.ArgumentParser(description="Training configuration")
    parser.add_argument(
        "--init_model_path", type=Path, default="./pretrained_weights/fmif_weights.pt"
    )
    parser.add_argument(
        "--hidden_dim", type=int, default=128, help="Hidden dimension size"
    )
    parser.add_argument(
        "--num_encoder_layers", type=int, default=4, help="Number of encoder layers"
    )
    parser.add_argument(
        "--num_decoder_layers", type=int, default=4, help="Number of decoder layers"
    )
    parser.add_argument(
        "--num_neighbors", type=int, default=30, help="Number of neighbors"
    )
    parser.add_argument("--dropout", type=float, default=0.1, help="Dropout rate")
    parser.add_argument(
        "--backbone_noise", type=float, default=0.1, help="Backbone noise level"
    )
    parser.add_argument("--use_esm", action="store_true", help="Use with ESM3 alphabet")
    parser.add_argument(
        "--output_dir",
        type=Path,
        default="./pretrained_weights/",
        help="Path to the output directory to save model checkpoints",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    device = "cuda"
    print("Loading Rocklin Data...")
    rocklin_df = process_rocklin_data()
    name_to_graph = torch.load(ROCKLIN_DIR / "name_to_graph.pt", weights_only=False)

    print("Creating Rocklin PyTorch dataset")
    # The alphabet used for encoding is different depending on whether we will
    # use it with ESM or not
    train_ds = rocklin_df_to_dataset(rocklin_df, use_esm=args.use_esm)
    loader_train = StructureLoader(train_ds, batch_size=6000 * 2)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Model weights saved to {output_dir}")

    if args.use_esm:
        vocab_size = 33
    else:
        vocab_size = 21
    print(f"Vocab size = {vocab_size}, using ESM alphabet = {args.use_esm}")

    model = FlowMatchPMPNN(
        node_features=args.hidden_dim,
        edge_features=args.hidden_dim,
        hidden_dim=args.hidden_dim,
        num_encoder_layers=args.num_encoder_layers,
        num_decoder_layers=args.num_encoder_layers,
        k_neighbors=args.num_neighbors,
        dropout=args.dropout,
        augment_eps=args.backbone_noise,
        num_letters=vocab_size,
        vocab=vocab_size,
    )
    stability_model = StabilityPMPNN(model)
    stability_model.load_fm_mpnn_weights(Path(args.init_model_path))
    stability_model.to(device)

    train_lr = 1e-4
    weight_decay = 1e-4
    adam_betas = (0.9, 0.99)
    opt = AdamW(
        stability_model.parameters(),
        lr=train_lr,
        betas=adam_betas,
        weight_decay=weight_decay,
    )

    criterion = torch.nn.MSELoss()

    for epoch in range(20):
        stability_model.train()
        train_pbar = tqdm(loader_train)
        losses_per_batch = np.zeros(len(loader_train))
        train_ys, train_yhats = [], []
        train_ddg_true, train_ddg_pred = [], []

        for batch_idx, batch in enumerate(train_pbar):
            opt.zero_grad()
            (
                X,
                S1,
                mask,
                lengths,
                chain_M,
                residue_idx,
                mask_self,
                chain_encoding_all,
            ) = featurize(batch, device, use_esm=args.use_esm)
            for b in batch:
                b["seq"] = b["wt"]
                b["seq_chain_A"] = b["wt"]
            (
                X,
                S1_wt,
                mask,
                lengths,
                chain_M,
                residue_idx,
                mask_self,
                chain_encoding_all,
            ) = featurize(batch, device, use_esm=args.use_esm)
            y = torch.tensor([b["y"] for b in batch]).to(device)
            wt_y = torch.tensor([b["wt_dG"] for b in batch]).to(device)
            yhat = stability_model(
                X, S1, mask, chain_M, residue_idx, chain_encoding_all
            ).reshape(-1)
            yhat_wt = stability_model(
                X, S1_wt, mask, chain_M, residue_idx, chain_encoding_all
            ).reshape(-1)
            ddg_true = y - wt_y
            ddg_pred = yhat - yhat_wt
            loss = criterion(ddg_pred, ddg_true)
            # loss = criterion(yhat, batch.y)
            loss.backward()
            opt.step()

            # Tracking
            losses_per_batch[batch_idx] = loss.item()
            train_pbar.set_postfix(loss=losses_per_batch[: batch_idx + 1].mean())
            train_ys.append(y.cpu().detach().numpy())
            train_yhats.append(yhat.cpu().detach().numpy())
            train_ddg_true.append(ddg_true.cpu().detach().numpy())
            train_ddg_pred.append(ddg_pred.cpu().detach().numpy())

        train_ys = np.concatenate(train_ys)
        train_yhats = np.concatenate(train_yhats)
        train_ddg_true = np.concatenate(train_ddg_true)
        train_ddg_pred = np.concatenate(train_ddg_pred)
        spearman_dg = scipy.stats.spearmanr(train_ys, train_yhats).statistic
        spearman_ddg = scipy.stats.spearmanr(train_ddg_true, train_ddg_pred).statistic
        print(
            f"Epoch: {epoch}, Overall dG spearman: {spearman_dg:.2f}, ddG spearman: {spearman_ddg:.2f}"
        )
        output_path = output_dir / f"stability_all_checkpoint_{epoch}.pt"
        torch.save(stability_model.state_dict(), output_path)
