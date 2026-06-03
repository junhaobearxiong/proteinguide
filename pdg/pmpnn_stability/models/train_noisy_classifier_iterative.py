"""
Iterative training with stability-guided sampling using PMPNN as the denoising model.
"""

import torch
import torch.nn.functional as F
import os
from functools import partial
import pandas as pd
import numpy as np
from tqdm import tqdm
from torch.optim import AdamW
import argparse
import warnings

warnings.simplefilter(action="ignore", category=FutureWarning)

from pdg.pmpnn_stability.utils.generate_utils import (
    get_predicted_stability_of_tokens,
    load_stability_model,
    get_cond_extra_inputs,
    get_rocklin_single_cluster_df,
)
from pdg.pmpnn_stability.experiment.generate import (
    load_pmpnn,
    encode_structure_pmpnn,
    decode_logits_pmpnn,
    get_predictor_log_prob,
)
from pdg.pmpnn_stability.utils import BASE_DIR
from pdg.utils.fm_utils import flow_matching_sampling

from pdg.inverse_folding.utils.data import get_alphabet
from pdg.inverse_folding.utils.model_utils import featurize
from pdg.inverse_folding.utils.utils import StructureLoader
from pdg.inverse_folding.utils.data import df_to_dataset, rocklin_df_to_dataset

# Get the base directory (parent of the script's directory)
pretrained_weights_path = BASE_DIR / "pretrained_weights"


# torch.cuda.set_device(1)  # Use GPU 1


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cluster", type=str, default="146")
    parser.add_argument("--threshold", type=float, default=0.0)
    parser.add_argument("--n_epochs", type=int, default=30)
    parser.add_argument("--x1_temp", type=float, default=1.0)
    parser.add_argument("--guide_temp", type=float, default=0.1)
    parser.add_argument("--stochasticity", type=float, default=1.0)
    parser.add_argument("--dt", type=float, default=0.02)
    parser.add_argument("--num_samples", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=100)
    parser.add_argument(
        "--skip_first_iter",
        action="store_true",
        help="If true, skip the first iteration noisy classifier training (assuming we alreday have the checkpoint)",
    )
    parser.add_argument(
        "--suffix",
        type=str,
        default="",
        help="Suffix appended to the stage-2 output checkpoint name "
        "(e.g. '_gt0.01'). Use this to retrain with different TAG/guide_temp "
        "settings without overwriting existing 'noisy_classifier_{cluster}_iter_1.pt' checkpoints.",
    )
    args = parser.parse_args()
    return args


def train_noisy_classifier_on_dataset(
    loader_train,
    ckpt_fpath,
    compute_label_with_ddg,
    label_threshold=0.0,
    n_epochs=30,
    mask_idx=20,
    device="cuda",
):
    # Train noisy classifier on the augmented dataset
    # Initialize at the clean stability model
    clean_stability_model_ckpt_path = os.path.join(
        pretrained_weights_path, "stability_regression.pt"
    )
    # Don't need to change the first layer since we are training the classifier
    # rather than sampling
    noisy_classifier = load_stability_model(
        ckpt_path=clean_stability_model_ckpt_path, one_hot_encode_input=False
    )
    # load_stability_model freezes params (it's optimized for inference/TAG use);
    # re-enable grad since we are training this model here.
    for p in noisy_classifier.parameters():
        p.requires_grad_(True)

    train_lr = 1e-4
    weight_decay = 0.0
    adam_betas = (0.9, 0.99)
    opt = AdamW(
        noisy_classifier.parameters(),
        lr=train_lr,
        betas=adam_betas,
        weight_decay=weight_decay,
    )

    criterion = torch.nn.BCEWithLogitsLoss()

    accuracy = 0.0
    accuracy_clean = 0.0
    for epoch in range(n_epochs):
        noisy_classifier.train()
        train_pbar = tqdm(loader_train)
        losses_per_batch = np.zeros(len(loader_train))
        train_ys = []
        train_yhats = []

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
            ) = featurize(batch, device, use_esm=False)
            B, D = S1.shape

            t = torch.rand((B,)).to(device)
            St = S1.clone()
            sampled_mask = torch.rand((B, D)).to(device) < (1 - t[:, None])
            St[sampled_mask] = mask_idx  # Corrupt with masks, 21 represents MASK

            if not compute_label_with_ddg:
                # The label is already based on ddG
                # This is the case with the augmented dataset
                ylabel = torch.tensor([b["y"] for b in batch], device=device).float()
            else:
                # We compute the binary label based on the ddG
                # y is dG of the mutant, wt_dG is dG of the wildtype
                y = torch.tensor([b["y"] for b in batch]).to(device)
                wt_y = torch.tensor([b["wt_dG"] for b in batch]).to(device)
                ylabel = ((y - wt_y) >= label_threshold).to(torch.float)

            yhat = noisy_classifier(
                X, St, mask, chain_M, residue_idx, chain_encoding_all
            ).reshape(-1)
            loss = criterion(yhat, ylabel)
            loss.backward()
            opt.step()

            # Track accuracy for this epoch
            train_ys.append(ylabel.cpu().detach().numpy())
            yhat_labels = (F.sigmoid(yhat) > 0.5).to(torch.float)
            train_yhats.append(yhat_labels.cpu().detach().numpy())
            accuracy = (np.concatenate(train_ys) == np.concatenate(train_yhats)).mean()
            train_pbar.set_postfix(accuracy=accuracy)

    noisy_classifier.eval()
    torch.save(noisy_classifier.state_dict(), ckpt_fpath)


def get_clean_model_classification_labels_on_seqs(
    seq_tokens, clean_stability_model, cond_inputs
):
    """
    Get the classification labels of a set of sequences under the clean regression model
    The clean model is a regression model that predicts the stability of a protein
    We compare the prediction of a set of sequences agains the wildtype
    to get the classification labels
    """
    with torch.no_grad():
        samples_pred = get_predicted_stability_of_tokens(
            seq_tokens=seq_tokens,
            stability_model=clean_stability_model,
            cond_inputs=cond_inputs,
        )
        wt_pred = get_predicted_stability_of_tokens(
            seq_tokens=cond_inputs["S1"][0].repeat(seq_tokens.shape[0], 1),
            stability_model=clean_stability_model,
            cond_inputs=cond_inputs,
        )
        # Check how many samples have higher stability than the wt
        # under the clean model
        ytrue = samples_pred - wt_pred
        labels = (ytrue >= 0).astype(int)
    return labels


def get_noisy_classifier_classification_labels_on_seqs(
    seq_tokens, predictor_log_prob, vocab_size=21, use_tag=True
):
    """
    Get the classification labels of a set of sequences under the noisy classifier
    """
    if not isinstance(seq_tokens, torch.Tensor):
        seq_tokens = torch.tensor(seq_tokens)

    seq_tokens = seq_tokens.long().to("cuda")
    with torch.no_grad():
        if use_tag:
            yhat = torch.exp(
                predictor_log_prob(
                    F.one_hot(seq_tokens, num_classes=vocab_size).float(),
                    None,
                )
            )
        else:
            yhat = torch.exp(predictor_log_prob(seq_tokens, None))
        labels = (yhat >= 0.5).int().reshape(-1).cpu().numpy()
    return labels


def main():
    alphabet = get_alphabet(use_esm=False)
    vocab_size = len(alphabet)

    # Define sampling parameters
    args = parse_args()
    cluster = args.cluster
    x1_temp = args.x1_temp
    guide_temp = args.guide_temp
    stochasticity = args.stochasticity
    dt = args.dt
    num_samples = args.num_samples
    bs = args.batch_size
    use_tag = True
    device = "cuda"
    S = 21
    mask_idx = 20
    n_epochs = args.n_epochs
    label_threshold = args.threshold

    # Get the rocklin dataset for this protein
    single_df = get_rocklin_single_cluster_df(cluster_name=cluster)

    """ Training iteration 1 """
    if not args.skip_first_iter:
        single_dataset = rocklin_df_to_dataset(single_df, use_esm=False)
        # Train first iteration of noisy classifier
        print("Training 1st iteration of noisy classifier")
        loader_train = StructureLoader(single_dataset, batch_size=24000)
        train_noisy_classifier_on_dataset(
            loader_train,
            ckpt_fpath=os.path.join(
                pretrained_weights_path, f"noisy_classifier_{cluster}.pt"
            ),
            compute_label_with_ddg=True,
            n_epochs=n_epochs,
            mask_idx=mask_idx,
            device=device,
            label_threshold=label_threshold,
        )

    """ Training iteration 2 """
    output_ckpt_path = os.path.join(
        pretrained_weights_path, f"noisy_classifier_{cluster}_iter_1{args.suffix}.pt"
    )
    if os.path.exists(output_ckpt_path):
        print(f"Noisy classifier already trained at {output_ckpt_path}")
        return

    device = torch.device("cuda")

    # Load the clean stability regression model to label the generated sequences (PMPNN vocab)
    clean_stability_model_ckpt_path = os.path.join(
        pretrained_weights_path, f"stability_regression.pt"
    )
    clean_stability_model = load_stability_model(
        ckpt_path=clean_stability_model_ckpt_path, vocab_size=21
    )

    # Load the trained noisy stability classifier from the first iteration
    # for initial round of guided sampling
    noisy_classifier_ckpt_path = os.path.join(
        pretrained_weights_path, f"noisy_classifier_{args.cluster}.pt"
    )
    noisy_classifier = load_stability_model(
        ckpt_path=noisy_classifier_ckpt_path, vocab_size=21, one_hot_encode_input=True
    )
    # Get extra conditional inputs for this protein (PMPNN features)
    cond_inputs = get_cond_extra_inputs(
        single_df, batch_size=bs, use_esm=False, device=device
    )
    predictor_log_prob = get_predictor_log_prob(noisy_classifier, cond_inputs)

    # PMPNN-guided flow-matching sampling
    D = cond_inputs["X"].shape[1]
    with torch.no_grad():
        h_V, h_E, E_idx, mask_attend = encode_structure_pmpnn(
            load_pmpnn(device, model_name="v_48_020"),
            cond_inputs["X"],
            cond_inputs["mask"],
            cond_inputs["residue_idx"],
            cond_inputs["chain_encoding_all"],
        )

        denoising_model = lambda xt, t, save_logits=False, **_: decode_logits_pmpnn(
            load_pmpnn(device, model_name="v_48_020"),
            xt,
            h_V[0:1].repeat(xt.shape[0], 1, 1),
            h_E[0:1].repeat(xt.shape[0], 1, 1, 1),
            E_idx[0:1].repeat(xt.shape[0], 1, 1),
            cond_inputs["mask"][0:1].repeat(xt.shape[0], 1),
            mask_attend[0:1].repeat(xt.shape[0], 1, 1),
            cond_inputs["chain_M"][0:1].repeat(xt.shape[0], 1),
            mask_idx=mask_idx,
        )

    samples_np = flow_matching_sampling(
        num_samples=num_samples,
        denoising_model=denoising_model,
        S=S,
        D=D,
        device=cond_inputs["X"].device,
        dt=dt,
        mask_idx=mask_idx,
        batch_size=bs,
        stochasticity=stochasticity,
        x1_temp=x1_temp,
        predictor_log_prob=predictor_log_prob,
        guide_temp=guide_temp,
        use_tag=use_tag,
    )
    # samples_np: np.ndarray (num_samples, L) in PMPNN tokens (no special tokens)
    seq_tokens = torch.tensor(samples_np, dtype=torch.long, device=device)
    # Convert PMPNN token arrays to amino acid strings
    seqs_sample = [
        "".join(alphabet[int(t)] for t in row.tolist()) for row in samples_np
    ]

    # PMPNN tokens already match the clean model alphabet
    seq_tokens_orig = seq_tokens
    cond_inputs_orig = cond_inputs

    # Check how much mismatch there are between the clean and noisy classifier
    # This is purely for debugging purposes
    labels_sam = get_clean_model_classification_labels_on_seqs(
        seq_tokens=seq_tokens_orig,
        clean_stability_model=clean_stability_model,
        cond_inputs=cond_inputs_orig,
    )
    yhat = get_noisy_classifier_classification_labels_on_seqs(
        seq_tokens=seq_tokens,
        predictor_log_prob=predictor_log_prob,
        vocab_size=vocab_size,
        use_tag=use_tag,
    )
    ytrue_better = labels_sam.sum()
    yhat_better = yhat.sum().item()
    print(f"ddG > 0 under clean: {ytrue_better}, under noisy: {yhat_better}")

    # Construct augmented dataset by combining:
    # - the samples from the dataset, labeled by the clean model
    # - the samples generated by guidance, labeled by the clean model
    seqs_exp = list(single_df.aa_seq.values)
    seqs_exp_enc = torch.tensor([[alphabet.index(aa) for aa in s] for s in seqs_exp])

    labels_exp = get_clean_model_classification_labels_on_seqs(
        seq_tokens=seqs_exp_enc,
        clean_stability_model=clean_stability_model,
        cond_inputs=cond_inputs_orig,
    )
    aug_df = pd.DataFrame(
        zip((seqs_exp + seqs_sample), np.concatenate((labels_exp, labels_sam))),
        columns=["seqs", "labels"],
    )
    aug_df["WT_name"] = cond_inputs["wt_name"]
    # Train second iteration of noisy classifier
    train_ds = df_to_dataset(aug_df, use_esm=False)
    loader_train = StructureLoader(train_ds, batch_size=24000)

    print("Training 2nd iteration of noisy classifier")
    train_noisy_classifier_on_dataset(
        loader_train,
        ckpt_fpath=output_ckpt_path,
        compute_label_with_ddg=False,
        n_epochs=n_epochs,
        mask_idx=mask_idx,
        device=device,
    )


if __name__ == "__main__":
    main()
