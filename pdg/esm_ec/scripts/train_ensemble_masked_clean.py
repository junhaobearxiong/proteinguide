import fire
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pickle as pkl
import wandb
from tqdm import tqdm
from torchmetrics.classification import MultilabelF1Score
from torch.utils.data import DataLoader, WeightedRandomSampler
from pdg.esm_ec.src.model import Classifier, ECAggregate
from pdg.esm_ec.src.train import multilevel_loss, level_4_loss, balanced_accuracies
from pdg.esm_ec.src.data import ECEmbeddingDataset
from pdg.esm_ec.constants import SWISSPROT_EC_FOLDER, OUTPUT_FOLDER, LEVEL_SETS, SWISSPROT_MASKED_DATASET_FOLDER, ModelType, CHECKPOINT_FOLDER
import matplotlib.pyplot as plt
import seaborn as sns

def main(
    model: str = "esm3",
    # num_bins = 10,
    # num_bins = 1,
    num_bins = 0.5,
    batch_size: int = 15360,
    lr: float = 0.001,
    reweight: bool = False,
    smoothing: bool = True,
    epochs: int = 100,
):
    n_time_bins = 10
    wandb.init(project="noisy_classifier_training_ensemble")
    wandb_hash = wandb.run.id

    if not (CHECKPOINT_FOLDER / wandb_hash).exists():
        (CHECKPOINT_FOLDER / wandb_hash).mkdir()

    with open(SWISSPROT_EC_FOLDER / LEVEL_SETS, "rb") as f:
        level_ec_to_idx = pkl.load(f)

    if model == "esm1b":
        model_name = "esm1b"
        model = ModelType.ESM1
    elif model == "esm3":
        model_name = "esm3"
        model = ModelType.ESM3

    train_split, test_split = "train", "test"
    # IMPORTANT: if clean_labels is true, the first three levels are not meaningful
    # train_dataset = ECEmbeddingDataset.from_file(SWISSPROT_MASKED_DATASET_FOLDER, split=train_split, model=model, include_mask_level=True, clean_labels=True)
    # test_dataset = ECEmbeddingDataset.from_file(SWISSPROT_MASKED_DATASET_FOLDER, split=test_split, model=model, include_mask_level=True)
    top_k_test_dataset = ECEmbeddingDataset.from_file(SWISSPROT_MASKED_DATASET_FOLDER, split=test_split + "_overrep", model=model, include_mask_level=True, clean_labels=True)
    test_dataset = top_k_test_dataset
    # label_mask = train_dataset.label_masks()[4-1]
    # with open(SWISSPROT_EC_FOLDER / "label_mask_temp.pkl", "wb") as f:
    #     pkl.dump(label_mask, f)
    with open(SWISSPROT_EC_FOLDER / "label_mask_temp.pkl", "rb") as f:
        label_mask = pkl.load(f)

    # train_dataset = train_dataset.split(list(range(batch_size)))
    # test_dataset = test_dataset.split(list(range(batch_size)))
    # train_dataset.write_to_folder(SWISSPROT_MASKED_DATASET_FOLDER, split="train_debug", model=model)
    # test_dataset.write_to_folder(SWISSPROT_MASKED_DATASET_FOLDER, split="test_debug", model=model)
    train_dataset = ECEmbeddingDataset.from_file(SWISSPROT_MASKED_DATASET_FOLDER, split="train_debug", model=model, include_mask_level=True)
    # test_dataset = ECEmbeddingDataset.from_file(SWISSPROT_MASKED_DATASET_FOLDER, split="test_debug", model=model, include_mask_level=True)

    # top_k_mask = train_dataset.labels_4.sum(dim=0).topk(101).indices
    # test_dataset = test_dataset.split(test_dataset.label_split_indices(labels_4_mask=top_k_mask))
    # train_dataset.labels_4 = train_dataset.labels_4[:, label_mask]
    # test_dataset.labels_4 = test_dataset.labels_4[:, label_mask]

    class BinnedEnsemble(torch.nn.Module):
        def __init__(self, levels_dict, label_mask=None, time_disc=0.1):
            super().__init__()
            level_4_len = len(levels_dict["level_4"])
            # if time_disc <= 0 or time_disc > 1:
            if time_disc <= 0:
                raise ValueError("time_disc must be in (0, 1]") # since need to include the endpoints for 0 and 1 in time
            if time_disc > 1:
                print("Warning, only one model will be used, time_disc effectively set to 1.0")
                n_models = 1
            else:
                n_models = int(1 / self.time_disc) + 1
            self.time_disc = time_disc
            self.output_dim = len(label_mask) if label_mask is not None else level_4_len
            self.model = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(Classifier.ESM3_EMBEDDING_SIZE, 2 * Classifier.ESM3_EMBEDDING_SIZE),
                    nn.GELU(),
                    nn.Linear(2 * Classifier.ESM3_EMBEDDING_SIZE, 2 * Classifier.ESM3_EMBEDDING_SIZE),
                    nn.GELU(),
                    nn.Linear(2 * Classifier.ESM3_EMBEDDING_SIZE, self.output_dim),
                ) for _ in range(n_models) 
            ])
            
            self.embed_time = nn.Embedding(len(self.model), len(self.model)) # to convert time to the model to use
            self.embed_time.weight = nn.Parameter(torch.eye(len(self.model)), requires_grad=False)

            if label_mask is not None:
                output_to_ec = torch.zeros((level_4_len, self.output_dim))
                for i_out, i_ec in enumerate(label_mask):
                    output_to_ec[i_ec, i_out] = 1.0
                output_to_ec = nn.Parameter(output_to_ec, requires_grad=False)
                non_label_mask = nn.Parameter(torch.ones((level_4_len)), requires_grad=False)
                non_label_mask[label_mask] = 0.0
                non_label_mask *= -1e6

                self.output_to_ec = nn.Linear(len(label_mask), level_4_len, bias=True)
                self.output_to_ec.weight = output_to_ec
                self.output_to_ec.bias = non_label_mask
            else:
                self.output_to_ec = None

            self.aggregate = ECAggregate(levels_dict)

        def forward(self, x, mask_frac): # E: ensemble, B: batch, C: class
            if len(self.model) == 1:
                model_preds_BC = self.model[0](x)
            else:
                t = 1 - mask_frac
                t_bins = (t / self.time_disc).int()
                # pred_weighting_BE = self.embed_time(t_bins)
                # model_preds_EBC = torch.stack([m(x) for m in self.model])
                # model_preds_BEC = torch.transpose(model_preds_EBC, 0, 1)
                # model_preds_BC = torch.einsum("bec,be->bc", model_preds_BEC, pred_weighting_BE)
                model_preds_BC = torch.zeros((x.shape[0], self.output_dim), device=x.device)
                for i in range(len(self.model)):
                    mask_bin = t_bins == i
                    if mask_bin.sum() > 0:
                        model_preds_BC[mask_bin] = self.model[i](x[mask_bin])
            logits_BC = nn.LogSoftmax(dim=1)(model_preds_BC)
            return logits_BC

        def forward_hierarchical(self, x, t):
            class_logits = self(x, t)
            if self.output_to_ec is None:
                ec_logits = class_logits
            else:
                ec_logits = self.output_to_ec(class_logits)
            four_level_logits = self.aggregate(ec_logits)
            return four_level_logits

    classifier = BinnedEnsemble(level_ec_to_idx, time_disc=(1 / num_bins))
    classifier.cuda()

    if num_bins < 1:
        assert len(classifier.model) == 1

    # class_weights = torch.nan_to_num(1 / train_dataset.labels_4.sum(dim=0), posinf=0)
    # sample_weights = class_weights[torch.argmax(train_dataset.labels_4, dim=1)]
    # sampler = WeightedRandomSampler(
    #     weights=sample_weights,
    #     num_samples=len(sample_weights),
    #     replacement=True
    # )
    # train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    opt = torch.optim.Adam(classifier.parameters(), lr=lr)

    best_level4_f1 = 0 # for checkpointing
    for epoch in range(epochs):
        # Training loop, just uses the leaf labels
        epoch_loss = 0
        pbar = tqdm(train_loader)
        train_binned_accuracy_level_4 = []
        bin_counts = [0] * n_time_bins
        classifier.train()
        for batch in pbar:
            x_BE, level_1, level_2, level_3, level_4, mask_frac = batch
            x_BE = x_BE.cuda()
            mask_frac = torch.tensor(mask_frac).cuda()
            labels_LBD = [level_1.cuda(), level_2.cuda(), level_3.cuda(), level_4.cuda()]
            log_preds_BD = classifier(x_BE, mask_frac)
            loss, level_losses = level_4_loss(log_preds_BD, labels_LBD, reweight=reweight, smoothing=smoothing)
            loss.backward()
            opt.step()
            opt.zero_grad()
            epoch_loss += loss.item()
            pbar.desc = f'Train Epoch {epoch + 1}, Batch Loss: {loss.item()}'
            wandb.log({
                "train_loss": loss.item(),
                "train_loss_level_4": level_losses["nll_level_4"],
            }, step=(epoch * len(train_loader) + pbar.n))

            batch_binned_acc = []
            for b in range(n_time_bins):
                mask_bin = (mask_frac * n_time_bins).int() == b
                bin_counts[b] += mask_bin.sum()
                mask_bin_preds = log_preds_BD[mask_bin]
                mask_bin_labels = labels_LBD[3][mask_bin]
                mask_bin_acc = balanced_accuracies(mask_bin_preds, mask_bin_labels)
                batch_binned_acc.append(mask_bin_acc)
            train_binned_accuracy_level_4.append(batch_binned_acc)
        train_binned_accuracy_level_4 = torch.tensor(train_binned_accuracy_level_4)
        train_binned_accuracy_level_4 = torch.mean(train_binned_accuracy_level_4, dim=0).tolist()
        wandb.log({
            f"train_bin_{1 - i / n_time_bins}_accuracy_level_4": train_binned_accuracy_level_4[i]
            for i in range(n_time_bins)
        })
        print(train_binned_accuracy_level_4[::-1])
        avg_train_loss = epoch_loss / len(train_loader)
        print(f'Epoch {epoch + 1}, Loss: {avg_train_loss}')
        
        # Test loop, always outputs metrics for all levels, also reports f1-scores (but threshold is not tuned so these are lower bounds),
        # and balanced accuracy. If the F1 for level 4 goes up the checkpoint is saved.
        test_loss = 0
        labels = []
        preds = []
        level_4_nll = []
        log_preds_AD = []
        multihot_labels_AD = []

        classifier.eval()
        with torch.no_grad():
            pbar = tqdm(test_loader)
            for batch in pbar:
                x_BE, level_1, level_2, level_3, level_4, mask_frac = batch
                x_BE = x_BE.cuda()
                mask_frac = torch.tensor(mask_frac).cuda()
                labels_LBD = [level_1.cuda(), level_2.cuda(), level_3.cuda(), level_4.cuda()]
                log_preds_LBD = classifier.forward_hierarchical(x_BE, mask_frac)
                nll_loss, losses_batch = level_4_loss(log_preds_LBD, labels_LBD, reweight=reweight, smoothing=smoothing)
                test_loss += nll_loss.item()
                level_4_nll.append(losses_batch["nll_level_4"])
                log_preds_AD.extend(log_preds_LBD[-1].detach().clone().cpu())
                multihot_labels_AD.extend(labels_LBD[-1].detach().clone().cpu())
                pbar.desc = f'Test Epoch {epoch + 1}, Batch Loss: {nll_loss.item()}'
                del log_preds_LBD, losses_batch, nll_loss
                torch.cuda.empty_cache()

        preds = torch.exp(torch.stack(log_preds_AD))
        labels = torch.stack(multihot_labels_AD)

        level_4_nll = torch.mean(torch.tensor(level_4_nll)).item()

        f1_scores = {}
        mlf1s = MultilabelF1Score(num_labels=len(preds[0])).cuda()
        f1 = mlf1s(preds.cuda(), labels.cuda()).cpu()
        print(f"F1 for level 4: {f1}")

        balanced_accuracies_by_level = {}
        labels_BD = labels.clone()
        y_true_B = labels.argmax(dim=1)
        y_pred_B = preds.argmax(dim=1)
        y_correct_B = (y_true_B == y_pred_B)
        inv_class_ct_D = torch.nan_to_num(1 / labels.sum(dim=0), posinf=0)
        b_acc = y_correct_B.float() @ labels_BD @ inv_class_ct_D.T / len(torch.nonzero(inv_class_ct_D))
        balanced_accuracies_by_level[f"balanced_accuracy_level_4"] = b_acc.cpu().item()
        print(f"Balanced Accuracy for level 4: {b_acc.item()}")

        # bin accuracies by mask levels, in 10 bins from 0 to 1
        sns.set(style="whitegrid")
        fig = plt.figure(figsize=(10, 6))
        binned_accuracies = []
        mask_frac = torch.tensor(test_dataset.mask_level)
        for b in range(n_time_bins):
            mask_bin = (mask_frac * n_time_bins).int().cpu() == b
            mask_bin_preds = preds[mask_bin]
            mask_bin_labels = labels[mask_bin]
            mask_bin_acc = balanced_accuracies(mask_bin_preds, mask_bin_labels)
            binned_accuracies.append(mask_bin_acc)
        print(binned_accuracies[::-1])
        binned_accuracies_level_4 = binned_accuracies[::-1]
        plt.scatter((1 + np.arange(n_time_bins)) / n_time_bins, binned_accuracies_level_4, label="Accuracy", color="blue")
        plt.xticks(range(n_time_bins), [f"{i/n_time_bins:.1f}" for i in range(n_time_bins)])
        plt.yticks(np.arange(0, 1.1, 0.1))
        plt.ylim(0, 1)
        plt.xlim(0, 1)
        plt.xlabel("Frac Unmasked")
        plt.ylabel("Prediction Accuracy")
        plt.title("Noisy Predictor Accuracy as Sample Unmasks")
        plt.legend()
        wandb.log({"mask_level_bins": wandb.Image(fig)})
        plt.close()

        print(torch.sort(test_dataset.labels_4.sum(dim=0), descending=True))

        avg_test_loss = test_loss / len(test_loader)
        print(f'Test Loss: {avg_test_loss}')

        # Checkpoint on improvement of level 4 F1
        current_level4_f1 = f1
        if current_level4_f1 > best_level4_f1:
            best_level4_f1 = current_level4_f1
            torch.save(classifier.model.state_dict(), CHECKPOINT_FOLDER / wandb_hash / f'{model_name}_best_checkpoint_epoch_{epoch + 1}_f1_{current_level4_f1:.3f}.pt')
            print(f"Checkpoint saved at epoch {epoch + 1} with F1 Level 4: {current_level4_f1}")

        # Log metrics to wandb
        wandb.log({
            "train_loss": avg_train_loss,
            "test_loss": avg_test_loss,
            "nll_level_4": level_4_nll,
            "F1_level_4": f1.item(),
            **balanced_accuracies_by_level,
        }, step=(epoch + 1) * len(train_loader))

if __name__ == "__main__":
    # fire.Fire(main("esm1b"))
    fire.Fire(main)