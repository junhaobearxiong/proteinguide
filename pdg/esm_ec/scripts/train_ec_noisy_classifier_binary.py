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
from pdg.esm_ec.src.model import BinaryClassifier, ECAggregate
from pdg.esm_ec.src.train import multilevel_loss, level_4_loss, balanced_accuracies
from pdg.esm_ec.src.data import ECEmbeddingDataset
from pdg.esm_ec.constants import SWISSPROT_EC_FOLDER, OUTPUT_FOLDER, LEVEL_SETS, SWISSPROT_MASKED_DATASET_FOLDER, ModelType, CHECKPOINT_FOLDER
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Optional

def main(
    ec_idx: int,
    model: str = "esm3",
    batch_size: int = 15360,
    lr: float = 0.001,
    reweight: Optional[float] = None,
    smoothing: bool = True,
    epochs: int = 100,
):
    n_time_bins = 10
    wandb.init(project="noisy_classifier_training_class_binary")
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

    train_split, test_split = "train_overrep", "test_overrep"
    # train_split, test_split = "train_debug", "test_debug"
    train_dataset = ECEmbeddingDataset.from_file(SWISSPROT_MASKED_DATASET_FOLDER, split=train_split, model=model, include_mask_level=True)
    train_dataset.to_class_dataset(ec_idx)
    top_k_test_dataset = ECEmbeddingDataset.from_file(SWISSPROT_MASKED_DATASET_FOLDER, split=test_split, model=model, include_mask_level=True)
    top_k_test_dataset.to_class_dataset(ec_idx)
    test_dataset = top_k_test_dataset
    label_mask = train_dataset.label_masks()[4-1]
    idx_to_ec = level_ec_to_idx["level_4"]
    ec_str = idx_to_ec[ec_idx]
    classifier = BinaryClassifier(ec=ec_str)
    print(f"Training classifier for EC {ec_str} with {train_dataset.labels_4[:, 1].sum()} positive samples in training set out of {len(train_dataset)} total samples.")
    print(f"Testing classifier for EC {ec_str} with {test_dataset.labels_4[:, 1].sum()} positive samples in test set out of {len(test_dataset)} total samples.")
    classifier.cuda()
    if reweight is not None:
        class_weights = torch.tensor([1.0 - reweight, reweight])
        n_per_class = train_dataset.labels_4.sum(dim=0)
        print(f"Using weighted random sampler with class weights {class_weights}")
        class_weights /= n_per_class
        weights = (train_dataset.labels_4 * class_weights).sum(dim=1)
        sampler = WeightedRandomSampler(weights=weights, num_samples=len(weights), replacement=True)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    else:
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
    opt = torch.optim.Adam(classifier.parameters(), lr=lr)

    best_level4_f1 = 0 # for checkpointing
    
    for epoch in range(epochs):
        # Training loop - uses only leaf labels (level 4)
        epoch_loss = 0
        pbar = tqdm(train_loader)
        train_binned_accuracy_level_4 = []
        bin_counts = [0] * n_time_bins
        classifier.train()
        
        for batch in pbar:
            # Unpack batch data
            x_BE, level_1, level_2, level_3, level_4, mask_frac = batch
            x_BE = x_BE.cuda()
            mask_frac = torch.tensor(mask_frac).cuda()
            labels_BD = level_4.cuda()
            log_preds_BD = classifier(x_BE)
            loss = F.nll_loss(log_preds_BD, labels_BD.argmax(dim=1))
            level_losses = {"nll_level_4": loss.item()}
            loss.backward()
            opt.step()
            opt.zero_grad()

            # Logging
            epoch_loss += loss.item()
            pbar.desc = f'Train Epoch {epoch + 1}, Batch Loss: {loss.item()}'
            wandb.log({
                "train_loss": loss.item(),
                "train_loss_level_4": level_losses["nll_level_4"],
            })

            # Calculate binned accuracy for different mask levels
            batch_binned_acc = []
            for b in range(n_time_bins):
                mask_bin = (mask_frac * n_time_bins).int() == b
                bin_counts[b] += mask_bin.sum()
                mask_bin_preds = log_preds_BD[mask_bin]
                mask_bin_labels = labels_BD[mask_bin]
                mask_bin_acc = balanced_accuracies(mask_bin_preds, mask_bin_labels)
                batch_binned_acc.append(mask_bin_acc)
            train_binned_accuracy_level_4.append(batch_binned_acc)
        
        # Aggregate and log binned accuracies
        train_binned_accuracy_level_4 = torch.tensor(train_binned_accuracy_level_4)
        train_binned_accuracy_level_4 = torch.mean(train_binned_accuracy_level_4, dim=0).tolist()
        wandb.log({
            f"train_bin_{1 - i / n_time_bins}_accuracy_level_4": train_binned_accuracy_level_4[i]
            for i in range(n_time_bins)
        })
        print(train_binned_accuracy_level_4[::-1])
        avg_train_loss = epoch_loss / len(train_loader)
        print(f'Epoch {epoch + 1}, Loss: {avg_train_loss}')
        
        # Test loop - computes F1 for level 4
        test_loss = 0
        val_labels = [[], [], [], []]  # Store labels for each hierarchy level
        val_preds = [[], [], [], []]   # Store predictions for each hierarchy level
        losses = {f"nll_level_4": []}
        log_preds_AD = []    # Log predictions for all levels
        multihot_labels_AD = [] # Multi-hot labels for all levels

        classifier.eval()
        with torch.no_grad():
            pbar = tqdm(test_loader)
            for batch in pbar:
                x_BE, level_1, level_2, level_3, level_4, mask_frac = batch
                x_BE = x_BE.cuda()
                mask_frac = torch.tensor(mask_frac).cuda()
                labels_BD = level_4.cuda()
                log_preds_BD = classifier(x_BE)
                nll_loss = F.nll_loss(log_preds_BD, labels_BD.argmax(dim=1))
                test_loss += nll_loss.item()
                
                # Accumulate predictions and labels for all levels
                losses["nll_level_4"].append(nll_loss.item())
                log_preds_AD.extend(log_preds_BD.detach().clone().cpu())
                multihot_labels_AD.extend(labels_BD.detach().clone().cpu())

                pbar.desc = f'Test Epoch {epoch + 1}, Batch Loss: {nll_loss.item()}'

                del log_preds_BD, nll_loss
                torch.cuda.empty_cache()

        # Convert accumulated predictions and labels to tensors
        log_preds_AD = torch.stack(log_preds_AD)
        val_preds = torch.exp(log_preds_AD)
        val_labels = torch.stack(multihot_labels_AD)

        # Calculate average losses for each level
        losses["nll_level_4"] = torch.mean(torch.tensor(losses["nll_level_4"])).item()

        # Calculate F1 scores for each hierarchy level
        f1_scores = {}
        mlf1s = MultilabelF1Score(num_labels=len(val_preds[0])).cuda()
        f1 = mlf1s(val_preds.cuda(), val_labels.cuda()).cpu()
        f1_scores[f'F1_level_4'] = f1.item()
        print(f"F1 for level 4: {f1}")

        # Calculate balanced accuracies for each hierarchy level
        balanced_accuracies_by_level = {}
        labels_BD = val_labels.clone()
        y_true_B = val_labels.argmax(dim=1)
        y_pred_B = val_preds.argmax(dim=1)
        y_correct_B = (y_true_B == y_pred_B)
        inv_class_ct_D = torch.nan_to_num(1 / val_labels.sum(dim=0), posinf=0)
        b_acc = y_correct_B.float() @ labels_BD @ inv_class_ct_D.T / len(torch.nonzero(inv_class_ct_D))
        balanced_accuracies_by_level[f"balanced_accuracy_level_4"] = b_acc.cpu().item()
        class_accuracies = y_correct_B.float() @ labels_BD / labels_BD.sum(dim=0)
        balanced_accuracies_by_level[f"balanced_accuracy_pos_label"] = class_accuracies[1].cpu().item()
        print(f"Balanced Accuracy for level 4: {b_acc.item()} ({class_accuracies})")

        # Calculate and plot binned accuracies by mask levels
        sns.set(style="whitegrid")
        fig = plt.figure(figsize=(10, 6))
        binned_accuracies = [[], [], [], []]
        mask_frac = torch.tensor(test_dataset.mask_level)
        
        # Calculate accuracy for each mask fraction bin and hierarchy level
        for b in range(n_time_bins):
            mask_bin = (mask_frac * n_time_bins).int().cpu() == b
            mask_bin_preds = val_preds[mask_bin]
            mask_bin_labels = val_labels[mask_bin]
            mask_bin_acc = balanced_accuracies(mask_bin_preds, mask_bin_labels)
            binned_accuracies[3].append(mask_bin_acc)
        print(binned_accuracies[3][::-1])

        # Plot level 4 accuracy vs fraction unmasked
        binned_accuracies_level_4 = binned_accuracies[4-1][::-1]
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
        pos_class_xe = -log_preds_AD[:, 1][val_labels[:, 1] == 1].mean().item()
        print(f"Pos class cross-entropy: {pos_class_xe}")
        tpr = ((val_preds.argmax(dim=1) == 1) & (val_labels.argmax(dim=1) == 1)).sum().item() / (val_labels.argmax(dim=1) == 1).sum().item()
        print(f"True positive rate: {tpr}")

        # Checkpoint model if level 4 F1 score improves
        current_level4_f1 = f1_scores['F1_level_4']
        if current_level4_f1 > best_level4_f1:
            best_level4_f1 = current_level4_f1
            torch.save(classifier.model.state_dict(), CHECKPOINT_FOLDER / wandb_hash / f'{model_name}_best_checkpoint_epoch_{epoch + 1}_f1_{current_level4_f1:.3f}.pt')
            print(f"Checkpoint saved at epoch {epoch + 1} with F1 Level 4: {current_level4_f1}")

        # Log all metrics to wandb
        wandb.log({
            "train_loss": avg_train_loss,
            "test_loss": avg_test_loss,
            **losses,
            **f1_scores,
            **balanced_accuracies_by_level,
        })

    torch.save(classifier.model.state_dict(), CHECKPOINT_FOLDER / wandb_hash / f'{model_name}_final.pt')

if __name__ == "__main__":
    fire.Fire(main)