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
    train_dataset = ECEmbeddingDataset.from_file(SWISSPROT_MASKED_DATASET_FOLDER, split=train_split, model=model, include_mask_level=True)
    top_k_test_dataset = ECEmbeddingDataset.from_file(SWISSPROT_MASKED_DATASET_FOLDER, split=test_split + "_overrep", model=model, include_mask_level=True)
    test_dataset = top_k_test_dataset
    label_mask = train_dataset.label_masks()[4-1]

    class BinnedEnsemble(torch.nn.Module):
        def __init__(self, levels_dict, label_mask=None, time_disc=0.1):
            super().__init__()
            level_4_len = len(levels_dict["level_4"])
            
            # Validate time discretization parameter
            if time_disc <= 0:
                raise ValueError("time_disc must be in (0, 1]") # since need to include the endpoints for 0 and 1 in time
            if time_disc > 1:
                print("Warning, only one model will be used, time_disc effectively set to 1.0")
                n_models = 1
            else:
                n_models = int(1 / self.time_disc) + 1
            
            self.time_disc = time_disc
            self.output_dim = len(label_mask) if label_mask is not None else level_4_len

            # In practice, we don't actually use an ensemble anymore
            self.model = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(Classifier.ESM3_EMBEDDING_SIZE, 2 * Classifier.ESM3_EMBEDDING_SIZE),
                    nn.GELU(),
                    nn.Linear(2 * Classifier.ESM3_EMBEDDING_SIZE, 2 * Classifier.ESM3_EMBEDDING_SIZE),
                    nn.GELU(),
                    nn.Linear(2 * Classifier.ESM3_EMBEDDING_SIZE, self.output_dim),
                ) for _ in range(n_models) 
            ])
            
            # Embedding layer for time discretization (one-hot encoding)
            # this allows us to route samples to the correct model based on time
            self.embed_time = nn.Embedding(len(self.model), len(self.model)) # to convert time to the model to use
            self.embed_time.weight = nn.Parameter(torch.eye(len(self.model)), requires_grad=False)

            if label_mask is not None:
                # Create mapping from output classes to EC classes
                output_to_ec = torch.zeros((level_4_len, self.output_dim))
                for i_out, i_ec in enumerate(label_mask):
                    output_to_ec[i_ec, i_out] = 1.0
                output_to_ec = nn.Parameter(output_to_ec, requires_grad=False)
                
                # Create mask for non-labeled classes (set to large negative value)
                non_label_mask = nn.Parameter(torch.ones((level_4_len)), requires_grad=False)
                non_label_mask[label_mask] = 0.0
                non_label_mask *= -1e6

                # Linear layer to map from reduced output space to full EC space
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
                model_preds_BC = torch.zeros((x.shape[0], self.output_dim), device=x.device)
                for i in range(len(self.model)):
                    mask_bin = t_bins == i
                    if mask_bin.sum() > 0:
                        model_preds_BC[mask_bin] = self.model[i](x[mask_bin])
            logits_BC = nn.LogSoftmax(dim=1)(model_preds_BC)
            return logits_BC

        def forward_hierarchical(self, x, t):
            class_logits = self(x, t)
            
            # Map to EC space if label masking is used
            if self.output_to_ec is None:
                ec_logits = class_logits
            else:
                ec_logits = self.output_to_ec(class_logits)
            
            # Aggregate to all hierarchy levels
            four_level_logits = self.aggregate(ec_logits)
            return four_level_logits

    classifier = BinnedEnsemble(level_ec_to_idx, time_disc=(1 / num_bins))
    classifier.cuda()

    if num_bins < 1:
        assert len(classifier.model) == 1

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
            labels_LBD = [level_1.cuda(), level_2.cuda(), level_3.cuda(), level_4.cuda()]
            log_preds_BD = classifier(x_BE, mask_frac)
            loss, level_losses = level_4_loss(log_preds_BD, labels_LBD, reweight=reweight, smoothing=smoothing)
            loss.backward()
            opt.step()
            opt.zero_grad()

            # Logging
            epoch_loss += loss.item()
            pbar.desc = f'Train Epoch {epoch + 1}, Batch Loss: {loss.item()}'
            wandb.log({
                "train_loss": loss.item(),
                "train_loss_level_4": level_losses["nll_level_4"],
            }, step=(epoch * len(train_loader) + pbar.n))

            # Calculate binned accuracy for different mask levels
            batch_binned_acc = []
            for b in range(n_time_bins):
                mask_bin = (mask_frac * n_time_bins).int() == b
                bin_counts[b] += mask_bin.sum()
                mask_bin_preds = log_preds_BD[mask_bin]
                mask_bin_labels = labels_LBD[3][mask_bin]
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
        
        # Test loop - evaluates all hierarchy levels and computes F1 scores
        test_loss = 0
        labels = [[], [], [], []]  # Store labels for each hierarchy level
        preds = [[], [], [], []]   # Store predictions for each hierarchy level
        losses = {f"nll_level_{i+1}": [] for i in range(4)}
        log_preds_LAD = [[], [], [], []]      # Log predictions for all levels
        multihot_labels_LAD = [[], [], [], []] # Multi-hot labels for all levels

        classifier.eval()
        with torch.no_grad():
            pbar = tqdm(test_loader)
            for batch in pbar:
                x_BE, level_1, level_2, level_3, level_4, mask_frac = batch
                x_BE = x_BE.cuda()
                mask_frac = torch.tensor(mask_frac).cuda()
                labels_LBD = [level_1.cuda(), level_2.cuda(), level_3.cuda(), level_4.cuda()]
                log_preds_LBD = classifier.forward_hierarchical(x_BE, mask_frac)
                nll_loss, losses_batch = multilevel_loss(log_preds_LBD, labels_LBD, reweight=reweight, smoothing=smoothing)
                test_loss += nll_loss.item()
                
                # Accumulate predictions and labels for all levels
                for i, level in enumerate(losses):
                    losses[level].append(losses_batch[level])
                    log_preds_LAD[i].extend(log_preds_LBD[i].detach().clone().cpu())
                    multihot_labels_LAD[i].extend(labels_LBD[i].detach().clone().cpu())
                
                pbar.desc = f'Test Epoch {epoch + 1}, Batch Loss: {nll_loss.item()}'

                del log_preds_LBD, losses_batch, nll_loss
                torch.cuda.empty_cache()

        # Convert accumulated predictions and labels to tensors
        for i, (log_preds, multihot_labels) in enumerate(zip(log_preds_LAD, multihot_labels_LAD)):
            preds[i] = torch.exp(torch.stack(log_preds))
            labels[i] = torch.stack(multihot_labels)

        # Calculate average losses for each level
        for level in losses:
            losses[level] = torch.mean(torch.tensor(losses[level])).item()

        # Calculate F1 scores for each hierarchy level
        f1_scores = {}
        for i in range(len(preds)):
            mlf1s = MultilabelF1Score(num_labels=len(preds[i][0])).cuda()
            f1 = mlf1s(preds[i].cuda(), labels[i].cuda()).cpu()
            f1_scores[f'F1_level_{i + 1}'] = f1
            print(f"F1 for level {i + 1}: {f1}")

        # Calculate balanced accuracies for each hierarchy level
        balanced_accuracies_by_level = {}
        for i in range(len(preds)):
            labels_BD = labels[i].clone()
            y_true_B = labels[i].argmax(dim=1)
            y_pred_B = preds[i].argmax(dim=1)
            y_correct_B = (y_true_B == y_pred_B)
            inv_class_ct_D = torch.nan_to_num(1 / labels[i].sum(dim=0), posinf=0)
            b_acc = y_correct_B.float() @ labels_BD @ inv_class_ct_D.T / len(torch.nonzero(inv_class_ct_D))
            balanced_accuracies_by_level[f"balanced_accuracy_level_{i + 1}"] = b_acc.cpu().item()
            print(f"Balanced Accuracy for level {i + 1}: {b_acc.item()}")

        # Calculate and plot binned accuracies by mask levels
        sns.set(style="whitegrid")
        fig = plt.figure(figsize=(10, 6))
        binned_accuracies = [[], [], [], []]
        mask_frac = torch.tensor(test_dataset.mask_level)
        
        # Calculate accuracy for each mask fraction bin and hierarchy level
        for l in range(4):
            for b in range(n_time_bins):
                mask_bin = (mask_frac * n_time_bins).int().cpu() == b
                mask_bin_preds = preds[l][mask_bin]
                mask_bin_labels = labels[l][mask_bin]
                mask_bin_acc = balanced_accuracies(mask_bin_preds, mask_bin_labels)
                binned_accuracies[l].append(mask_bin_acc)
            print(binned_accuracies[l][::-1])
        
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
        }, step=(epoch + 1) * len(train_loader))

if __name__ == "__main__":
    fire.Fire(main)