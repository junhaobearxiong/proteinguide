import fire
import torch
import numpy as np
import pickle as pkl
import wandb
from pathlib import Path
from tqdm import tqdm
from torchmetrics.classification import MultilabelF1Score
from torch.utils.data import DataLoader
from pdg.esm_ec.src.model import Classifier, HierarchicalAggregation
from pdg.esm_ec.src.train import multilevel_loss, level_4_loss, balanced_accuracy
from pdg.esm_ec.src.data import ECEmbeddingDataset
from pdg.esm_ec.constants import SWISSPROT_EC_FOLDER, LEVEL_SETS, SWISSPROT_MASKED_DATASET_FOLDER, ModelType, CHECKPOINT_FOLDER, OUTPUT_FOLDER
import matplotlib.pyplot as plt
import seaborn as sns

# Initialize wandb run. Replace 'protein_training' with your desired project name.
def main(model: str, use_overrep: bool = True, batch_size: int = 15360, lr: float = 0.001, unmasked_only=False, use_all_params: bool = False, init_from_clean: bool = True, hierarchical: bool = False, reweight: bool = False, smoothing: bool = True, adapter: bool = False):
    wandb.init(project="noisy_classifier_training")
    wandb_hash = wandb.run.id
    if not (CHECKPOINT_FOLDER / wandb_hash).exists():
        (CHECKPOINT_FOLDER / wandb_hash).mkdir()
    if not (OUTPUT_FOLDER / wandb_hash).exists():
        (OUTPUT_FOLDER / wandb_hash).mkdir()

    with open(SWISSPROT_EC_FOLDER / LEVEL_SETS, "rb") as f:
        level_ec_to_idx = pkl.load(f)

    if model == "esm1b":
        model_name = "esm1b"
        model = ModelType.ESM1
    elif model == "esm3":
        model_name = "esm3"
        model = ModelType.ESM3


    train_split, test_split = "train", "test"
    if use_overrep:
        train_split += "_overrep"
        test_split += "_overrep"
    train_dataset = ECEmbeddingDataset.from_file(dataset_folder=SWISSPROT_MASKED_DATASET_FOLDER, split=train_split, model=model, include_mask_level=True)
    test_dataset = ECEmbeddingDataset.from_file(dataset_folder=SWISSPROT_MASKED_DATASET_FOLDER, split=test_split, model=model, include_mask_level=True)
    
    if unmasked_only:
        train_unmasked_indices = torch.where(torch.tensor(train_dataset.mask_level) == 0)[0]
        train_dataset = train_dataset.split(train_unmasked_indices)
        print(f"Train dataset size after unmasked split: {len(train_dataset)}")
        test_unmasked_indices = torch.where(torch.tensor(test_dataset.mask_level) == 0)[0]
        test_dataset = test_dataset.split(test_unmasked_indices)
        print(f"Test dataset size after unmasked split: {len(test_dataset)}")
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Test dataset size: {len(test_dataset)}")

    levels_dict = level_ec_to_idx
    label_mask = train_dataset.label_masks()[4-1]
    classifier = Classifier(levels_dict=levels_dict, model=model, init_from_clean=init_from_clean, label_mask=label_mask, use_adapter=adapter)
    classifier = HierarchicalAggregation(levels_dict=levels_dict, classifier=classifier)

    classifier.cuda()
    if use_all_params:
        opt = torch.optim.AdamW(classifier.train_parameters(), lr=lr)
    else:
        opt = torch.optim.Adam(classifier.parameters(), lr=lr)

    # Initialize best F1 for level 4 for checkpointing.
    best_level4_f1 = 0

    for epoch in range(10):
        epoch_loss = 0
        classifier.train()
        pbar = tqdm(train_loader)
        for batch in pbar:
            x_BE, level_1, level_2, level_3, level_4, mask_frac = batch
            x_BE = x_BE.cuda()
            mask_frac = mask_frac.cuda()
            labels_LBD = [level_1.cuda(), level_2.cuda(), level_3.cuda(), level_4.cuda()]
            if hierarchical:
                log_preds_LBD = classifier(x_BE, mask_frac=mask_frac)
                loss, level_losses = multilevel_loss(log_preds_LBD, labels_LBD, reweight=reweight, smoothing=smoothing)
            else:
                log_preds_LBD = classifier.model(x_BE, mask_frac=mask_frac)
                loss, level_losses = level_4_loss(log_preds_LBD, labels_LBD)
            loss.backward()
            opt.step()
            opt.zero_grad()
            epoch_loss += loss.item()
            pbar.desc = f'Epoch {epoch + 1}, Batch Loss: {loss.item()}'
        avg_train_loss = epoch_loss / len(train_loader)
        print(f'Epoch {epoch + 1}, Loss: {avg_train_loss}')
        
        test_loss = 0
        classifier.eval()
        labels = [[], [], [], []]
        preds = [[], [], [], []]
        losses = {f"nll_level_{i+1}": [] for i in range(4)}
        with torch.no_grad():
            x_BE, level_1, level_2, level_3, level_4, mask_frac = test_dataset.embeddings, test_dataset.labels_1, test_dataset.labels_2, test_dataset.labels_3, test_dataset.labels_4, test_dataset.mask_level
            x_BE = x_BE.cuda()
            mask_frac = torch.Tensor(mask_frac).cuda()
            labels_LBD = [level_1.cuda(), level_2.cuda(), level_3.cuda(), level_4.cuda()]
            log_preds_LBD = classifier(x_BE, mask_frac=mask_frac)
            nll_loss, losses_batch = multilevel_loss(log_preds_LBD, labels_LBD)
            test_loss += nll_loss
            for level in losses:
                losses[level].append(losses_batch[level])
            for pred_list, label_list, log_preds, multihot_labels in zip(preds, labels, log_preds_LBD, labels_LBD):
                for pred, label in zip(log_preds, multihot_labels):
                    if -1 in label:
                        continue
                    pred_list.append(torch.exp(pred.clone().detach()))
                    label_list.append(label)
        for level in losses:
            losses[level] = torch.mean(torch.tensor(losses[level])).item()
        
        f1_scores = {}
        for i in range(len(preds)):
            preds[i] = torch.stack(preds[i])
            labels[i] = torch.stack(labels[i])
            mlf1s = MultilabelF1Score(num_labels=len(preds[i][0])).cuda()
            f1 = mlf1s(preds[i], labels[i])
            f1_scores[f'F1_level_{i + 1}'] = f1
            print(f"F1 for level {i + 1}: {f1}")

        balanced_accuracies = {}
        for i in range(len(preds)):
            b_acc = balanced_accuracy(preds[i], labels[i])
            balanced_accuracies[f"balanced_accuracy_level_{i + 1}"] = b_acc.cpu().item()
            print(f"Balanced Accuracy for level {i + 1}: {b_acc.item()}")


        # bin accuracies by mask levels, in 10 bins from 0 to 1
        mask_levels = mask_frac.cpu().numpy()
        mask_levels = np.clip(mask_levels, 0, 1)
        mask_bins = np.linspace(0, 1, 11)
        mask_bins = np.digitize(mask_levels, mask_bins) - 1
        mask_bins = np.clip(mask_bins, 0, 9)
        # plot with matplotlib and log the figure to wandb
        sns.set(style="whitegrid")
        fig = plt.figure(figsize=(10, 6))
        binned_accuracies = []
        for i in range(10):
            mask_bin = mask_bins == i
            mask_bin_preds = preds[4-1][mask_bin]
            mask_bin_labels = labels[4-1][mask_bin]
            mask_bin_acc = (mask_bin_preds.argmax(dim=1) == mask_bin_labels.argmax(dim=1)).float().mean()
            binned_accuracies.append(mask_bin_acc.item())
        plt.scatter((1 + np.arange(10)) / 10, binned_accuracies, label="Accuracy", color="blue")
        plt.xticks(range(10), [f"{i/10:.1f}" for i in range(10)])
        plt.yticks(np.arange(0, 1.1, 0.1))
        plt.ylim(0, 1)
        plt.xlim(0, 1)
        plt.xlabel("Mask Level")
        plt.ylabel("Prediction Accuracy")
        plt.title("Predicted Labels by Mask Level Bin")
        plt.legend()
        wandb.log({"mask_level_bins": wandb.Image(fig)})
        plt.savefig(OUTPUT_FOLDER / wandb_hash / f'{model_name}_mask_level_bins_epoch_{epoch + 1}.png')
        plt.close()

        print(binned_accuracies)

        
        # avg_test_loss = test_loss / len(test_loader)
        avg_test_loss = test_loss
        print(f'Test Loss: {avg_test_loss}')

        # Checkpoint on improvement of level 4 F1
        current_level4_f1 = f1_scores['F1_level_4']
        if current_level4_f1 > best_level4_f1:
            best_level4_f1 = current_level4_f1
            torch.save(classifier.state_dict(), CHECKPOINT_FOLDER / wandb_hash / f'{model_name}_best_checkpoint_epoch_{epoch + 1}_f1_{current_level4_f1:.3f}.pt')
            print(f"Checkpoint saved at epoch {epoch + 1} with F1 Level 4: {current_level4_f1}")

        # Log metrics to wandb
        wandb.log({
            "epoch": epoch + 1,
            # "train_loss": avg_train_loss,
            "test_loss": avg_test_loss,
            **losses,
            **f1_scores,
            **balanced_accuracies,
        })

if __name__ == "__main__":
    fire.Fire(main("esm1b"))