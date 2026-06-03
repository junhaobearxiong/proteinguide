import fire
import torch
import torch.nn as nn
import numpy as np
import pickle as pkl
import wandb
from pathlib import Path
from tqdm import tqdm
from torchmetrics.classification import MultilabelF1Score
from torch.utils.data import DataLoader, WeightedRandomSampler
from pdg.esm_ec.src.model import Classifier, HierarchicalAggregation
from pdg.esm_ec.src.train import multilevel_loss, level_4_loss
from pdg.esm_ec.src.data import ECEmbeddingDataset
from pdg.esm_ec.constants import SWISSPROT_EC_FOLDER, LEVEL_SETS, SWISSPROT_UNMASKED_DATASET_FOLDER, ModelType, CHECKPOINT_FOLDER

# Initialize wandb run. Replace 'protein_training' with your desired project name.
def main(
    model: str = "esm3",
    # use_overrep: bool = False,
    batch_size: int = 15360,
    lr: float = 0.001,
    hierarchical: bool = True,
    reweight: bool = False,
    smoothing: bool = True,
    all_params: bool = True,
    init_from_clean: bool = True,
    split: str = "overrep",
):
    wandb.init(project="clean_classifier_training_single")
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
    if split is not None:
        train_split += "_" + split
        test_split += "_" + split
    train_dataset = ECEmbeddingDataset.from_file(SWISSPROT_UNMASKED_DATASET_FOLDER, split=train_split, model=model)
    test_dataset = ECEmbeddingDataset.from_file(SWISSPROT_UNMASKED_DATASET_FOLDER, split=test_split, model=model)

    label_mask = train_dataset.label_masks()[4-1]
    class BinaryClassifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Sequential(
                nn.Linear(Classifier.ESM3_EMBEDDING_SIZE, 128),
                nn.ReLU(),
                nn.Linear(128, len(label_mask)),
            )

        def forward(self, x):
            return nn.LogSoftmax(dim=1)(self.model(x))

    def contract_level4(level_4_tensor):
        # level_4_contracted = torch.zeros((level_4_tensor.shape[0], 2)).cuda()
        # non_enz_indices = (level_4_tensor[:, 0] == 1)
        # level_4_contracted[non_enz_indices, 0] = 1
        # level_4_contracted[~non_enz_indices, 1] = 1
        return level_4_tensor[:, label_mask]
    
    train_dataset.labels_4 = contract_level4(train_dataset.labels_4)
    test_dataset.labels_4 = contract_level4(test_dataset.labels_4)
    # classifier = Classifier(levels_dict=levels_dict, model=model, init_from_clean=init_from_clean, label_mask=label_mask)
    # classifier = HierarchicalAggregation(levels_dict=levels_dict, classifier=classifier)
    classifier = BinaryClassifier()
    classifier.cuda()

    # class_weights = torch.nan_to_num(1 / train_dataset.labels_4.sum(dim=0), posinf=0)
    # sample_weights = class_weights[torch.argmax(train_dataset.labels_4, dim=1)]
    # sampler = WeightedRandomSampler(
    #     weights=sample_weights,
    #     num_samples=len(sample_weights),
    #     replacement=True
    # )

    # train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    # if not all_params or init_from_clean:
    #     opt = torch.optim.AdamW(classifier.train_parameters(), lr=lr)
    # else:
    opt = torch.optim.Adam(classifier.parameters(), lr=lr)

    best_level4_f1 = 0 # for checkpointing
    for epoch in range(20):

        # if init_from_clean and epoch == 5 and all_params:
        #     opt = torch.optim.AdamW(classifier.parameters())

        # Training loop, optionally uses hierarchical aggregation to get signal from other levels
        # otherwise just uses the leaf labels
        epoch_loss = 0
        classifier.train()
        pbar = tqdm(train_loader)
        for batch in pbar:
            x_BE, level_1, level_2, level_3, level_4 = batch
            x_BE = x_BE.cuda()
            labels_LBD = [level_1.cuda(), level_2.cuda(), level_3.cuda(), level_4.cuda()]
            # if hierarchical:
            #     log_preds_LBD = classifier(x_BE)
            #     loss, level_losses = multilevel_loss(log_preds_LBD, labels_LBD, reweight=reweight, smoothing=smoothing)
            # else:
            log_preds_LBD = classifier(x_BE)
            log_preds_LBD = [[], [], [], log_preds_LBD]
            loss, level_losses = level_4_loss(log_preds_LBD, labels_LBD, reweight=reweight)
            loss.backward()
            opt.step()
            opt.zero_grad()
            epoch_loss += loss.item()
            pbar.desc = f'Epoch {epoch + 1}, Batch Loss: {loss.item()}'
            wandb.log({
                "train_loss": loss.item(),
                "train_loss_level_4": level_losses["nll_level_4"],
            }, step=(epoch * len(train_loader) + pbar.n))
            if hierarchical:
                wandb.log({
                    "train_loss_level_1": level_losses["nll_level_1"],
                    "train_loss_level_2": level_losses["nll_level_2"],
                    "train_loss_level_3": level_losses["nll_level_3"],
                }, step=(epoch * len(train_loader) + pbar.n))
        avg_train_loss = epoch_loss / len(train_loader)
        print(f'Epoch {epoch + 1}, Loss: {avg_train_loss}')
        
        # Test loop, always outputs metrics for all levels, also reports f1-scores (but threshold is not tuned so these are lower bounds),
        # and balanced accuracy. If the F1 for level 4 goes up the checkpoint is saved.
        test_loss = 0
        classifier.eval()
        labels = [[], [], [], []]
        preds = [[], [], [], []]
        losses = {f"nll_level_{i+1}": [] for i in range(4)}
        with torch.no_grad():
            x_BE, level_1, level_2, level_3, level_4 = test_dataset.embeddings, test_dataset.labels_1, test_dataset.labels_2, test_dataset.labels_3, test_dataset.labels_4
            x_BE = x_BE.cuda()
            labels_LBD = [level_1.cuda(), level_2.cuda(), level_3.cuda(), level_4.cuda()]
            log_preds_LBD = classifier(x_BE)
            log_preds_LBD = [[], [], [], log_preds_LBD]
            nll_loss, losses_batch = level_4_loss(log_preds_LBD, labels_LBD, reweight=reweight, smoothing=smoothing)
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
            if len(preds[i]) == 0:
                continue
            preds[i] = torch.stack(preds[i])
            labels[i] = torch.stack(labels[i])
            mlf1s = MultilabelF1Score(num_labels=len(preds[i][0])).cuda()
            f1 = mlf1s(preds[i], labels[i])
            f1_scores[f'F1_level_{i + 1}'] = f1
            print(f"F1 for level {i + 1}: {f1}")

        balanced_accuracies = {}
        for i in range(len(preds)):
            if len(preds[i]) == 0:
                continue
            labels_BD = labels[i].clone()
            y_true_B = labels[i].argmax(dim=1)
            y_pred_B = preds[i].argmax(dim=1)
            y_correct_B = (y_true_B == y_pred_B)
            inv_class_ct_D = torch.nan_to_num(1 / labels[i].sum(dim=0), posinf=0)
            b_acc = y_correct_B.float() @ labels_BD @ inv_class_ct_D.T / len(inv_class_ct_D)
            balanced_accuracies[f"balanced_accuracy_level_{i + 1}"] = b_acc.cpu().item()
            print(f"Balanced Accuracy for level {i + 1}: {b_acc.item()}")

        avg_test_loss = test_loss
        print(f'Test Loss: {avg_test_loss}')

        # Checkpoint on improvement of level 4 F1
        current_level4_f1 = f1_scores['F1_level_4']
        if current_level4_f1 > best_level4_f1:
            best_level4_f1 = current_level4_f1
            torch.save(classifier.model.state_dict(), CHECKPOINT_FOLDER / wandb_hash / f'{model_name}_best_checkpoint_epoch_{epoch + 1}_f1_{current_level4_f1:.3f}.pt')
            print(f"Checkpoint saved at epoch {epoch + 1} with F1 Level 4: {current_level4_f1}")

        # Log metrics to wandb
        wandb.log({
            "epoch": epoch + 1,
            "train_loss": avg_train_loss,
            "test_loss": avg_test_loss,
            **losses,
            **f1_scores,
            **balanced_accuracies,
        }, step=(epoch + 1) * len(train_loader))

if __name__ == "__main__":
    # fire.Fire(main("esm1b"))
    fire.Fire(main)