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
from pdg.esm_ec.src.model import SingleClassifier
from pdg.esm_ec.src.train import multilevel_loss, level_4_loss, balanced_accuracies
from pdg.esm_ec.src.data import ECEmbeddingDataset
from pdg.esm_ec.constants import SWISSPROT_EC_FOLDER, OUTPUT_FOLDER, LEVEL_SETS, SWISSPROT_MASKED_DATASET_FOLDER, ModelType, CHECKPOINT_FOLDER
import matplotlib.pyplot as plt
import seaborn as sns

# Initialize wandb run. Replace 'protein_training' with your desired project name.
def main(
    model: str = "esm3",
    num_bins = 10,
    batch_size: int = 15360,
    # batch_size: int = 100,
    lr: float = 0.001,
    reweight: bool = False,
    smoothing: bool = True,
    split: str = "overrep",
    epochs: int = 50,
):
    wandb.init(project="noisy_classifier_training_single")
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

    train_dataset = ECEmbeddingDataset.from_file(SWISSPROT_MASKED_DATASET_FOLDER, split=train_split, model=model, include_mask_level=True)
    test_dataset = ECEmbeddingDataset.from_file(SWISSPROT_MASKED_DATASET_FOLDER, split=test_split, model=model, include_mask_level=True)
    label_mask = train_dataset.label_masks()[4-1]
    print(len(label_mask))
    # with open(SWISSPROT_EC_FOLDER / "label_mask_temp.pkl", "wb") as f:
    #     pkl.dump(label_mask, f)
    # with open(SWISSPROT_EC_FOLDER / "label_mask_temp.pkl", "rb") as f:
    #     label_mask = pkl.load(f)

    # train_dataset = train_dataset.split(list(range(batch_size)))
    # test_dataset = test_dataset.split(list(range(batch_size)))
    # train_dataset.write_to_folder(SWISSPROT_MASKED_DATASET_FOLDER, split="train_debug", model=model)
    # test_dataset.write_to_folder(SWISSPROT_MASKED_DATASET_FOLDER, split="test_debug", model=model)
    # train_dataset = ECEmbeddingDataset.from_file(SWISSPROT_MASKED_DATASET_FOLDER, split="train_debug", model=model, include_mask_level=True)
    # test_dataset = ECEmbeddingDataset.from_file(SWISSPROT_MASKED_DATASET_FOLDER, split="test_debug", model=model, include_mask_level=True)

    train_dataset.labels_4 = train_dataset.labels_4[:, label_mask]
    test_dataset.labels_4 = test_dataset.labels_4[:, label_mask]

    


    classifier = SingleClassifier(label_mask, level_ec_to_idx, time_disc=(1 / num_bins))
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
    for epoch in range(epochs):

        # if init_from_clean and epoch == 5 and all_params:
        #     opt = torch.optim.AdamW(classifier.parameters())

        # Training loop, optionally uses hierarchical aggregation to get signal from other levels
        # otherwise just uses the leaf labels
        epoch_loss = 0
        classifier.train()
        pbar = tqdm(train_loader)
        train_binned_accuracy_level_4 = []
        bin_counts = [0] * num_bins
        for batch in pbar:
            x_BE, level_1, level_2, level_3, level_4, mask_frac = batch
            x_BE = x_BE.cuda()
            mask_frac = torch.tensor(mask_frac).cuda()
            labels_LBD = [level_1.cuda(), level_2.cuda(), level_3.cuda(), level_4.cuda()]
            log_preds_LBD = classifier(x_BE, mask_frac)
            log_preds_LBD = [[], [], [], log_preds_LBD]
            loss, level_losses = level_4_loss(log_preds_LBD, labels_LBD, reweight=reweight, smoothing=smoothing)
            loss.backward()
            opt.step()
            opt.zero_grad()
            # log_preds_LBD = [[], [], [], F.log_softmax(torch.ones_like(log_preds_LBD[3]).cuda(), dim=1)]
            epoch_loss += loss.item()
            pbar.desc = f'Epoch {epoch + 1}, Batch Loss: {loss.item()}'
            wandb.log({
                "train_loss": loss.item(),
                "train_loss_level_4": level_losses["nll_level_4"],
            }, step=(epoch * len(train_loader) + pbar.n))
            # if hierarchical:
            #     wandb.log({
            #         "train_loss_level_1": level_losses["nll_level_1"],
            #         "train_loss_level_2": level_losses["nll_level_2"],
            #         "train_loss_level_3": level_losses["nll_level_3"],
            #     }, step=(epoch * len(train_loader) + pbar.n))

            batch_binned_acc = []
            for b in range(num_bins):
                mask_bin = (mask_frac * num_bins).int() == b
                bin_counts[b] += mask_bin.sum()
                mask_bin_preds = log_preds_LBD[3][mask_bin]
                mask_bin_labels = labels_LBD[3][mask_bin]
                mask_bin_acc = balanced_accuracies(mask_bin_preds, mask_bin_labels)
                batch_binned_acc.append(mask_bin_acc)
            train_binned_accuracy_level_4.append(batch_binned_acc)
        train_binned_accuracy_level_4 = torch.tensor(train_binned_accuracy_level_4)
        train_binned_accuracy_level_4 = torch.mean(train_binned_accuracy_level_4, dim=0).tolist()
        wandb.log({
            f"train_bin_{1 - i / num_bins}_accuracy_level_4": train_binned_accuracy_level_4[i]
            for i in range(num_bins)
        })
        print(train_binned_accuracy_level_4[::-1])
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
            x_BE, level_1, level_2, level_3, level_4, mask_frac = test_dataset.embeddings, test_dataset.labels_1, test_dataset.labels_2, test_dataset.labels_3, test_dataset.labels_4, test_dataset.mask_level
            x_BE = x_BE.cuda()
            mask_frac = torch.tensor(mask_frac).cuda()
            labels_LBD = [level_1.cuda(), level_2.cuda(), level_3.cuda(), level_4.cuda()]
            log_preds_LBD = classifier.forward_hierarchical(x_BE, mask_frac)
            log_preds_LBD[3] = log_preds_LBD[3] @ classifier.output_to_ec.weight # inverting doesn't require bias since those entries are all -inf(-ish) anyways
            # log_preds_LBD = [F.log_softmax(torch.ones_like(l).cuda(), dim=1) for l in log_preds_LBD]
            nll_loss, losses_batch = multilevel_loss(log_preds_LBD, labels_LBD, reweight=reweight, smoothing=smoothing)
            test_loss += nll_loss
            for level in losses:
                losses[level].append(losses_batch[level])

            for pred_list, label_list, log_preds, multihot_labels in zip(preds, labels, log_preds_LBD, labels_LBD):
                # if multihot_labels.shape[1] == classifier.output_to_ec.weight.shape[1]:
                #     multihot_labels = multihot_labels @ classifier.output_to_ec.weight.T
                for pred, label in zip(log_preds, multihot_labels):
                    if -1 in label:
                        continue
                    pred_list.append(torch.exp(pred.clone().detach()))
                    label_list.append(label.clone().detach())

        for level in losses:
            losses[level] = torch.mean(torch.tensor(losses[level])).item()

        for i in range(len(preds)):
            preds[i] = torch.stack(preds[i]).cpu()
            labels[i] = torch.stack(labels[i]).cpu()
        
        f1_scores = {}
        for i in range(len(preds)):
            mlf1s = MultilabelF1Score(num_labels=len(preds[i][0]))
            f1 = mlf1s(preds[i], labels[i])
            f1_scores[f'F1_level_{i + 1}'] = f1
            print(f"F1 for level {i + 1}: {f1}")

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

        # bin accuracies by mask levels, in 10 bins from 0 to 1
        sns.set(style="whitegrid")
        fig = plt.figure(figsize=(10, 6))
        binned_accuracies = [[], [], [], []]
        for l in range(4):
            for b in range(num_bins):
                mask_bin = (mask_frac * num_bins).int().cpu() == b
                mask_bin_preds = preds[l][mask_bin]
                mask_bin_labels = labels[l][mask_bin]
                mask_bin_acc = balanced_accuracies(mask_bin_preds, mask_bin_labels)
                binned_accuracies[l].append(mask_bin_acc)
            print(binned_accuracies[l][::-1])
        binned_accuracies_level_4 = binned_accuracies[4-1][::-1]
        plt.scatter((1 + np.arange(10)) / 10, binned_accuracies_level_4, label="Accuracy", color="blue")
        plt.xticks(range(10), [f"{i/10:.1f}" for i in range(10)])
        plt.yticks(np.arange(0, 1.1, 0.1))
        plt.ylim(0, 1)
        plt.xlim(0, 1)
        plt.xlabel("Frac Unmasked")
        plt.ylabel("Prediction Accuracy")
        plt.title("Noisy Predictor Accuracy as Sample Unmasks")
        plt.legend()
        wandb.log({"mask_level_bins": wandb.Image(fig)})
        plt.close()

        print(test_dataset.labels_4.sum(dim=0))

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
            **balanced_accuracies_by_level,
        }, step=(epoch + 1) * len(train_loader))

if __name__ == "__main__":
    # fire.Fire(main("esm1b"))
    fire.Fire(main)