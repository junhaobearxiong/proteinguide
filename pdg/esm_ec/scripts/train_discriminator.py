"""
This training script trains an augmented ESM model (predictor-tilted or LoRA-SFT'ed)
to generate sequences from the dataset. The models are trained with a cross-entropy loss.
"""

import sys
import fire
import torch
import torch.nn.functional as F
from copy import copy
from torch import nn
import pickle as pkl
import wandb
from tqdm import tqdm as _tqdm
from torch.utils.data import DataLoader
from pdg.esm_ec.src.model import BinnedEnsemble
from pdg.esm_ec.src.data import ECEmbeddingDataset
from pdg.esm_ec.src.script_utils import get_target_ecs
from pdg.esm_ec.constants import SWISSPROT_EC_FOLDER, LEVEL_SETS, SWISSPROT_DISCRIM_DATASET_FOLDER, ModelType, CHECKPOINT_FOLDER
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Optional, List
from sklearn.metrics import confusion_matrix
import os

def main(
    # resume_hash: Optional[str] = None,
    resume_hash = "ualtwvxr",
    train_split: str = "train_spt_enz_only",
    test_split: str = "test_spt_enz_only",
    epochs: int = 100,
    batch_size: int = 16384,
    lr: float = 1e-6,
    gradient_clipping: float = 1e6
    # gradient_clipping: Optional[float] = None,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Create config dict from function parameters
    config = {
        "resume_hash": resume_hash,
        "train_split": train_split,
        "test_split": test_split,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "gradient_clipping": gradient_clipping,
    }
    
    wandb.init(project="esm_swissprot_discriminator", config=config)

    with open(SWISSPROT_EC_FOLDER / LEVEL_SETS, "rb") as f:
        level_ec_to_idx = pkl.load(f)
    idx_to_ec = level_ec_to_idx["level_4"]

    train_dataset = ECEmbeddingDataset.from_file(SWISSPROT_DISCRIM_DATASET_FOLDER, split=train_split, model=ModelType.ESM3, include_mask_level=True)
    test_dataset = ECEmbeddingDataset.from_file(SWISSPROT_DISCRIM_DATASET_FOLDER, split=test_split, model=ModelType.ESM3, include_mask_level=True)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # Load model
    level_ec_to_idx["level_4"] = {0: "EC:0.0.0.0", 1: "EC:0.0.0.1"}  # Binary classification for discriminator
    model = BinnedEnsemble(levels_dict=level_ec_to_idx, label_mask=None, time_disc=2.0)

    # Log total number of model parameters
    total_params = sum(p.numel() for p in model.parameters())
    wandb.log({"total_parameters": total_params})
    print(f"Total model parameters: {total_params:,}")

    # Define the linear warmup function
    # def lr_lambda(step):
    #     if step < warmup_steps:
    #         return float(step) / float(max(1, warmup_steps))  # Linear increase
    #     return 1.0  # After warmup, keep LR constant (you can combine with decay later)

    from functools import partial
    from pdg.esm_ec.src.train import level_4_loss
    loss_function = partial(level_4_loss, reweight=False, smoothing=False)

    # Wrap the optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    # scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Setup logging, checkpointing, and early stopping
    best_loss = float('inf')
    step_count = 0
    start_epoch = 0

    # Create checkpoint directory using wandb run id
    checkpoint_dir = CHECKPOINT_FOLDER / f"run_{wandb.run.id}"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    print(f"Checkpoints will be saved to: {checkpoint_dir}")
    wandb.log({"checkpoint_dir": str(checkpoint_dir)})

    def save_checkpoint(epoch, loss, best=False):
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_loss': best_loss,
            'step_count': step_count,
            'config': dict(wandb.config),  # Save wandb config (without the complex data structures)
            'levels_dict': level_ec_to_idx,  # Save original data structure
        }
        if best:
            ckpt_path = checkpoint_dir / "best_model.pt"
        else:
            ckpt_path = checkpoint_dir / "latest_model.pt"
        torch.save(checkpoint, ckpt_path)

    def binned_accuracy(preds, labels, mask_frac):
        bin = ((1 - mask_frac) * 10).long()
        bin_cts = torch.zeros(11).to(device)
        bin_acc = torch.zeros(11).to(device)
        for i in range(len(labels)):
            bin_cts[bin[i]] += 1
            if preds[i] == labels[i]:
                bin_acc[bin[i]] += 1
        bin_acc = torch.nan_to_num(bin_acc / bin_cts, nan=0.0)
        return bin_acc
    
    def log_confusion_matrix(preds, labels):
        cm = confusion_matrix(labels.cpu(), preds.cpu())
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        ax.set_title('Confusion Matrix')
        wandb.log({"val_confusion_matrix": wandb.Image(fig)})
        plt.close(fig)

    def validate_and_log():
        model_was_training = copy(model.training)
        model.eval()
        val_loss = 0.0
        bin_acc = torch.zeros(11).to(device)
        with torch.no_grad():
            val_preds, val_losss = [], []
            for batch in _tqdm(test_loader, desc="Validation"):
                x_BE, level_1_BD, level_2_BD, level_3_BD, level_4_BD, mask_frac = batch
                x_BE = x_BE.to(device)
                mask_frac = mask_frac.to(device)
                level_1_BD = level_1_BD.to(device)
                level_2_BD = level_2_BD.to(device)
                level_3_BD = level_3_BD.to(device)
                level_4_BD = level_4_BD.to(device)
                labels_LBD = [level_1_BD, level_2_BD, level_3_BD, level_4_BD]
                log_p_y_BD = model(x_BE, mask_frac)
                loss, level_losses = loss_function(log_p_y_BD, labels_LBD)
                preds = torch.argmax(log_p_y_BD, dim=1)
                labels = torch.argmax(level_4_BD, dim=1)
                val_preds.append(preds)
                val_losss.append(labels)
                bin_acc += binned_accuracy(preds, labels, mask_frac)
                val_loss += loss.item()
        val_preds = torch.cat(val_preds, dim=0)
        val_losss = torch.cat(val_losss, dim=0)
        log_confusion_matrix(val_preds, val_losss)
        if model_was_training:
            model.train()
        val_loss = val_loss / len(test_loader)
        bin_acc = bin_acc / len(test_loader)
        wandb.log({"val_loss": val_loss})
        for i in range(11):
            wandb.log({f"val_bin_acc_{i}": bin_acc[i].item()})
        return val_loss

    # Resume from checkpoint if specified (now expects wandb run id)
    if resume_hash:
        checkpoint_path = CHECKPOINT_FOLDER / f"run_{resume_hash}" / "best_model.pt"
        if checkpoint_path.exists():
            print(f"Resuming from checkpoint: {checkpoint_path}")
            # Use the new from_checkpoint method
            model, training_state = BinnedEnsemble.from_checkpoint(checkpoint_path)
            model.to(device)
            
            # Load optimizer state
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
            if training_state['optimizer_state_dict'] is not None:
                optimizer.load_state_dict(training_state['optimizer_state_dict'])
            
            # Restore training state
            start_epoch = training_state['epoch']
            best_loss = training_state['best_loss']
            step_count = training_state['step_count']
            print(f"Resumed from epoch {start_epoch}, best loss: {best_loss:.4f}")
        else:
            print(f"No checkpoint found for wandb run id {resume_hash}")
            print(f"Starting training from scratch")
    else:
        print("Starting training from scratch")

    # Training loop
    model.train()
    model.to(device)
    validate_and_log()
    for epoch in range(start_epoch, start_epoch + epochs):
        model.train()
        train_loss = 0.0
        epoch_loss = 0.0

        pbar = _tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for batch_idx, batch in enumerate(pbar):
            x_BE, level_1_BD, level_2_BD, level_3_BD, level_4_BD, mask_frac = batch
            x_BE = x_BE.to(device)
            level_1_BD = level_1_BD.to(device)
            level_2_BD = level_2_BD.to(device)
            level_3_BD = level_3_BD.to(device)
            level_4_BD = level_4_BD.to(device)
            mask_frac = mask_frac.to(device)
            labels_LBD = [level_1_BD, level_2_BD, level_3_BD, level_4_BD]
            log_p_y_BD = model(x_BE, mask_frac)
            loss = loss_function(log_p_y_BD, labels_LBD)[0]
            loss.backward()

            pbar.set_postfix({"Step Loss": f"{loss.item():.4f}"})
            wandb.log({"step_train_loss": loss.item(), "step": step_count})
            train_loss += loss.item()
            
            total_grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clipping)
            param_mags = [p.data for p in model.parameters() if p.grad is not None]
            total_param_norm = torch.linalg.vector_norm(torch.stack(
                [torch.linalg.vector_norm(p.view(-1), 2) for p in param_mags]), 2
            )
            print("Parameter norm: ", total_param_norm.item())
            print("Gradient norm pre-clipping: ", total_grad_norm.item())
            wandb.log({"grad_norm": total_grad_norm.item(), "param_norm": total_param_norm.item(), "step": step_count})
            optimizer.step()
            optimizer.zero_grad()
            wandb.log({"batch_train_loss": train_loss, "step": step_count})
            print(f"Step {step_count}, Batch Loss: {train_loss}")
            train_loss = 0.0  # reset train loss after optimizer step

            wandb.log({"latest_step": step_count, "latest_epoch": epoch})

            step_count += 1
            pbar.update()

        # Log training loss per epoch
        epoch_loss = epoch_loss / len(train_loader)
        print(f"Epoch {epoch+1}, Train Loss: {epoch_loss:.4f}")
        wandb.log({"train_loss": epoch_loss, "epoch": epoch})

        # Run validation every epoch
        val_loss = validate_and_log()
        print(f"Step {step_count}, Validation Loss: {val_loss:.4f}")

        # Check if this is the best model and save checkpoint
        if val_loss < best_loss:
            best_loss = val_loss
            wandb.log({"best_val_loss": best_loss})
            save_checkpoint(epoch, val_loss, best=True)
        save_checkpoint(epoch, val_loss, best=False)

    # Save final model locally only
    final_path = checkpoint_dir / "final_model.pt"
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_loss': best_loss,
        'step_count': step_count,
        'config': dict(wandb.config),  # Save wandb config (without the complex data structures)
        'levels_dict': level_ec_to_idx,  # Save original data structure
    }, final_path)
    print(f"Final model saved to: {final_path}")

if __name__ == "__main__":
    fire.Fire(main)
