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
from pdg.esm_ec.src.model import ESM3_LoRA
from pdg.esm_ec.src.data import ECMaskedSequenceDataset
from pdg.esm_ec.src.script_utils import get_target_ecs
from pdg.esm_ec.constants import SWISSPROT_EC_FOLDER, OUTPUT_FOLDER, LEVEL_SETS, SWISSPROT_UNMASKED_DATASET_FOLDER, ModelType, CHECKPOINT_FOLDER
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Optional, List
import os

def main(
    resume_hash: Optional[str] = None,
    train_split: str = "train",
    test_split: str = "test",
    enzyme_class: Optional[str] = None,
    # enzyme_class: Optional[str] = "EC:1.11.1.7",
    noise_schedule: str = "uniform",
    epochs: int = 200,
    batch_size: int = 2,
    lr: float = 1e-3,
    warmup_steps: int = 10,
    gradient_accumulation_steps: int = 32,
    rank: int = 16,
    val_batches: int = 5,
    targets: List[str] = [
            "attn.layernorm_qkv.1",
            "attn.out_proj",
            "output_heads.sequence_head.0",
            "output_heads.sequence_head.3"
    ],
    gradient_clipping: float = 1.0,
):
    # Create config dict from function parameters
    config = {
        "resume_hash": resume_hash,
        "train_split": train_split,
        "test_split": test_split,
        "enzyme_class": enzyme_class,
        "noise_schedule": noise_schedule,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "rank": rank,
        "targets": targets,
        "gradient_clipping": gradient_clipping,
        "val_batches": val_batches,
        "warmup_steps": warmup_steps,
    }
    
    # Initialize wandb and get config
    wandb.init(project="train_esm_enz_lora", config=config)
    
    # Extract config values for easier access
    resume_hash = wandb.config.resume_hash
    train_split = wandb.config.train_split
    test_split = wandb.config.test_split
    enzyme_class = wandb.config.enzyme_class
    noise_schedule = wandb.config.noise_schedule
    epochs = wandb.config.epochs
    batch_size = wandb.config.batch_size
    lr = wandb.config.lr
    gradient_accumulation_steps = wandb.config.gradient_accumulation_steps
    gradient_clipping = wandb.config.gradient_clipping
    val_batches = wandb.config.val_batches
    rank = wandb.config.rank
    targets = wandb.config.targets
    warmup_steps = wandb.config.warmup_steps

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(SWISSPROT_EC_FOLDER / LEVEL_SETS, "rb") as f:
        level_ec_to_idx = pkl.load(f)
    idx_to_ec = level_ec_to_idx["level_4"]
    ec_to_idx = {v: k for k, v in idx_to_ec.items()}

    # Load data
    if enzyme_class is None:
        # Have user select enzyme class to train on
        train_dataset = ECMaskedSequenceDataset(SWISSPROT_UNMASKED_DATASET_FOLDER, split=train_split, noise_schedule=noise_schedule)
        test_dataset = ECMaskedSequenceDataset(SWISSPROT_UNMASKED_DATASET_FOLDER, split=test_split, noise_schedule=noise_schedule)
        # target_ecs = get_target_ecs(top_ecs=True, min_ecs=False, num_classes=10, target_ec=None, level_str="level_4")
        target_ecs = get_target_ecs(top_ecs=False, min_ecs=False, num_classes=10, target_ec=None, level_str="level_4")
        # target_ecs = get_target_ecs(top_ecs=False, min_ecs=True, num_classes=10, target_ec=None, level_str="level_4")
        num_samples_per_ec = train_dataset.labels_BC.sum(dim=0).tolist()
        print("Available enzyme classes:")
        for ec in target_ecs:
            print(f" - {ec}: {num_samples_per_ec[ec_to_idx[ec]]} samples")
        print("Please select an enzyme class to train on and restart the script.")
        return
    else:
        train_dataset = ECMaskedSequenceDataset(SWISSPROT_UNMASKED_DATASET_FOLDER, split=train_split, target_ecs=[enzyme_class], noise_schedule=noise_schedule)
        test_dataset = ECMaskedSequenceDataset(SWISSPROT_UNMASKED_DATASET_FOLDER, split=test_split, target_ecs=[enzyme_class], noise_schedule=noise_schedule)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=train_dataset.get_collate_fn())
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=True, collate_fn=test_dataset.get_collate_fn())

    # Load model
    x_alphabet_mask = torch.zeros((64,), dtype=torch.int32)
    x_alphabet_mask[4:24] = 1  # AAs
    model = ESM3_LoRA(ec=enzyme_class, rank=rank, targets=targets)
    model.to(device)
    model.model.print_trainable_parameters()

    # Log total number of model parameters
    total_params = sum(p.numel() for p in model.parameters())
    wandb.log({"total_parameters": total_params})
    print(f"Total model parameters: {total_params:,}")

    # Configure loss and optimizer
    def loss_function(logp_x_g_y_hat_BRA, x_masked_BR, x_BR):
        training_mask_BR = (x_masked_BR == model.tokenizer.mask_token_id).long()
        # x_BRA is the actual target sequence, one-hot encoded
        x_BRA = F.one_hot(x_BR, num_classes=64) # because there are 64 ESM classes
        AA_XE_BR = - torch.einsum("br,bra,bra->br", training_mask_BR, x_BRA.float(), logp_x_g_y_hat_BRA) # reminder that weights encodes for which positions are masked
        avg_XE_B = AA_XE_BR.sum(dim=1) / training_mask_BR.sum(dim=1).clamp(min=1) # average over masked positions in sequence, avoid div by 0
        XE = avg_XE_B.mean() # average over batch
        return XE

    
    # Define the linear warmup function
    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))  # Linear increase
        return 1.0  # After warmup, keep LR constant (you can combine with decay later)

    # Wrap the optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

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
            'labels_mask': train_dataset.labels_mask,  # Save original data structure (list)
            'enzyme_class': enzyme_class,
            'rank': rank,
            'targets': targets,
        }
        if best:
            ckpt_path = checkpoint_dir / "best_model.pt"
        else:
            ckpt_path = checkpoint_dir / "latest_model.pt"
        torch.save(checkpoint, ckpt_path)

    def validate_and_log():
        model_was_training = copy(model.training)
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in _tqdm(test_loader, desc="Validation"):
                batch_masked_seqs_BR, batch_seqs_BR, batch_labels_BC = batch
                batch_seqs_BR = batch_seqs_BR.to(device)
                batch_masked_seqs_BR = batch_masked_seqs_BR.to(device)
                batch_labels_BC = batch_labels_BC.to(device)
                logp_xtilde_g_xt_y_BRA = model.forward_padded_tokenized(batch_masked_seqs_BR)
                seq_loss = loss_function(logp_xtilde_g_xt_y_BRA, 
                    batch_masked_seqs_BR, batch_seqs_BR)
                val_loss += seq_loss.item()
        if model_was_training:
            model.train()
        val_loss = val_loss / len(test_loader)
        wandb.log({"val_loss": val_loss})
        return val_loss

    # Resume from checkpoint if specified (now expects wandb run id)
    if resume_hash:
        checkpoint_path = CHECKPOINT_FOLDER / f"run_{resume_hash}" / "best_model.pt"
        if checkpoint_path.exists():
            print(f"Resuming from checkpoint: {checkpoint_path}")
            # Use the new from_checkpoint method
            model, training_state = ESM3_LoRA.from_checkpoint(checkpoint_path, device)
            
            # Load optimizer state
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
    for epoch in range(start_epoch, start_epoch + epochs):
        model.train()
        train_loss = 0.0
        epoch_loss = 0.0

        pbar = _tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for batch_idx, batch in enumerate(pbar):
            batch_masked_seqs_BR, batch_seqs_BR, batch_labels_BC = batch
            batch_masked_seqs_BR = batch_masked_seqs_BR.to(device)
            batch_seqs_BR = batch_seqs_BR.to(device)
            batch_labels_BC = batch_labels_BC.to(device)
            logp_xtilde_g_xt_y_BRA = model.forward_padded_tokenized(batch_masked_seqs_BR)
            loss = loss_function(logp_xtilde_g_xt_y_BRA,
                batch_masked_seqs_BR, batch_seqs_BR)

            # Scale loss by gradient accumulation steps
            loss = loss / gradient_accumulation_steps
            loss.backward()
            
            pbar.set_postfix({"Step Loss": f"{loss.item() * gradient_accumulation_steps:.4f}"})
            wandb.log({"step_train_loss": loss.item() * gradient_accumulation_steps, "step": step_count})
            train_loss += loss.item()
            epoch_loss += loss.item() * gradient_accumulation_steps
            
            # Only update parameters every gradient_accumulation_steps
            if (batch_idx + 1) % gradient_accumulation_steps == 0:
                total_grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clipping)
                param_mags = [p.data for p in model.parameters() if p.grad is not None]
                total_param_norm = torch.linalg.vector_norm(torch.stack(
                    [torch.linalg.vector_norm(p.view(-1), 2) for p in param_mags]), 2
                )
                print("Parameter norm: ", total_param_norm.item())
                print("Gradient norm pre-clipping: ", total_grad_norm.item())
                wandb.log({"grad_norm": total_grad_norm.item(), "param_norm": total_param_norm.item(), "step": step_count})
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                wandb.log({"batch_train_loss": train_loss, "step": step_count})
                print(f"Step {step_count}, Batch Loss: {train_loss}")
                train_loss = 0.0  # reset train loss after optimizer step


            wandb.log({"latest_step": step_count, "latest_epoch": epoch})

            step_count += 1
            pbar.update()

            # Run validation every validation_steps
            if (epoch * len(train_loader) + batch_idx + 1) % (gradient_accumulation_steps * val_batches) == 0:
                val_loss = validate_and_log()
                print(f"Step {step_count}, Validation Loss: {val_loss:.4f}")

                # Check if this is the best model and save checkpoint
                if val_loss < best_loss:
                    best_loss = val_loss
                    wandb.log({"best_val_loss": best_loss})
                    save_checkpoint(epoch, val_loss, best=True)
                save_checkpoint(epoch, val_loss, best=False)

                epoch_loss = epoch_loss / len(train_loader)
                print(f"Epoch {epoch+1}, Train Loss: {epoch_loss:.4f}")

        # Log training loss per epoch
        wandb.log({"train_loss": epoch_loss, "epoch": epoch})

    # Save final model locally only
    final_path = checkpoint_dir / "final_model.pt"
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_loss': best_loss,
        'step_count': step_count,
        'config': dict(wandb.config),  # Save wandb config (without the complex data structures)
        'levels_dict': level_ec_to_idx,  # Save original data structure
        'labels_mask': train_dataset.labels_mask,  # Save original data structure (list)
        'enzyme_class': enzyme_class,
        'rank': rank,
        'targets': targets,
    }, final_path)
    print(f"Final model saved to: {final_path}")

if __name__ == "__main__":
    fire.Fire(main)
