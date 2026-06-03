"""
This training script trains an augmented ESM model (predictor-tilted or LoRA-SFT'ed)
to generate sequences from the dataset. The models are trained with a cross-entropy loss.
"""

import fire
import torch
import torch.nn.functional as F
from copy import copy
import pickle as pkl
import wandb
from tqdm import tqdm as _tqdm
from typing import Optional, List
from pdg.pbrr.src.models import ESMC_LoRA
from pdg.pbrr.src.data import NoisySequenceDataset
from pdg.pbrr.constants import CHECKPOINT_FOLDER as CHECKPOINT_DIR
from esm.tokenization.sequence_tokenizer import EsmSequenceTokenizer
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

def main(
    resume_hash: Optional[str] = None,
    epochs: int = 200,
    batch_size: int = 8,
    lr: float = 1e-3,
    warmup_steps: int = 10,
    gradient_accumulation_steps: int = 1,
    rank: int = 16,
    val_batches: int = None,
    targets: List[str] = [
            "attn.layernorm_qkv.1",
            "attn.out_proj",
            "output_heads.sequence_head.0",
            "output_heads.sequence_head.3"
    ],
    gradient_clipping: float = 1.0,
    test_unconditional: bool = False,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Create config dict from function parameters
    config = {
        "resume_hash": resume_hash,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "warmup_steps": warmup_steps,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "rank": rank,
        "val_batches": val_batches,
        "targets": targets,
        "gradient_clipping": gradient_clipping,
    }
    
    # Initialize wandb and get config
    wandb.init(project="pbrr_lora_esmc", config=config)

    # Load data
    mask_token_id = EsmSequenceTokenizer().mask_token_id
    train_dataset = NoisySequenceDataset(mask_token=mask_token_id, split="train_success")
    val_dataset = NoisySequenceDataset(mask_token=mask_token_id, split="val")
    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Validation dataset size: {len(val_dataset)}")
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=train_dataset.get_collator_fn())
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=val_dataset.get_collator_fn())

    # Load model
    if not test_unconditional:
        model = ESMC_LoRA(rank=rank, targets=targets)
        model.to(device)
        model.model.print_trainable_parameters()
    else:
        from pdg.adk.src.models import ESMC_Unconditional
        model = ESMC_Unconditional()
        model.to(device)

    # Log total number of model parameters
    total_params = sum(p.numel() for p in model.parameters())
    wandb.log({"total_parameters": total_params})
    print(f"Total model parameters: {total_params:,}")

    # Configure loss and optimizer
    def loss_function(logp_x_g_y_hat_BSA, x_masked_BS, x_BS, return_per_sequence=False):
        mask_BS = (x_masked_BS != x_BS)
        target_logp_x_BS = torch.gather(logp_x_g_y_hat_BSA, dim=2, index=x_BS.unsqueeze(2)).squeeze(2)
        XE_B = - (mask_BS * target_logp_x_BS).sum(dim=1) / mask_BS.sum(dim=1).clamp(min=1)
        XE = XE_B.mean()
        if return_per_sequence:
            return XE_B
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
    checkpoint_dir = CHECKPOINT_DIR / f"run_{wandb.run.id}"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    print(f"Checkpoints will be saved to: {checkpoint_dir}")
    wandb.log({"checkpoint_dir": str(checkpoint_dir)})

    def save_checkpoint(epoch, loss, best=False):
        checkpoint = ESMC_LoRA.to_checkpoint(
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            step_count=step_count,
            val_metric=loss
        )
        if best:
            ckpt_path = checkpoint_dir / "best_model.pt"
        else:
            ckpt_path = checkpoint_dir / "latest_model.pt"
        torch.save(checkpoint, ckpt_path)

    def validate_and_log(data_loader, desc):
        model_was_training = copy(model.training)
        model.eval()
        val_loss = 0.0
        time_xe = [[], []]
        with torch.no_grad():
            for batch in _tqdm(data_loader, desc=desc):
                batch_masked_seqs_BR, batch_seqs_BR = batch["masked"], batch["label"]
                batch_seqs_BR = batch_seqs_BR.to(device)
                batch_masked_seqs_BR = batch_masked_seqs_BR.to(device)
                logp_xtilde_g_xt_y_BRA = model.forward_padded_tokenized(batch_masked_seqs_BR)
                XE_B = loss_function(logp_xtilde_g_xt_y_BRA, 
                    batch_masked_seqs_BR, batch_seqs_BR, return_per_sequence=True)
                t_B = torch.sum(batch_masked_seqs_BR != batch_seqs_BR, dim=1) / torch.sum(batch_seqs_BR != model.tokenizer.pad_token_id, dim=1)
                for i in range(len(t_B)):
                    time_xe[0].append(t_B[i].item())
                    time_xe[1].append(XE_B[i].item())
                seq_loss = XE_B.mean()
                val_loss += seq_loss.item()
        if model_was_training:
            model.train()
        val_loss = val_loss / len(data_loader)
        wandb.log({f"{desc}_loss": val_loss})

        plt.figure(figsize=(10, 6))
        plt.scatter(time_xe[0], time_xe[1], alpha=0.5)
        plt.xlabel("Fraction of Masked Tokens")
        plt.ylabel("Average Cross-Entropy Loss")
        plt.title(f"{desc} Loss vs. Fraction of Masked Tokens")
        wandb.log({f"{desc}_loss_time_bins": wandb.Image(plt)})

        return val_loss

    # Resume from checkpoint if specified (now expects wandb run id)
    if resume_hash:
        checkpoint_path = CHECKPOINT_DIR / f"run_{resume_hash}" / "best_model.pt"
        if checkpoint_path.exists():
            print(f"Resuming from checkpoint: {checkpoint_path}")
            model, training_state = ESMC_LoRA.from_checkpoint(checkpoint_path, device)
            optimizer.load_state_dict(training_state['optimizer_state_dict'])
            start_epoch = training_state['epoch']
            best_loss = training_state['val_metric']
            step_count = training_state['step_count']
            print(f"Resumed from epoch {start_epoch}, best loss: {best_loss:.4f}")
        else:
            print(f"No checkpoint found for wandb run id {resume_hash}")
            print(f"Starting training from scratch")
    else:
        print("Starting training from scratch")

    # Training loop
    validate_and_log(val_loader, "val")
    if test_unconditional:
        exit()
    for epoch in range(start_epoch, start_epoch + epochs):
        model.train()
        train_loss = 0.0
        epoch_loss = 0.0

        pbar = _tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for batch_idx, batch in enumerate(pbar):
            batch_masked_seqs_BR, batch_seqs_BR = batch["masked"], batch["label"]
            batch_masked_seqs_BR = batch_masked_seqs_BR.to(device)
            batch_seqs_BR = batch_seqs_BR.to(device)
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

        val_loss = validate_and_log(val_loader, "val")
        print(f"Step {step_count}, Validation Loss: {val_loss:.4f}")

        # Check if this is the best model and save checkpoint
        if val_loss < best_loss:
            best_loss = val_loss
            wandb.log({"best_val_loss": best_loss})
            save_checkpoint(epoch, val_loss, best=True)
        # save_checkpoint(epoch, val_loss, best=False)

        epoch_loss = epoch_loss / len(train_loader)
        print(f"Epoch {epoch+1}, Train Loss: {epoch_loss:.4f}")

        # Log training loss per epoch
        wandb.log({"train_loss": epoch_loss, "epoch": epoch})

    # Save final model locally only
    final_path = checkpoint_dir / "final_model.pt"
    torch.save(ESMC_LoRA.to_checkpoint(model, optimizer, step_count, loss), final_path)
    print(f"Final model saved to: {final_path}")

if __name__ == "__main__":
    fire.Fire(main)