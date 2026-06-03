"""
Simplified PyTorch Lightning PMPNN SFT trainer.

Uses load_pmpnn_training() for model initialization and focuses only on SFT-specific parameters.
"""

import json
import logging
import math
import warnings
import yaml
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor, EarlyStopping

from pdg.inverse_folding.utils.data import (
    process_rocklin_data, 
    generate_train_val_split, 
    rocklin_df_to_dataset,
)
from pdg.inverse_folding.utils.utils import (
    build_training_clusters,
    get_pdbs,
    loader_pdb,
    worker_init_fn,
    PDB_dataset,
    StructureDataset,
    StructureLoader,
)
from pdg.inverse_folding.utils.model_utils import featurize, loss_smoothed, loss_nll
from pdg.pmpnn_stability.experiment.generate import load_pmpnn_training

warnings.filterwarnings('ignore')

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def filter_positives(df):
    """Filter Rocklin dataset for stabilizing mutations (dG_ML > WT_dG)."""
    return df.loc[df["dG_ML"] > df["WT_dG"]].copy()


def create_dataset_summary(train_df_pos, val_df_pos):
    """Create dataset summary statistics."""
    if val_df_pos is None:
        val_df_pos = train_df_pos.iloc[0:0].copy()

    summary = {
        'n_sequences_train': len(train_df_pos),
        'n_sequences_val': len(val_df_pos),
        'unique_backbones_train': train_df_pos["WT_cluster"].nunique(),
        'unique_backbones_val': val_df_pos["WT_cluster"].nunique(),
        'ddg_stats_train': (train_df_pos["dG_ML"] - train_df_pos["WT_dG"]).describe().to_dict(),
        'ddg_stats_val': (
            (val_df_pos["dG_ML"] - val_df_pos["WT_dG"]).describe().to_dict()
            if len(val_df_pos) > 0
            else {}
        ),
    }
    
    if 'aa_seq' in train_df_pos.columns:
        summary['length_stats_train'] = train_df_pos['aa_seq'].str.len().describe().to_dict()
        summary['length_stats_val'] = (
            val_df_pos['aa_seq'].str.len().describe().to_dict() if len(val_df_pos) > 0 else {}
        )
    
    return summary


def split_rocklin_positives_within_cluster(
    rocklin_df_pos,
    *,
    train_fraction: float,
    seed: int,
):
    """
    Split a positive-only Rocklin dataframe into train/val *within each WT_cluster*.

    Policy:
    - Split happens after filtering positives (dG_ML > WT_dG).
    - For clusters with <2 sequences: assign all sequences to train (train-only clusters).
    - For clusters with >=2 sequences: allocate at least 1 to val and at least 1 to train.
    """
    train_fraction = float(train_fraction)
    if not (0.0 < train_fraction <= 1.0):
        raise ValueError(
            f"Invalid rocklin_train_fraction={train_fraction}. Expected 0 < rocklin_train_fraction <= 1."
        )
    if train_fraction == 1.0:
        # Explicit "train-only" mode: all positives go to train; no Rocklin validation split.
        # Keep schema stable by returning an empty val_df with matching columns.
        empty_val = rocklin_df_pos.iloc[0:0].copy()
        meta = {"train_only_clusters": [], "n_train_only_clusters": 0}
        return rocklin_df_pos.copy(), empty_val, meta
    if "WT_cluster" not in rocklin_df_pos.columns:
        raise ValueError("rocklin_df_pos missing required column 'WT_cluster'")

    rng = np.random.default_rng(seed=int(seed))

    train_parts = []
    val_parts = []
    train_only_clusters = []

    # Sort cluster ids for deterministic iteration order (combined with RNG seed)
    for cluster_id in sorted(rocklin_df_pos["WT_cluster"].astype(str).unique().tolist()):
        cluster_mask = rocklin_df_pos["WT_cluster"].astype(str) == str(cluster_id)
        cluster_df = rocklin_df_pos.loc[cluster_mask]
        n = len(cluster_df)
        if n == 0:
            continue

        # Randomly permute indices within the cluster
        perm = rng.permutation(n)
        cluster_df = cluster_df.iloc[perm]

        if n < 2:
            train_parts.append(cluster_df)
            train_only_clusters.append(str(cluster_id))
            continue

        # Desired val fraction = (1 - train_fraction)
        raw_n_val = int(round((1.0 - float(train_fraction)) * n))
        n_val = max(1, min(n - 1, raw_n_val))

        val_parts.append(cluster_df.iloc[:n_val])
        train_parts.append(cluster_df.iloc[n_val:])

    train_df = pd.concat(train_parts, axis=0, ignore_index=True) if train_parts else rocklin_df_pos.iloc[0:0].copy()
    val_df = pd.concat(val_parts, axis=0, ignore_index=True) if val_parts else rocklin_df_pos.iloc[0:0].copy()

    meta = {
        "train_only_clusters": train_only_clusters,
        "n_train_only_clusters": len(train_only_clusters),
    }
    return train_df, val_df, meta


class PMPNNDataModule(pl.LightningDataModule):
    """Lightning DataModule for PMPNN SFT training."""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.config = config
        self.train_ds = None
        self.val_ds = None
        self.original_val_loader = None
        
    def setup(self, stage: Optional[str] = None):
        """Set up datasets for training/validation."""            
        if stage == "fit" or stage is None:
            # Load Rocklin data using the same pipeline as train_val_stability_model.py
            logger.info("Loading Rocklin data...")
            rocklin_df = process_rocklin_data()
            logger.info(f"Loaded Rocklin dataset with {len(rocklin_df)} total sequences")
            
            # Check if we should use all data for training (no split)
            use_full_dataset = self.config.get('use_full_rocklin_dataset', False)
            
            if use_full_dataset:
                logger.info("Using FULL Rocklin dataset with per-cluster train/val split (after filtering positives)")
                # Filter for stabilizing mutations across the entire dataset
                logger.info("Filtering for stabilizing mutations (dG_ML > WT_dG)...")
                train_df_pos = filter_positives(rocklin_df)

                if len(train_df_pos) == 0:
                    raise ValueError(
                        "Rocklin positives filter produced 0 sequences (dG_ML > WT_dG). "
                        "Cannot train SFT; check Rocklin preprocessing or filtering criteria."
                    )

                train_fraction = float(self.config.get("rocklin_train_fraction", 0.9))
                seed = int(self.config.get("rocklin_seed", 42))
                train_df_pos, val_df_pos, split_meta = split_rocklin_positives_within_cluster(
                    train_df_pos, train_fraction=train_fraction, seed=seed
                )

                if len(train_df_pos) == 0:
                    raise ValueError(
                        "Per-cluster split produced 0 training sequences from positive Rocklin data. "
                        "This should not happen; please report with the config used."
                    )
                if train_fraction < 1.0 and len(val_df_pos) == 0:
                    raise ValueError(
                        "Per-cluster split produced 0 validation sequences from positive Rocklin data. "
                        "This can happen if all WT_clusters have <2 positive sequences. "
                        "Consider reducing rocklin_train_fraction or verifying the dataset."
                    )

                logger.info(
                    f"Training on {len(train_df_pos)} stabilizing sequences from {train_df_pos['WT_cluster'].nunique()} backbones"
                )
                if train_fraction < 1.0:
                    logger.info(
                        f"Validating on {len(val_df_pos)} stabilizing sequences from {val_df_pos['WT_cluster'].nunique()} backbones"
                    )
                else:
                    logger.info("Rocklin validation disabled (rocklin_train_fraction=1.0)")
                if split_meta.get("n_train_only_clusters", 0) > 0:
                    logger.info(
                        f"{split_meta['n_train_only_clusters']} WT_clusters have <2 positives and are train-only"
                    )

                # Create datasets
                self.train_ds = rocklin_df_to_dataset(train_df_pos, use_esm=False)
                self.val_ds = (
                    rocklin_df_to_dataset(val_df_pos, use_esm=False) if train_fraction < 1.0 else None
                )

                # Create dataset summary
                self.dataset_summary = create_dataset_summary(train_df_pos, val_df_pos)
                self.dataset_summary.update(
                    {
                        "use_full_dataset": True,
                        "rocklin_train_fraction": train_fraction,
                        "rocklin_val_fraction": 1.0 - train_fraction,
                        "rocklin_seed": seed,
                        "n_train_only_clusters": split_meta.get("n_train_only_clusters", 0),
                        "train_only_clusters": split_meta.get("train_only_clusters", []),
                    }
                )
                
            else:
                logger.info("Using standard train/val split on Rocklin dataset")
                # Use generate_train_val_split as in train_val_stability_model.py
                seed = int(self.config.get("rocklin_seed", 42))
                _, _, train_names, val_names = generate_train_val_split(rocklin_df, use_esm=False, seed=seed)
                
                # Split into train/val based on cluster names
                train_df = rocklin_df[rocklin_df.WT_cluster.isin(train_names)]
                val_df = rocklin_df[rocklin_df.WT_cluster.isin(val_names)]
                
                logger.info(f"Train split: {len(train_df)} sequences from {len(train_names)} backbones")
                logger.info(f"Val split: {len(val_df)} sequences from {len(val_names)} backbones")
                
                # Filter datasets for stabilizing mutations
                logger.info("Filtering for stabilizing mutations (dG_ML > WT_dG)...")
                train_df_pos = filter_positives(train_df)
                val_df_pos = filter_positives(val_df)
                
                logger.info(f"Training on {len(train_df_pos)} stabilizing sequences from {train_df_pos['WT_cluster'].nunique()} backbones")
                logger.info(f"Validating on {len(val_df_pos)} stabilizing sequences from {val_df_pos['WT_cluster'].nunique()} backbones")
                
                # Create datasets using the same method as train_val_stability_model.py
                self.train_ds = rocklin_df_to_dataset(train_df_pos, use_esm=False)
                self.val_ds = rocklin_df_to_dataset(val_df_pos, use_esm=False)
                
                # Create dataset summary
                self.dataset_summary = create_dataset_summary(train_df_pos, val_df_pos)
                self.dataset_summary['use_full_dataset'] = False
                self.dataset_summary['rocklin_seed'] = seed
            
            # Save summary
            output_dir = Path(self.config['path_for_outputs'])
            output_dir.mkdir(parents=True, exist_ok=True)
            with open(output_dir / 'dataset_summary.json', 'w') as f:
                json.dump(self.dataset_summary, f, indent=2)
            
            # Build original validation set if requested
            if self.config.get('eval_on_original_val', False):
                self.original_val_loader = self._build_original_validation()
                logger.info(f"DataModule: original_val_loader set to {'not None' if self.original_val_loader is not None else 'None'}")
    
    def _build_original_validation(self):
        """Build original PDB validation set using the same pipeline as train_flow_model.py"""
        try:
            logger.info("Building original PDB validation set...")
            
            # Use same parameters as train_flow_model.py
            data_path = self.config['path_for_training_data']
            params = {
                "LIST": f"{data_path}/list.csv",
                "VAL": f"{data_path}/valid_clusters.txt",
                "TEST": f"{data_path}/test_clusters.txt",
                "DIR": f"{data_path}",
                "DATCUT": "2030-Jan-01",
                "RESCUT": 3.5,  # From train_flow_model.py default
                "HOMO": 0.70
            }
            
            LOAD_PARAM = {
                "batch_size": 1,
                "shuffle": True,
                "pin_memory": False,
                "num_workers": 8,  # From train_flow_model.py
            }
            
            # Build training clusters as in train_flow_model.py
            _, valid, _ = build_training_clusters(params, False)
            valid_set = PDB_dataset(list(valid.keys()), loader_pdb, valid, params)
            valid_loader = torch.utils.data.DataLoader(valid_set, worker_init_fn=worker_init_fn, **LOAD_PARAM)
            
            # Get PDBs with same parameters as train_flow_model.py
            max_protein_length = 2000  # From train_flow_model.py default
            num_examples = 10000  # Smaller subset for validation
            pdb_dict_valid = get_pdbs(valid_loader, 1, max_protein_length, num_examples)
            
            # Create dataset and loader as in train_flow_model.py
            dataset_valid = StructureDataset(pdb_dict_valid, truncate=None, max_length=max_protein_length)
            batch_size = 40000  # From train_flow_model.py default
            loader_valid = StructureLoader(dataset_valid, batch_size=batch_size)
            
            logger.info(f"Built original validation set with {len(dataset_valid)} examples")
            return loader_valid
        except Exception as e:
            logger.warning(f"Could not build original validation set: {e}")
            return None
    
    def train_dataloader(self):
        # Use StructureLoader as in train_val_stability_model.py
        batch_size = 6000 * 2
        return StructureLoader(self.train_ds, batch_size=batch_size)
    
    def val_dataloader(self):
        # Use StructureLoader as in train_val_stability_model.py
        if self.val_ds is None:
            # Train-only mode (e.g. rocklin_train_fraction=1.0 in use_full_rocklin_dataset mode).
            # Lightning still calls dataloader checks, so we must return an *iterable*.
            # An empty DataLoader yields 0 batches => no rocklin_val logging.
            return DataLoader([], batch_size=1)
        batch_size = 6000 * 2
        return StructureLoader(self.val_ds, batch_size=batch_size)


class PMPNNLightningModule(pl.LightningModule):
    """Simplified Lightning module for PMPNN SFT training."""
    
    def __init__(self, config: Dict[str, Any], data_module=None):
        super().__init__()
        self.config = config
        self.data_module = data_module  # Store reference to data module instead
        
        logger.info("Loading PMPNN model...")
        self.model = load_pmpnn_training(
            device='cpu', 
            backbone_noise=self.config['backbone_noise'], 
            dropout=self.config['dropout']
        )  # Lightning will handle device placement
        
        # Log whether original validation loader is available
        if self.data_module and hasattr(self.data_module, 'original_val_loader') and self.data_module.original_val_loader is not None:
            logger.info(f"Original validation loader available with {len(self.data_module.original_val_loader)} batches")
        else:
            logger.info("No original validation loader available")
        
        # Save hyperparameters
        self.save_hyperparameters(config)
        
    def configure_optimizers(self):
        """Configure AdamW optimizer with warmup + cosine decay."""
        optimizer = torch.optim.AdamW(
            self.parameters(), 
            lr=float(self.config['learning_rate']),  # Ensure it's a float
            weight_decay=float(self.config['weight_decay']),  # Ensure it's a float
            betas=(0.9, 0.999),
            eps=1e-8
        )
        
        # Calculate total steps for scheduling
        # This is approximate since we don't know exact dataset size
        warmup_steps = int(self.config['warmup_steps'])
        max_epochs = int(self.config.get('max_epochs', self.config['num_epochs']))
        total_steps = max_epochs * 1000  # Rough estimate
        
        # Create warmup + cosine decay scheduler
        def lr_lambda(current_step):
            if current_step < warmup_steps:
                # Linear warmup from 0 to 1
                return float(current_step) / float(max(1, warmup_steps))
            else:
                # Cosine decay from 1 to 0
                progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
                return 0.5 * (1.0 + math.cos(progress * math.pi))
        
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }
    
    def forward(self, X, S, mask, chain_M, residue_idx, chain_encoding_all):
        # Generate random tensor for the randn parameter required by ProteinMPNN from protein_mpnn_utils
        # S is torch.long, so we need to create a float tensor with the same shape
        randn = torch.randn(S.shape, device=S.device, dtype=torch.float32)
        return self.model(X, S, mask, chain_M, residue_idx, chain_encoding_all, randn)
    
    def _shared_step(self, batch, batch_idx, stage="train"):
        """Shared logic for training/validation steps."""
        # StructureLoader returns batch directly, not wrapped in a list
        # The batch is already a list of dictionaries from StructureLoader
        X, S, mask, lengths, chain_M, residue_idx, mask_self, chain_encoding_all = featurize(batch, self.device, use_esm=False)
        
        # Forward pass
        log_probs = self(X, S, mask, chain_M, residue_idx, chain_encoding_all)
        mask_for_loss = mask * chain_M
        
        # Calculate losses (use smoothed for training, NLL for logging)
        if stage == "train":
            _, loss_smoothed_val = loss_smoothed(S, log_probs, mask_for_loss)
        loss, loss_av, true_false = loss_nll(S, log_probs, mask_for_loss)
        
        # Calculate metrics
        total_loss = torch.sum(loss * mask_for_loss)
        total_acc = torch.sum(true_false * mask_for_loss)
        total_weights = torch.sum(mask_for_loss)
        
        if total_weights > 0:
            avg_loss = total_loss / total_weights
            avg_acc = total_acc / total_weights
            perplexity = torch.exp(avg_loss)
        else:
            avg_loss = torch.tensor(0.0, device=self.device)
            avg_acc = torch.tensor(0.0, device=self.device)
            perplexity = torch.tensor(1.0, device=self.device)
        
        # Log metrics
        self.log(f'{stage}/loss_nll', avg_loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log(f'{stage}/token_acc', avg_acc, on_step=True, on_epoch=True, prog_bar=True)
        self.log(f'{stage}/perplexity', perplexity, on_step=True, on_epoch=True)
        
        if stage == "train":
            self.log('train/loss_smoothed', loss_smoothed_val, on_step=True, on_epoch=True)
            return loss_smoothed_val
        else:
            return avg_loss
    
    def training_step(self, batch, batch_idx):
        """Training step."""
        return self._shared_step(batch, batch_idx, "train")
    
    def validation_step(self, batch, batch_idx):
        """Validation step on Rocklin data."""
        # Check if this is a dummy batch (when using full dataset)
        if self.data_module.val_ds is None:
            # Return dummy loss for the empty validation step
            return torch.tensor(0.0, requires_grad=True, device=self.device)
        return self._shared_step(batch, batch_idx, "rocklin_val")
    
    def on_validation_epoch_end(self):
        """Evaluate on original PDB validation set at end of epoch."""
        original_val_loader = None
        if self.data_module and hasattr(self.data_module, 'original_val_loader'):
            original_val_loader = self.data_module.original_val_loader
        
        logger.info(f"on_validation_epoch_end called. original_val_loader is {'not None' if original_val_loader is not None else 'None'}")
        if original_val_loader is not None:
            logger.info("Calling _evaluate_original_val...")
            self._evaluate_original_val(original_val_loader)
        else:
            logger.warning("original_val_loader is None, skipping original validation evaluation")

    def on_train_epoch_end(self):
        """
        If Rocklin validation is disabled (no val loop), optionally still evaluate the
        original PDB validation set at the end of each training epoch.
        """
        if self.data_module is None or getattr(self.data_module, "val_ds", None) is not None:
            return
        original_val_loader = getattr(self.data_module, "original_val_loader", None)
        if original_val_loader is not None:
            logger.info("Rocklin validation disabled; evaluating original_val at train epoch end...")
            self._evaluate_original_val(original_val_loader)
    
    def _evaluate_original_val(self, original_val_loader):
        """Evaluate on original PDB validation set."""
        logger.info("Evaluating on original PDB validation set...")
        self.eval()
        total_loss, total_acc, total_weights = 0.0, 0.0, 0.0
        
        with torch.no_grad():
            for batch in original_val_loader:
                X, S, mask, lengths, chain_M, residue_idx, mask_self, chain_encoding_all = featurize(batch, self.device, use_esm=False)
                
                log_probs = self(X, S, mask, chain_M, residue_idx, chain_encoding_all)
                mask_for_loss = mask * chain_M
                loss, loss_av, true_false = loss_nll(S, log_probs, mask_for_loss)
                
                total_loss += torch.sum(loss * mask_for_loss).cpu().item()
                total_acc += torch.sum(true_false * mask_for_loss).cpu().item()
                total_weights += torch.sum(mask_for_loss).cpu().item()
        
        if total_weights > 0:
            avg_loss = total_loss / total_weights
            avg_acc = total_acc / total_weights
            perplexity = np.exp(avg_loss)
            
            self.log('original_val/loss_nll', avg_loss, on_epoch=True)
            self.log('original_val/token_acc', avg_acc, on_epoch=True)
            self.log('original_val/perplexity', perplexity, on_epoch=True)


def check_required_paths(config: Dict[str, Any]):
    """Check that required paths exist."""
    errors = []
    
    # Check original PDB data if needed
    if config.get('eval_on_original_val', False):
        pdb_data_dir = Path(config.get('path_for_training_data', ''))
        if not pdb_data_dir.exists():
            errors.append(f"PDB training data directory not found: {pdb_data_dir}")
    
    if errors:
        logger.error("Configuration errors:")
        for error in errors:
            logger.error(f"  - {error}")
        raise ValueError("Invalid configuration")


def main(config: Dict[str, Any]):
    """Main training function."""
    # Check required paths
    check_required_paths(config)
    
    # Set up output directory with run-specific subdirectory
    base_output_dir = Path(config['path_for_outputs'])
    
    # Generate unique run name if not provided
    if 'run_name' not in config or config['run_name'] is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_name = f"sft_run_{timestamp}"
    else:
        run_name = config['run_name']
    
    output_dir = base_output_dir / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Saving outputs to: {output_dir}")
    
    # Update config with the actual run name used and timestamp
    config['run_name'] = run_name
    config['run_started_at'] = datetime.now().isoformat()
    
    # Save the config for this run
    config_save_path = output_dir / 'config.yaml'
    with open(config_save_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, indent=2)
    logger.info(f"Saved config to: {config_save_path}")
    
    # Initialize data module
    data_module = PMPNNDataModule(config)
    
    # Initialize model
    model = PMPNNLightningModule(config, data_module)
    
    # Set up wandb logger
    wandb_logger = None
    if config.get('wandb_project'):
        wandb_logger = WandbLogger(
            project=config['wandb_project'],
            entity=config.get('wandb_entity'),
            name=config.get('run_name'),  # Use run_name from config
            save_dir=str(output_dir)
        )
        
        # Log dataset summary to wandb
        if hasattr(data_module, 'dataset_summary'):
            wandb_logger.experiment.config.update(data_module.dataset_summary)
    
    # Set up callbacks
    callbacks = []
    
    # Checkpointing
    checkpoint_callback = ModelCheckpoint(
        dirpath=output_dir / "model_weights",
        save_top_k=-1,
        every_n_epochs=int(config.get('save_every_n_epochs', 2)),
        save_last=True,
    )
    callbacks.append(checkpoint_callback)
    
    # Learning rate monitoring
    lr_monitor = LearningRateMonitor(logging_interval='step')
    callbacks.append(lr_monitor)

    # Early stopping on Rocklin validation perplexity (disable if Rocklin validation is disabled)
    # Note: `rocklin_val/perplexity` is logged with on_epoch=True in `_shared_step`.
    use_full_dataset = bool(config.get("use_full_rocklin_dataset", False))
    rocklin_train_fraction = float(config.get("rocklin_train_fraction", 0.9))
    has_rocklin_val = not (use_full_dataset and rocklin_train_fraction >= 1.0)
    if has_rocklin_val:
        early_stopping = EarlyStopping(
            monitor="rocklin_val/perplexity",
            mode="min",
            patience=5,
        )
        callbacks.append(early_stopping)
    else:
        logger.info("Not adding EarlyStopping: Rocklin validation disabled (rocklin_train_fraction=1.0)")
    
    # Configure trainer based on validation setup
    max_epochs = int(config.get("max_epochs", config["num_epochs"]))
    trainer_kwargs = {
        'max_epochs': max_epochs,
        'min_steps': int(config.get("min_steps", 500)),
        'accelerator': config.get('accelerator', 'auto'),
        'devices': config.get('devices', 'auto'),
        'precision': config.get('precision', '16-mixed'),
        'logger': wandb_logger,
        'callbacks': callbacks,
        'gradient_clip_val': float(config['gradient_clip_val']) if config.get('gradient_clip_val') else None,
        'enable_progress_bar': True,
        'log_every_n_steps': 50,
    }
    
    # If using full dataset, limit validation steps to minimize dummy validation overhead
    # Full-Rocklin mode now uses a real per-cluster validation set, so no special-casing needed.
    
    # Set up trainer
    trainer = pl.Trainer(**trainer_kwargs)
    
    logger.info("Starting training...")
    trainer.fit(model, data_module)
    logger.info("Training completed!")


if __name__ == "__main__":
    import argparse
    import yaml
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML file")
    
    # Add hyperparameter overrides
    parser.add_argument("--learning_rate", type=float, help="Override learning rate")
    parser.add_argument("--weight_decay", type=float, help="Override weight decay")
    parser.add_argument("--warmup_steps", type=int, help="Override warmup steps")
    parser.add_argument("--gradient_clip_val", type=float, help="Override gradient clipping value")
    parser.add_argument("--num_epochs", type=int, help="Override number of epochs")
    parser.add_argument("--run_name", type=str, help="Override run name")
    parser.add_argument("--dropout", type=float, help="Override dropout")
    parser.add_argument("--use_full_rocklin_dataset", action="store_true", 
                       help="Use full Rocklin dataset for training (no train/val split)")
    
    args = parser.parse_args()
    
    # Load base config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Apply CLI overrides
    cli_overrides = {}
    if args.learning_rate is not None:
        config['learning_rate'] = args.learning_rate
        cli_overrides['learning_rate'] = args.learning_rate
    if args.weight_decay is not None:
        config['weight_decay'] = args.weight_decay
        cli_overrides['weight_decay'] = args.weight_decay
    if args.warmup_steps is not None:
        config['warmup_steps'] = args.warmup_steps
        cli_overrides['warmup_steps'] = args.warmup_steps
    if args.gradient_clip_val is not None:
        config['gradient_clip_val'] = args.gradient_clip_val
        cli_overrides['gradient_clip_val'] = args.gradient_clip_val
    if args.num_epochs is not None:
        config['num_epochs'] = args.num_epochs
        cli_overrides['num_epochs'] = args.num_epochs
    if args.run_name is not None:
        config['run_name'] = args.run_name
        cli_overrides['run_name'] = args.run_name
    if args.dropout is not None:
        config['dropout'] = args.dropout
        cli_overrides['dropout'] = args.dropout
    if args.use_full_rocklin_dataset:
        config['use_full_rocklin_dataset'] = True
        cli_overrides['use_full_rocklin_dataset'] = True

    # Log CLI overrides
    if cli_overrides:
        logger.info(f"CLI overrides applied: {cli_overrides}")
    
    main(config)