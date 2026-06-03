#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Training script for CATH classifier model using ESM structure tokens.
"""
import argparse
from loguru import logger
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
import torch.multiprocessing as mp
import pytorch_lightning as pl
from pytorch_lightning.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    LearningRateMonitor,
)
from pytorch_lightning.loggers import WandbLogger

from pdg.fold_class.datasets.cath_dataset import ESMStructureTokensCATHLabelsDataModule
from pdg.fold_class.models.fold_classifier import CATHClassifier
from pdg.fold_class.utils.io import read_list


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train CATH classifier model")

    # Data arguments
    parser.add_argument(
        "--data_dir",
        type=str,
        required=True,
        help="Directory with structure token files",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Output directory for logs and checkpoints",
    )
    parser.add_argument(
        "--run_name",
        type=str,
        required=True,
        help="Run name for wandb tracking and logging",
    )
    parser.add_argument(
        "--cath_root_dir", type=str, required=True, help="Root directory for CATH data"
    )
    parser.add_argument(
        "--resume_ckpt_path",
        type=str,
        help="Path to model checkpoint to resume training",
    )
    parser.add_argument(
        "--file_list",
        type=str,
        help="Path to file with all file names (will automatically construct split based on this)",
    )
    parser.add_argument(
        "--train_file_list", type=str, help="Path to file with training file names"
    )
    parser.add_argument(
        "--val_file_list", type=str, help="Path to file with validation file names"
    )
    parser.add_argument(
        "--test_file_list", type=str, help="Path to file with test file names"
    )
    parser.add_argument(
        "--in_memory", action="store_true", help="Load dataset into memory"
    )
    parser.add_argument(
        "--noisy_input", action="store_true", help="Train classifier with noisy inputs"
    )

    # Model arguments
    parser.add_argument(
        "--d_model", type=int, default=512, help="Dimension of the model"
    )
    parser.add_argument(
        "--nhead", type=int, default=16, help="Number of attention heads"
    )
    parser.add_argument(
        "--num_encoder_layers", type=int, default=5, help="Number of encoder layers"
    )
    parser.add_argument(
        "--dropout", type=float, default=0.1, help="Dropout probability"
    )

    # CATH class numbers
    parser.add_argument(
        "--num_c_classes", type=int, default=5, help="Number of CATH C classes"
    )
    parser.add_argument(
        "--num_a_classes", type=int, default=43, help="Number of CATH A classes"
    )
    parser.add_argument(
        "--num_t_classes", type=int, default=1336, help="Number of CATH T classes"
    )

    # Training arguments
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument(
        "--learning_rate", type=float, default=1e-4, help="Learning rate"
    )
    parser.add_argument("--weight_decay", type=float, default=0.01, help="Weight decay")
    parser.add_argument(
        "--warmup_steps", type=int, default=1000, help="Number of warmup steps"
    )
    parser.add_argument(
        "--max_epochs", type=int, default=100, help="Maximum number of epochs"
    )
    parser.add_argument(
        "--patience", type=int, default=10, help="Patience for early stopping"
    )
    parser.add_argument(
        "--gradient_clip_val", type=float, default=1.0, help="Gradient clipping value"
    )
    parser.add_argument(
        "--accumulate_grad_batches",
        type=int,
        default=1,
        help="Accumulate gradients over multiple batches",
    )
    parser.add_argument(
        "--save_top_k", type=int, default=3, help="Number of checkpoints to save"
    )
    parser.add_argument(
        "--save_every_n_train_steps",
        type=int,
        default=1000,
        help="Save checkpoint every N train steps",
    )

    # Hardware/system arguments
    parser.add_argument(
        "--num_workers", type=int, default=4, help="Number of workers for data loading"
    )
    parser.add_argument(
        "--accelerator",
        type=str,
        default="auto",
        help="Accelerator type (cpu, gpu, tpu, auto)",
    )
    parser.add_argument("--devices", type=int, default=1, help="Number of devices")
    parser.add_argument(
        "--precision",
        type=str,
        default="32-true",
        help="Precision for training (16-mixed, 32-true, etc.)",
    )

    # Miscellaneous
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--wandb_project", type=str, default="cath-classifier", help="W&B project name"
    )
    parser.add_argument(
        "--wandb_entity", type=str, default=None, help="W&B entity name"
    )
    parser.add_argument(
        "--debug", action="store_true", help="Debug mode (fast dev run)"
    )

    return parser.parse_args()


def main():
    """Main function to train the CATH classifier model."""
    # Set multiprocessing method
    mp.set_start_method("spawn", force=True)

    # Parse arguments
    args = parse_args()

    # Set random seed
    pl.seed_everything(args.seed)

    # Create output directory
    output_dir = Path(args.output_dir) / args.run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Output directory: {str(output_dir)}")

    # Read file lists
    if args.train_file_list and args.val_file_list and args.test_file_list:
        train_file_names = read_list(args.train_file_list)
        val_file_names = read_list(args.val_file_list)
        test_file_names = read_list(args.test_file_list)
        file_names = None
    else:
        file_names = read_list(args.file_list)
        train_file_names, val_file_names, test_file_names = None, None, None

    # Initialize data module
    data_module = ESMStructureTokensCATHLabelsDataModule(
        data_dir=args.data_dir,
        file_names=file_names,
        train_file_names=train_file_names,
        val_file_names=val_file_names,
        test_file_names=test_file_names,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        in_memory=args.in_memory,
        cath_root_dir=args.cath_root_dir,
        seed=args.seed,
        output_dir=output_dir / "splits",
    )

    # Initialize model
    num_classes = [
        ("C", args.num_c_classes),
        ("A", args.num_a_classes),
        ("T", args.num_t_classes),
    ]

    if args.noisy_input:
        logger.info("Train classifier with noisy input")

    model = CATHClassifier(
        d_model=args.d_model,
        nhead=args.nhead,
        num_encoder_layers=args.num_encoder_layers,
        dropout=args.dropout,
        num_classes=num_classes,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        noisy_input=args.noisy_input,
    )

    # Set up callbacks
    callbacks = []

    if not args.noisy_input:
        # Checkpoint callback, save the best checkpoints based on val loss
        checkpoint_callback = ModelCheckpoint(
            dirpath=output_dir / "checkpoints",
            save_last=True,
            save_top_k=args.save_top_k,
            monitor="val_loss",
            mode="min",
        )
        early_stop_callback = EarlyStopping(
            monitor="val_loss",
            patience=args.patience,
            mode="min",
        )
        callbacks.append(early_stop_callback)
    else:
        # For training noisy classifier, don't do early stopping
        # and save more checkpoints
        checkpoint_callback = ModelCheckpoint(
            dirpath=output_dir / "checkpoints",
            save_last=True,
            save_top_k=-1,
            every_n_train_steps=args.save_every_n_train_steps,
        )
    callbacks.append(checkpoint_callback)

    # Learning rate monitor
    lr_monitor = LearningRateMonitor(logging_interval="step")
    callbacks.append(lr_monitor)

    # Set up logger
    wandb_logger = WandbLogger(
        project=args.wandb_project,
        entity=args.wandb_entity,
        name=f"fold_classifier-{args.run_name}",
        save_dir=output_dir,
    )
    # Log hyperparameters
    wandb_logger.log_hyperparams(vars(args))

    # Initialize trainer
    trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        accelerator=args.accelerator,
        devices=args.devices,
        logger=wandb_logger,
        callbacks=callbacks,
        gradient_clip_val=args.gradient_clip_val,
        accumulate_grad_batches=args.accumulate_grad_batches,
        precision=args.precision,
        deterministic=True,
        fast_dev_run=args.debug,
    )

    # Log info
    logger.info(f"Starting training with seed {args.seed}")
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

    # Fit the model
    if args.resume_ckpt_path is not None:
        trainer.fit(model, data_module, ckpt_path=args.resume_ckpt_path)
    else:
        trainer.fit(model, data_module)

    # Test the model
    if test_file_names:
        trainer.test(model, data_module)

    # Log best model info
    best_model_path = checkpoint_callback.best_model_path
    best_model_score = checkpoint_callback.best_model_score
    logger.info(f"Best model path: {best_model_path}")
    logger.info(f"Best model score: {best_model_score}")

    return best_model_path


if __name__ == "__main__":
    main()
