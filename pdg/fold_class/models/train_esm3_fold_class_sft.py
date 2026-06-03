#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Training script for ESM3 SFT on CATH fold class dataset using structure tokens only.
"""
import argparse
import yaml
from loguru import logger
from pathlib import Path
from typing import List, Optional, Dict, Any

import torch
import torch.nn as nn
import torch.multiprocessing as mp
import pytorch_lightning as pl
import wandb
from pytorch_lightning.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    LearningRateMonitor,
)
from pytorch_lightning.loggers import WandbLogger

from pdg.fold_class.utils.io import read_list
from esm.utils.constants.esm3 import (
    STRUCTURE_MASK_TOKEN,
    STRUCTURE_PAD_TOKEN,
    STRUCTURE_BOS_TOKEN,
    STRUCTURE_EOS_TOKEN,
    STRUCTURE_CHAINBREAK_TOKEN,
)

from pdg.utils.model_utils import (
    resolve_lora_targets,
    load_esm3_pretrained,
    SaveLoraAdapters,
)

import math
from datetime import datetime

# LoRA / PEFT (optional)
try:
    from peft import LoraConfig, get_peft_model, PeftModel
except Exception:
    LoraConfig = None
    get_peft_model = None
    PeftModel = None


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train ESM3 SFT on CATH fold class dataset"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="pdg/fold_class/configs/esm3_cath_sft_config.yaml",
        help="Path to configuration YAML file",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=None,
        help="Override learning rate",
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=None,
        help="Override weight decay",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Override batch size",
    )
    parser.add_argument(
        "--max_epochs",
        type=int,
        default=None,
        help="Override max training epochs",
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=None,
        help="Override max training steps",
    )
    parser.add_argument(
        "--accumulate_grad_batches",
        type=int,
        default=None,
        help="Override gradient accumulation steps",
    )
    parser.add_argument(
        "--lora_enabled",
        action="store_true",
        help="Enable LoRA",
    )
    return parser.parse_args()


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


class ESM3CATHMLMModule(pl.LightningModule):
    """
    PyTorch Lightning module for ESM3 MLM training on CATH fold class dataset.
    Focuses on structure tokens only with hardcoded masking strategies.
    """

    def __init__(
        self,
        learning_rate: float = 1e-6,
        weight_decay: float = 0.01,
        warmup_ratio: float = 0.1,
        lora_cfg: dict | None = None,
    ):
        super().__init__()
        self.save_hyperparameters()

        # Initialize ESM3 model
        self.model = load_esm3_pretrained()

        # Optional LoRA
        self.lora_cfg = lora_cfg or {"enabled": False}
        if self.lora_cfg.get("enabled", False):
            if LoraConfig is None or get_peft_model is None:
                raise RuntimeError(
                    "peft not installed but lora.enabled=True. `pip install -U peft`"
                )
            target_patterns = self.lora_cfg.get("target_patterns")
            targets = resolve_lora_targets(self.model, target_patterns)
            if not targets:
                all_linear = [
                    n for n, m in self.model.named_modules() if isinstance(m, nn.Linear)
                ]
                logger.error(
                    "LoRA enabled but no targets matched. Provided patterns=%s. "
                    "Available Linear modules (sample up to 50): %s",
                    target_patterns,
                    ", ".join(all_linear[:50]),
                )
                raise RuntimeError(
                    "No LoRA targets matched; adjust lora.target_patterns in config."
                )
            lora = LoraConfig(
                r=int(self.lora_cfg.get("r", 8)),
                lora_alpha=int(self.lora_cfg.get("alpha", 16)),
                lora_dropout=float(self.lora_cfg.get("dropout", 0.0)),
                bias=str(self.lora_cfg.get("bias", "none")),
                target_modules=targets,
                modules_to_save=self.lora_cfg.get("modules_to_save", []),
            )
            self.model = get_peft_model(self.model, lora)
            try:
                self.model.print_trainable_parameters()
            except Exception:
                trainable = sum(
                    p.numel() for p in self.model.parameters() if p.requires_grad
                )
                total = sum(p.numel() for p in self.model.parameters())
                logger.info(f"LoRA enabled. Trainable params: {trainable} / {total}")

        # Initialize loss function (ignore pad token for unmasked positions)
        self.criterion = torch.nn.CrossEntropyLoss(ignore_index=STRUCTURE_PAD_TOKEN)
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.warmup_ratio = warmup_ratio

    def forward(self, struct_tokens: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass through ESM3 model.

        Args:
            struct_tokens: Structure tokens [B, L]

        Returns:
            Dictionary containing model outputs
        """
        # Forward pass through ESM3 model (structure-only)
        # ESM3 open weights run in bfloat16 on CUDA; wrap with autocast to avoid dtype mismatch
        device_type = (
            self.device.type if hasattr(self, "device") else struct_tokens.device.type
        )
        use_amp = device_type == "cuda"
        autocast_kwargs = {
            "enabled": use_amp,
            "device_type": device_type,
            "dtype": torch.bfloat16,
        }
        with torch.autocast(**autocast_kwargs):
            outputs = self.model(structure_tokens=struct_tokens)

        # Extract structure logits
        struct_logits = outputs.structure_logits

        return {
            "struct_logits": struct_logits,
        }

    @torch.no_grad()
    def _cosine_mask_schedule(
        self,
        t: torch.Tensor,
        eps: float = 1e-6,
        clamp_alpha: tuple[float, float] = (1e-6, 1.0 - 1e-6),
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Cosine schedule for masked diffusion (continuous time).
        Returns (alpha_t, p_mask_t) where p_mask_t is masking fraction.
        From https://arxiv.org/pdf/2406.04329, Table 4
        """
        alpha_t = 1 - torch.cos(0.5 * math.pi * (1.0 - t))
        alpha_t = torch.clamp(alpha_t, clamp_alpha[0], clamp_alpha[1])
        p_mask_t = 1.0 - alpha_t
        p_mask_t = torch.clamp(p_mask_t, eps, 1.0 - eps)
        return alpha_t, p_mask_t

    def _create_masks(self, struct_tokens: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Create masks for structure tokens using diffusion-style cosine schedule.

        Args:
            struct_tokens: Structure tokens [B, L]

        Returns:
            Dictionary containing masked inputs, labels, and mask positions
        """
        batch_size, seq_len = struct_tokens.shape
        device = struct_tokens.device

        # Sample a diffusion time per sample and compute masking probability
        t = torch.rand(batch_size, device=device)
        _, p_mask_t = self._cosine_mask_schedule(t)
        p_mask_t = p_mask_t.view(batch_size, 1).expand(batch_size, seq_len)

        # Create mask positions per sample
        mask_positions = torch.rand(batch_size, seq_len, device=device) < p_mask_t

        # Only positions with non-special tokens can be masked
        token_mask = (
            (struct_tokens != STRUCTURE_PAD_TOKEN)
            & (struct_tokens != STRUCTURE_BOS_TOKEN)
            & (struct_tokens != STRUCTURE_EOS_TOKEN)
            & (struct_tokens != STRUCTURE_CHAINBREAK_TOKEN)
        )
        mask_positions = mask_positions & token_mask.bool()

        # Ensure at least one masked token per sample to avoid NaN loss when all targets are ignored
        per_sample_mask_counts = mask_positions.sum(dim=1)
        has_any_token = token_mask.any(dim=1)
        need_fix = (per_sample_mask_counts == 0) & has_any_token
        if need_fix.any():
            # pick first valid token per affected sample
            first_valid_idx = token_mask.float().argmax(dim=1)
            rows = torch.nonzero(need_fix, as_tuple=False).squeeze(-1)
            cols = first_valid_idx[rows]
            mask_positions[rows, cols] = True

        # Create masked input (replace masked positions with mask token)
        masked_tokens = struct_tokens.clone()
        masked_tokens[mask_positions] = STRUCTURE_MASK_TOKEN

        # Create labels (original tokens for masked positions, pad token for unmasked)
        labels = torch.full_like(struct_tokens, STRUCTURE_PAD_TOKEN)
        labels[mask_positions] = struct_tokens[mask_positions]

        return {
            "masked_tokens": masked_tokens,
            "labels": labels,
        }

    def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        """
        Training step.

        Args:
            batch: Dictionary containing struct_tokens, cath_codes, file_ids
            batch_idx: Batch index

        Returns:
            Training loss
        """
        struct_tokens = batch

        # Create masks for MLM training
        mask_data = self._create_masks(struct_tokens)
        masked_tokens = mask_data["masked_tokens"]
        labels = mask_data["labels"]

        # Forward pass
        outputs = self.forward(masked_tokens)
        struct_logits = outputs["struct_logits"]

        # Compute loss on masked positions only
        loss = self.criterion(struct_logits.transpose(1, 2), labels)

        # Log metrics
        self.log(
            "train/loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            batch_size=struct_tokens.size(0),
        )

        return loss

    def validation_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        """
        Validation step.

        Args:
            batch: Dictionary containing struct_tokens
            batch_idx: Batch index

        Returns:
            Validation loss
        """
        struct_tokens = batch

        # Create masks for MLM evaluation
        mask_data = self._create_masks(struct_tokens)
        masked_tokens = mask_data["masked_tokens"]
        labels = mask_data["labels"]
        mask_positions = masked_tokens == STRUCTURE_MASK_TOKEN

        # Forward pass
        outputs = self.forward(masked_tokens)
        struct_logits = outputs["struct_logits"]

        # Compute loss on masked positions only
        loss = self.criterion(struct_logits.transpose(1, 2), labels)

        # Compute accuracy on masked positions
        pred_tokens = struct_logits.argmax(dim=2)
        num_masked = mask_positions.sum().clamp_min(1)
        correct = (pred_tokens == labels) & mask_positions
        accuracy = correct.float().sum() / num_masked.float()

        # Perplexity on masked positions (from CE averaged over masked positions)
        perplexity = torch.exp(loss.detach())

        # Log metrics
        self.log(
            "val/loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=struct_tokens.size(0),
        )
        self.log(
            "val/acc",
            accuracy,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=struct_tokens.size(0),
        )
        self.log(
            "val/ppl",
            perplexity,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=struct_tokens.size(0),
        )

        return loss

    def _evaluate_batch(self, struct_tokens: torch.Tensor) -> Dict[str, torch.Tensor]:
        mask_data = self._create_masks(struct_tokens)
        masked_tokens = mask_data["masked_tokens"]
        labels = mask_data["labels"]
        outputs = self.forward(masked_tokens)
        struct_logits = outputs["struct_logits"]
        loss = self.criterion(struct_logits.transpose(1, 2), labels)
        pred_tokens = struct_logits.argmax(dim=2)
        mask_positions = masked_tokens == STRUCTURE_MASK_TOKEN
        num_masked = mask_positions.sum().clamp_min(1)
        correct = (pred_tokens == labels) & mask_positions
        accuracy = correct.float().sum() / num_masked.float()
        perplexity = torch.exp(loss.detach())
        return {"loss": loss, "acc": accuracy, "ppl": perplexity}

    def on_validation_epoch_end(self):
        # Evaluate on additional random validation set if available
        dm = self.trainer.datamodule
        if hasattr(dm, "val_random_dataloader"):
            dl = dm.val_random_dataloader()
            if dl is not None:
                agg_loss = []
                agg_acc = []
                agg_ppl = []
                for batch in dl:
                    struct_tokens = (
                        batch["struct_tokens"] if isinstance(batch, dict) else batch
                    )
                    metrics = self._evaluate_batch(struct_tokens.to(self.device))
                    agg_loss.append(metrics["loss"].detach())
                    agg_acc.append(metrics["acc"].detach())
                    agg_ppl.append(metrics["ppl"].detach())
                if len(agg_loss) > 0:
                    mean_loss = torch.stack(agg_loss).mean()
                    mean_acc = torch.stack(agg_acc).mean()
                    mean_ppl = torch.stack(agg_ppl).mean()
                    self.log("val_random/loss", mean_loss, prog_bar=True)
                    self.log("val_random/acc", mean_acc, prog_bar=True)
                    self.log("val_random/ppl", mean_ppl, prog_bar=True)

    def on_fit_end(self):
        """Persist LoRA adapters (if enabled) alongside Lightning training artifacts."""
        try:
            if (
                self.lora_cfg.get("enabled", False)
                and PeftModel is not None
                and isinstance(self.model, PeftModel)
            ):
                out = Path(self.trainer.default_root_dir) / "lora_adapter"
                out.mkdir(parents=True, exist_ok=True)
                self.model.save_pretrained(str(out))
                logger.info(f"Saved LoRA adapters to: {out}")
        except Exception as e:
            logger.warning(f"Failed to save LoRA adapters on fit end: {e}")

    def configure_optimizers(self):
        """AdamW with linear warmup -> cosine decay, stepped per *training step*."""
        trainable_params = [p for p in self.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=float(self.learning_rate),
            weight_decay=float(self.weight_decay),
            betas=(0.9, 0.95),
            eps=1e-8,
        )

        # ---- Compute total optimizer steps (handles grad accumulation & DDP) ----
        total_steps = (
            self.trainer.max_steps
            if self.trainer.max_steps and self.trainer.max_steps > 0
            else int(self.trainer.estimated_stepping_batches)
        )
        # Set a minimum warmup steps
        warmup_steps = int(max(50, round(self.warmup_ratio * total_steps)))
        decay_steps = max(1, total_steps - warmup_steps)

        # ---- Build warmup + cosine (per-step) ----
        from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR

        schedulers = []
        milestones = []

        if warmup_steps > 0:
            # LinearLR scales the base LR by a factor ∈ [start_factor, end_factor]
            # Set start_factor near 0 to truly warm up from ~0 → base_lr.  :contentReference[oaicite:6]{index=6}
            warmup = LinearLR(
                optimizer,
                start_factor=1e-8,
                end_factor=1.0,
                total_iters=warmup_steps,
            )
            schedulers.append(warmup)
            milestones.append(warmup_steps)

        cosine = CosineAnnealingLR(
            optimizer,
            T_max=decay_steps,  # number of *step* updates in cosine phase  :contentReference[oaicite:7]{index=7}
            eta_min=0.0,
        )
        schedulers.append(cosine)

        # If no warmup, SequentialLR still works with a single scheduler
        scheduler = SequentialLR(
            optimizer, schedulers=schedulers, milestones=milestones or [0]
        )

        # ---- Lightning integration: step the scheduler EVERY BATCH ----
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",  # <— critical: per-step updates  :contentReference[oaicite:8]{index=8}
                "frequency": 1,
            },
        }


class CATHESM3DataModule(pl.LightningDataModule):
    """
    PyTorch Lightning DataModule for CATH dataset with ESM3 SFT filtering.
    Extends existing CATH infrastructure to filter by target CATH code.
    """

    def __init__(
        self,
        data_dir: str,
        cath_root_dir: str,
        target_cath_code: str,
        all_file_names: List[str] | None = None,
        file_names: List[str] = None,
        train_file_names: List[str] = None,
        val_file_names: List[str] = None,
        batch_size: int = 8,
        num_workers: int = 8,
        in_memory: bool = False,
        val_split: float = 0.1,
        seed: int = 1337,
        output_dir: str = None,
        extra_val_size: int | None = None,
        max_length: int = 512,
    ):
        super().__init__()

        self.data_dir = Path(data_dir)
        self.cath_root_dir = Path(cath_root_dir)
        self.target_cath_code = target_cath_code
        self.all_file_names = all_file_names
        self.file_names = file_names
        self.train_file_names = train_file_names
        self.val_file_names = val_file_names
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.in_memory = in_memory
        self.val_split = val_split
        self.seed = seed
        self.output_dir = Path(output_dir) if output_dir else None
        self.extra_val_size = extra_val_size
        self.val_random_file_names: List[str] | None = None
        self.val_random_dataset = None
        self.max_length = max_length

        # Initialize CATH label transform
        from pdg.fold_class.datasets.cath_dataset import CATHLabelTransform

        self.cath_label_transform = CATHLabelTransform(root_dir=cath_root_dir)

        # Set random seed
        pl.seed_everything(seed)

    def _filter_by_cath_code(self, file_names: List[str]) -> List[str]:
        """
        Filter file names by target CATH code.

        Args:
            file_names: List of file names to filter

        Returns:
            Filtered list of file names matching target CATH code
        """
        filtered_files = []

        for file_name in file_names:
            # Get CATH codes for this file
            cath_codes = self.cath_label_transform(id=file_name)

            # Check if any CATH code matches the target
            if self._should_include_structure(cath_codes):
                filtered_files.append(file_name)

        logger.info(
            f"Filtered {len(file_names)} files to {len(filtered_files)} files matching CATH code {self.target_cath_code}"
        )
        return filtered_files

    def _should_include_structure(self, cath_codes: List[str]) -> bool:
        """
        Determine if structure should be included based on CATH code filtering.

        Args:
            cath_codes: List of CATH codes for a structure

        Returns:
            True if structure should be included
        """
        if not cath_codes:
            return False

        # Auto-detect level from target code (number of dots + 1)
        target_level = self.target_cath_code.count(".") + 1

        for cath_code in cath_codes:
            if cath_code is None:
                continue
            if target_level == 4:  # H-level: exact match
                if cath_code == self.target_cath_code:
                    return True
            else:  # C, A, T levels: prefix match
                if (
                    cath_code.startswith(self.target_cath_code + ".")
                    or cath_code == self.target_cath_code
                ):
                    return True

        return False

    def setup(self, stage: Optional[str] = None):
        """Set up datasets for training, validation, and testing."""
        if stage == "fit" or stage is None:
            if self.file_names is not None:
                # Filter files by CATH code
                filtered_files = self._filter_by_cath_code(self.file_names)

                # Build class-aware train/val split
                file_to_classes = self._get_file_class_mapping(filtered_files)
                train_files, val_files = self._class_aware_train_val_split(
                    filtered_files, file_to_classes
                )
                self.train_file_names = train_files
                self.val_file_names = val_files

                # Save splits if output directory is provided
                if self.output_dir:
                    self.output_dir.mkdir(parents=True, exist_ok=True)
                    from pdg.fold_class.utils.io import write_list

                    write_list(
                        self.train_file_names, self.output_dir / "train_files.txt"
                    )
                    write_list(self.val_file_names, self.output_dir / "val_files.txt")

            # Create datasets
            self.train_dataset = self._create_dataset(
                self._filter_by_length(self.train_file_names)
            )
            self.val_dataset = self._create_dataset(
                self._filter_by_length(self.val_file_names)
            )

            # Create additional random validation set from original file list (unfiltered)
            if self.all_file_names is not None and len(self.all_file_names) > 0:
                import random

                random.seed(self.seed)
                candidates = [
                    f
                    for f in self.all_file_names
                    if f not in set(self.train_file_names or [])
                ]
                # Length filter candidates first
                candidates = self._filter_by_length(candidates)
                if len(candidates) == 0:
                    candidates = list(self.all_file_names)
                size = (
                    self.extra_val_size
                    if self.extra_val_size is not None
                    else max(1, min(500, int(0.05 * len(candidates))))
                )
                if size > len(candidates):
                    size = len(candidates)
                self.val_random_file_names = random.sample(candidates, size)
                self.val_random_dataset = self._create_dataset(
                    self.val_random_file_names
                )
                if self.output_dir:
                    from pdg.fold_class.utils.io import write_list

                    write_list(
                        self.val_random_file_names,
                        self.output_dir / "val_random_files.txt",
                    )

        elif stage == "test":
            # For testing, use validation dataset
            self.test_dataset = self.val_dataset

    def _create_dataset(self, file_names: List[str]):
        """Create dataset from file names."""
        from pdg.fold_class.datasets.cath_dataset import (
            ESMStructureTokensCATHLabelsDataset,
        )

        return ESMStructureTokensCATHLabelsDataset(
            file_names=file_names,
            data_dir=self.data_dir,
            in_memory=self.in_memory,
            num_workers=self.num_workers,
            cath_label_transform=self.cath_label_transform,
        )

    def _filter_by_length(self, file_names: List[str]) -> List[str]:
        """Keep only files with length <= max_length."""
        kept: List[str] = []
        total = len(file_names)
        for fname in file_names:
            try:
                tokens = torch.load(self.data_dir / f"{fname}.pt", weights_only=False)
                length = (
                    int(tokens.shape[0])
                    if hasattr(tokens, "shape")
                    else int(len(tokens))
                )
                if length <= self.max_length:
                    kept.append(fname)
            except Exception as e:
                logger.warning(f"Skipping {fname} due to load error: {e}")
                continue
        if total:
            logger.info(
                f"Length filter (<= {self.max_length}): kept {len(kept)}/{total}"
            )
        return kept

    def _get_file_class_mapping(self, file_names: List[str]) -> Dict[str, List[str]]:
        """
        Map each file to C/A/T class strings using CATHLabelTransform.
        """
        file_to_classes: Dict[str, List[str]] = {}
        for file_name in file_names:
            cath_codes = self.cath_label_transform(id=file_name)
            if not cath_codes:
                continue
            classes: List[str] = []
            for code in cath_codes:
                if code is None:
                    continue
                parts = code.split(".")
                if len(parts) >= 1:
                    classes.append(parts[0])
                if len(parts) >= 2:
                    classes.append(f"{parts[0]}.{parts[1]}")
                if len(parts) >= 3:
                    classes.append(f"{parts[0]}.{parts[1]}.{parts[2]}")
            if classes:
                file_to_classes[file_name] = classes
        return file_to_classes

    def _class_aware_train_val_split(
        self,
        all_files: List[str],
        file_to_classes: Dict[str, List[str]],
    ) -> tuple[List[str], List[str]]:
        """
        Create a train/val split that ensures each class appears at least once in val.
        """
        import random

        random.seed(self.seed)

        # Reverse mapping
        class_to_files: Dict[str, List[str]] = {}
        for file, classes in file_to_classes.items():
            for cls in classes:
                class_to_files.setdefault(cls, []).append(file)

        # Ensure validation has at least one per class
        val_files = set()
        for cls, files in class_to_files.items():
            if files:
                val_files.add(random.choice(files))

        # Desired val size
        total_files = len(all_files)
        desired_val_size = int(self.val_split * total_files)
        remaining = [f for f in all_files if f not in val_files]
        random.shuffle(remaining)
        additional_needed = max(0, desired_val_size - len(val_files))
        val_files.update(remaining[:additional_needed])

        train_files = [f for f in all_files if f not in val_files]
        random.shuffle(train_files)
        val_files_list = list(val_files)
        random.shuffle(val_files_list)
        return train_files, val_files_list

    def train_dataloader(self):
        """Get training dataloader."""
        from torch.utils.data import DataLoader

        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=0,
            collate_fn=self._collate_fn,
        )

    def val_dataloader(self):
        """Get validation dataloader."""
        from torch.utils.data import DataLoader

        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=self._collate_fn,
        )

    def val_random_dataloader(self):
        """Get random validation dataloader if available."""
        if self.val_random_dataset is None:
            return None
        from torch.utils.data import DataLoader

        return DataLoader(
            self.val_random_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=self._collate_fn,
        )

    def _collate_fn(self, batch):
        """
        Custom collate function for ESM3 SFT training.
        Only handles structure tokens and attention masks.
        """
        from torch.nn.utils.rnn import pad_sequence
        from esm.utils.constants.esm3 import STRUCTURE_PAD_TOKEN

        tokens_list, _ = zip(*batch)
        return pad_sequence(
            tokens_list, batch_first=True, padding_value=STRUCTURE_PAD_TOKEN
        )


def main():
    """Main function to train ESM3 SFT on CATH fold class dataset."""
    # Set multiprocessing method
    mp.set_start_method("spawn", force=True)

    # Parse arguments and load configuration
    args = parse_args()
    config = load_config(args.config)

    # # Apply CLI overrides into config if provided
    # if args.target_cath_code is not None:
    #     config['target_cath_code'] = args.target_cath_code

    target_cath_codes = config["target_cath_codes"]
    logger.info(f"Running SFT on {len(target_cath_codes)} target CATH codes")
    logger.info(f"Target CATH codes: {target_cath_codes}")

    if args.learning_rate is not None:
        config["learning_rate"] = args.learning_rate
    if args.weight_decay is not None:
        config["weight_decay"] = args.weight_decay
    if args.max_epochs is not None:
        config["max_epochs"] = args.max_epochs
    if args.max_steps is not None:
        config["max_steps"] = args.max_steps
    if args.accumulate_grad_batches is not None:
        config["accumulate_grad_batches"] = args.accumulate_grad_batches
    if args.lora_enabled is not None:
        config["lora"]["enabled"] = args.lora_enabled
    if args.batch_size is not None:
        config["batch_size"] = args.batch_size
    # Set random seed
    pl.seed_everything(config["seed"])

    for target_cath_code in target_cath_codes:
        logger.info(f"Running SFT on target CATH code: {target_cath_code}")
        # Construct run name: timestamp + target cath code, with optional config suffix
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        target_code_sanitized = target_cath_code.replace(".", "-")
        base_run_name = f"{timestamp}_cath-{target_code_sanitized}"
        if config["lora"]["enabled"]:
            base_run_name += "_lora"
        if config.get("run_name"):
            run_name = f"{base_run_name}_{config['run_name']}"
        else:
            run_name = base_run_name

        # Create output directory
        output_dir = Path(config["output_dir"]) / run_name
        output_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Output directory: {str(output_dir)}")

        # Read file lists
        if "train_file_list" in config and "val_file_list" in config:
            train_file_names = read_list(config["train_file_list"])
            val_file_names = read_list(config["val_file_list"])
            file_names = None
        else:
            file_names = read_list(config["file_list"])
            train_file_names, val_file_names = None, None

        # Initialize data module
        data_module = CATHESM3DataModule(
            data_dir=config["data_dir"],
            cath_root_dir=config["cath_root_dir"],
            target_cath_code=target_cath_code,
            all_file_names=file_names,
            file_names=file_names,
            train_file_names=train_file_names,
            val_file_names=val_file_names,
            batch_size=int(config["batch_size"]),
            num_workers=int(config["num_workers"]),
            in_memory=config["in_memory"],
            val_split=float(config["val_split"]),
            seed=int(config["seed"]),
            output_dir=output_dir / "splits",
            extra_val_size=None,
            max_length=int(config.get("max_length", 512)),
        )

        # Initialize model
        model = ESM3CATHMLMModule(
            learning_rate=float(config["learning_rate"]),
            weight_decay=float(config["weight_decay"]),
            warmup_ratio=float(config["warmup_ratio"]),
            lora_cfg=config.get("lora", {"enabled": False}),
        )

        # Set up callbacks
        callbacks = []

        # Checkpoint callback
        checkpoint_callback = ModelCheckpoint(
            dirpath=output_dir / "checkpoints",
            save_last=True,
            save_top_k=config["save_top_k"],
            every_n_epochs=config["save_every_n_epochs"],
            monitor="val/loss",
            mode="min",
        )
        callbacks.append(checkpoint_callback)

        # Early stopping callback
        early_stop_callback = EarlyStopping(
            monitor="val/loss",
            patience=int(config["patience"]),
            mode="min",
            min_delta=1e-3,
        )
        callbacks.append(early_stop_callback)

        # Learning rate monitor
        lr_monitor = LearningRateMonitor(logging_interval="step")
        callbacks.append(lr_monitor)

        # Optional: snapshot adapters after each validation if LoRA is enabled
        if config.get("lora", {}).get("enabled", False) and config["lora"].get(
            "save_adapter_every_val", True
        ):
            callbacks.append(SaveLoraAdapters(out_dir=output_dir / "lora_adapters"))

        # Set up logger (only if wandb is enabled)
        run_id = wandb.util.generate_id()  # unique per run
        if config.get("wandb", False):
            wandb_logger = WandbLogger(
                project=config["wandb_project"],
                entity=config.get("wandb_entity"),
                name=run_name,
                save_dir=output_dir,
                resume="never",
                id=run_id,
                reinit=True,
            )
            # Log hyperparameters
            wandb_logger.log_hyperparams(config)
        else:
            wandb_logger = None

        # Initialize trainer
        trainer = pl.Trainer(
            max_epochs=int(config["max_epochs"]),
            max_steps=int(config["max_steps"]),
            min_steps=int(config["min_steps"]),
            accelerator=config["accelerator"],
            devices=config["devices"],
            logger=wandb_logger,
            callbacks=callbacks,
            gradient_clip_val=float(config["gradient_clip_val"]),
            accumulate_grad_batches=int(config["accumulate_grad_batches"]),
            precision=config["precision"],
            fast_dev_run=config["debug"],
        )

        # Log info
        logger.info(f"Starting ESM3 CATH SFT training with seed {int(config['seed'])}")
        logger.info(f"Target CATH code: {target_cath_code}")
        logger.info(f"Run name: {run_name}")
        logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

        # Fit the model
        if "resume_ckpt_path" in config and config["resume_ckpt_path"]:
            trainer.fit(model, data_module, ckpt_path=config["resume_ckpt_path"])
        else:
            trainer.fit(model, data_module)

        # Log best model info
        best_model_path = checkpoint_callback.best_model_path
        best_model_score = checkpoint_callback.best_model_score
        logger.info(f"Best model path: {best_model_path}")
        logger.info(f"Best model score: {best_model_score}")

        # Try to explicitly close wandb to start new session
        if wandb_logger is not None:
            try:
                wandb_logger.finalize("success")  # PL’s canonical shutdown
                wandb.finish()
            except Exception:
                pass


if __name__ == "__main__":
    main()
