from __future__ import annotations

import argparse
import yaml
from typing import List
import torch
import pytorch_lightning as pl
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    LearningRateMonitor,
)
from loguru import logger

from esm.utils.constants.esm3 import (
    SEQUENCE_MASK_TOKEN,
    SEQUENCE_PAD_TOKEN,
    SEQUENCE_BOS_TOKEN,
    SEQUENCE_EOS_TOKEN,
)
from esm.sdk.api import ESMProtein

from pdg.fitness.datamodule import FitnessDataModule, HoldoutConfig, SplitPolicy
from pdg.utils.model_utils import (
    load_esm3_pretrained,
    resolve_lora_targets,
    SaveLoraAdapters,
)
from pdg.fitness.model_utils import configure_optimizers_with_warmup_cosine
from pdg.fitness.utils import load_cif_backbone_to_atom37, esm_tokenize_seqs
from pdg.fitness.constants import get_mutated_region, get_wt_seq

from pathlib import Path
import wandb
from datetime import datetime


@torch.no_grad()
def beta_linear_mask_schedule(
    batch_size: int,
    device: torch.device,
    eps: float = 1e-6,
    clamp_alpha: tuple[float, float] = (1e-6, 1.0 - 1e-6),
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Mixture schedule for masked diffusion (continuous time-style API).
    Returns (alpha_t, p_mask_t) where p_mask_t is the masking fraction.

    Spec:
    - With probability 0.8, p_mask ~ Beta(3, 9)   (mean 0.25)
    - With probability 0.2, p_mask ~ Uniform(0,1) (mean 0.5)
    => E[p_mask] = 0.8*0.25 + 0.2*0.5 = 0.30
    """
    choose_beta = torch.rand(batch_size, device=device) < 0.8

    beta_dist = torch.distributions.Beta(
        concentration1=torch.tensor(3.0, device=device),
        concentration0=torch.tensor(9.0, device=device),
    )
    p_mask_beta = beta_dist.sample((batch_size,)).to(device=device)
    p_mask_uni = torch.rand((batch_size,), device=device)

    p_mask_t = torch.where(choose_beta, p_mask_beta, p_mask_uni)
    p_mask_t = torch.clamp(p_mask_t, eps, 1.0 - eps)

    alpha_t = 1.0 - p_mask_t
    alpha_t = torch.clamp(alpha_t, clamp_alpha[0], clamp_alpha[1])

    return alpha_t, p_mask_t


def create_sft_mlm_masks(
    sequence_tokens: torch.Tensor,
    *,
    full_length_input: bool,
    mutated_region: tuple[int, int] | None = None,
    wt_tokens: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """
    Create masked-input tokens and labels for SFT MLM training/eval.

    Kept in this file so train-time and offline evaluation share identical logic.

    Args:
        sequence_tokens: Tensor (B, L) of ESM3 sequence tokens (includes BOS/EOS).
        full_length_input: If True, expand mutated-region-only sequences to full-length
            using wt_tokens and mutated_region.
        mutated_region: (start_idx, end_idx) in full-length WT coordinates (0-based, end exclusive).
        wt_tokens: Tensor (L_full+2,) WT tokens including BOS/EOS (required if full_length_input=True).
    """
    if sequence_tokens.ndim != 2:
        raise ValueError(
            f"sequence_tokens must have shape (B, L), got {sequence_tokens.shape}"
        )

    batch_size, seq_len = sequence_tokens.shape
    device = sequence_tokens.device

    if full_length_input:
        if wt_tokens is None or mutated_region is None:
            raise ValueError(
                "full_length_input=True requires wt_tokens and mutated_region."
            )
        start_idx, end_idx = mutated_region
        wt_tokens_dev = wt_tokens.to(device=device)
        full_len = int(wt_tokens_dev.shape[0])

        mutated_tokens = sequence_tokens[:, 1:-1]
        mutated_len = int(mutated_tokens.shape[1])
        expected_mutated_len = int(end_idx - start_idx)
        if mutated_len != expected_mutated_len:
            raise ValueError(
                f"Mutated region length mismatch: got {mutated_len}, expected {expected_mutated_len}"
            )

        full_tokens = wt_tokens_dev.unsqueeze(0).repeat(batch_size, 1).clone()
        full_tokens[:, start_idx + 1 : end_idx + 1] = mutated_tokens
        sequence_tokens = full_tokens
        seq_len = full_len

    _, p_mask_t = beta_linear_mask_schedule(batch_size, device)
    p_mask_t = p_mask_t.view(batch_size, 1).expand(batch_size, seq_len)
    mask_positions = torch.rand(batch_size, seq_len, device=device) < p_mask_t

    token_mask = (
        (sequence_tokens != SEQUENCE_PAD_TOKEN)
        & (sequence_tokens != SEQUENCE_BOS_TOKEN)
        & (sequence_tokens != SEQUENCE_EOS_TOKEN)
    )
    mask_positions = mask_positions & token_mask.bool()

    if full_length_input:
        assert mutated_region is not None
        start_idx, end_idx = mutated_region
        pos_rel = torch.arange(seq_len, device=device, dtype=torch.long) - 1
        is_fixed = (pos_rel < start_idx) | (pos_rel >= end_idx)
        is_fixed[0] = True
        is_fixed[seq_len - 1] = True
        mask_positions = mask_positions & (~is_fixed.unsqueeze(0))

    per_sample_mask_counts = mask_positions.sum(dim=1)
    has_any_token = token_mask.any(dim=1)
    need_fix = (per_sample_mask_counts == 0) & has_any_token
    if need_fix.any():
        if full_length_input:
            assert mutated_region is not None
            start_idx, end_idx = mutated_region
            pos_rel = torch.arange(seq_len, device=device, dtype=torch.long) - 1
            is_fixed = (pos_rel < start_idx) | (pos_rel >= end_idx)
            is_fixed[0] = True
            is_fixed[seq_len - 1] = True
            mutable_mask = token_mask & (~is_fixed.unsqueeze(0))
            first_valid_idx = mutable_mask.float().argmax(dim=1)
        else:
            first_valid_idx = token_mask.float().argmax(dim=1)

        rows = torch.nonzero(need_fix, as_tuple=False).squeeze(-1)
        cols = first_valid_idx[rows]
        mask_positions[rows, cols] = True

    masked_tokens = sequence_tokens.clone()
    masked_tokens[mask_positions] = SEQUENCE_MASK_TOKEN

    labels = torch.full_like(sequence_tokens, SEQUENCE_PAD_TOKEN)
    labels[mask_positions] = sequence_tokens[mask_positions]

    return {"masked_tokens": masked_tokens, "labels": labels}


class ESM3SequenceSFTModule(pl.LightningModule):
    def __init__(
        self,
        learning_rate: float = 1e-4,
        weight_decay: float = 0.0,
        warmup_ratio: float = 0.1,
        lora_cfg: dict | None = None,
        structure_cif_path: str | None = None,
        full_length_input: bool = False,
        dataset_name: str | None = None,
    ):
        super().__init__()
        self.save_hyperparameters()

        # Load pretrained ESM3
        self.model = load_esm3_pretrained()

        # Optional LoRA
        self.lora_cfg = lora_cfg or {"enabled": False}
        if self.lora_cfg.get("enabled", False):
            try:
                from peft import LoraConfig, get_peft_model
                import torch.nn as nn
            except Exception as e:
                raise RuntimeError(
                    "peft not installed but lora.enabled=True. `pip install -U peft`"
                )

            targets = resolve_lora_targets(
                self.model, self.lora_cfg.get("target_patterns")
            )
            if not targets:
                # enumerate some Linear modules for debugging
                import torch.nn as nn

                all_linear = [
                    n for n, m in self.model.named_modules() if isinstance(m, nn.Linear)
                ]
                raise RuntimeError(
                    "No LoRA targets matched; adjust lora.target_patterns. "
                    f"Available Linear modules (sample up to 50): {', '.join(all_linear[:50])}"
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

        # Loss ignores pad token; loss computed on masked positions via labels
        self.criterion = torch.nn.CrossEntropyLoss(ignore_index=SEQUENCE_PAD_TOKEN)
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        self.warmup_ratio = float(warmup_ratio)

        # Full-length input handling
        self.full_length_input = bool(full_length_input)
        self.fixed_positions: List[int] | None = None
        self.wt_tokens: torch.Tensor | None = None
        if self.full_length_input:
            if dataset_name is None:
                raise ValueError(
                    "dataset_name must be provided when full_length_input=True"
                )
            mutated_region_list = get_mutated_region(dataset_name)
            if mutated_region_list is None:
                raise ValueError(
                    f"Cannot determine mutated region for dataset '{dataset_name}'. "
                    f"Cannot use full_length_input=True."
                )
            if (
                not isinstance(mutated_region_list, (list, tuple))
                or len(mutated_region_list) != 2
            ):
                raise ValueError(
                    f"get_mutated_region('{dataset_name}') returned invalid format: {mutated_region_list}"
                )
            start_idx, end_idx = mutated_region_list[0], mutated_region_list[1]
            self.mutated_region = (start_idx, end_idx)

            # Load and tokenize WT sequence for full-length expansion
            wt_seq = get_wt_seq(dataset_name)
            device = (
                self.model.device
                if hasattr(self.model, "device")
                else torch.device("cuda" if torch.cuda.is_available() else "cpu")
            )
            wt_tokens_batched = esm_tokenize_seqs([wt_seq], device=device)
            # Remove batch dimension: [1, L+2] -> [L+2]
            self.wt_tokens = wt_tokens_batched[0]
            logger.info(
                f"Full-length input enabled: mutated region {self.mutated_region}, "
                f"WT sequence length: {len(wt_seq)}, WT tokens length: {len(self.wt_tokens)}"
            )

        # Optional global structure conditioning
        self.structure_tokens = None
        self.structure_len = None
        self._structure_cif_path = structure_cif_path
        if self._structure_cif_path is not None:
            device = (
                self.model.device
                if hasattr(self.model, "device")
                else torch.device("cuda" if torch.cuda.is_available() else "cpu")
            )
            coords37 = load_cif_backbone_to_atom37(
                self._structure_cif_path, device=device
            )
            tokens_struct = self.model.encode(ESMProtein(coordinates=coords37))
            # Cache the discrete structure tokens track (shape: [L])
            self.structure_tokens = tokens_struct.structure  # type: ignore[attr-defined]
            self.structure_len = int(len(tokens_struct))
            logger.info(
                f"Conditioned on structure, length: {self.structure_len} (CIF: {self._structure_cif_path})"
            )

    def forward(self, sequence_tokens: torch.Tensor):
        # Autocast to bf16 on CUDA (ESM3 open weights)
        device_type = (
            self.device.type if hasattr(self, "device") else sequence_tokens.device.type
        )
        use_amp = device_type == "cuda"
        autocast_kwargs = {
            "enabled": use_amp,
            "device_type": device_type,
            "dtype": torch.bfloat16,
        }
        with torch.autocast(**autocast_kwargs):
            if self.structure_tokens is None:
                outputs = self.model(sequence_tokens=sequence_tokens)
            else:
                # Enforce strict length equality with cached structure tokens
                B, L = sequence_tokens.shape
                if self.structure_len is None:
                    raise RuntimeError("structure_len not initialized")
                if L != self.structure_len:
                    raise ValueError(
                        f"Sequence length ({L}) does not match structure length ({self.structure_len})."
                    )
                # Repeat structure tokens across the batch
                struct_tok = self.structure_tokens.to(device=sequence_tokens.device)
                structure_tokens_b = struct_tok.unsqueeze(0).repeat(B, 1)
                outputs = self.model(
                    sequence_tokens=sequence_tokens, structure_tokens=structure_tokens_b
                )
        # Expect outputs.sequence_logits [B, L, V]
        return {"sequence_logits": outputs.sequence_logits}

    def _create_masks(self, sequence_tokens: torch.Tensor) -> dict:
        wt_tokens = self.wt_tokens if self.full_length_input else None
        mutated_region = self.mutated_region if self.full_length_input else None
        return create_sft_mlm_masks(
            sequence_tokens,
            full_length_input=bool(self.full_length_input),
            mutated_region=mutated_region,
            wt_tokens=wt_tokens,
        )

    def training_step(self, batch, batch_idx: int):
        # batch is (x, y); y is fitness, unused for MLM
        x, _ = batch
        sequence_tokens = x

        mask_data = self._create_masks(sequence_tokens)
        masked_tokens = mask_data["masked_tokens"]
        labels = mask_data["labels"]

        outputs = self.forward(masked_tokens)
        seq_logits = outputs["sequence_logits"]

        loss = self.criterion(seq_logits.transpose(1, 2), labels)

        # Metrics: accuracy on masked positions and perplexity
        pred_tokens = seq_logits.argmax(dim=2)
        mask_positions = masked_tokens == SEQUENCE_MASK_TOKEN
        num_masked = mask_positions.sum().clamp_min(1)
        correct = (pred_tokens == labels) & mask_positions
        accuracy = correct.float().sum() / num_masked.float()
        perplexity = torch.exp(loss.detach())

        self.log(
            "train/loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            batch_size=sequence_tokens.size(0),
        )
        self.log(
            "train/acc",
            accuracy,
            on_step=True,
            on_epoch=True,
            prog_bar=False,
            batch_size=sequence_tokens.size(0),
        )
        self.log(
            "train/ppl",
            perplexity,
            on_step=True,
            on_epoch=True,
            prog_bar=False,
            batch_size=sequence_tokens.size(0),
        )
        return loss

    def validation_step(self, batch, batch_idx: int, dataloader_idx: int = 0):
        x, _ = batch
        sequence_tokens = x

        mask_data = self._create_masks(sequence_tokens)
        masked_tokens = mask_data["masked_tokens"]
        labels = mask_data["labels"]

        outputs = self.forward(masked_tokens)
        seq_logits = outputs["sequence_logits"]
        loss = self.criterion(seq_logits.transpose(1, 2), labels)

        # Metrics: accuracy on masked positions and perplexity
        pred_tokens = seq_logits.argmax(dim=2)
        mask_positions = masked_tokens == SEQUENCE_MASK_TOKEN
        num_masked = mask_positions.sum().clamp_min(1)
        correct = (pred_tokens == labels) & mask_positions
        accuracy = correct.float().sum() / num_masked.float()
        perplexity = torch.exp(loss.detach())

        # Log to val or holdout depending on loader index
        tag = "val" if dataloader_idx == 0 else "holdout"
        self.log(
            f"test/{tag}_loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=sequence_tokens.size(0),
            add_dataloader_idx=False,
        )
        self.log(
            f"test/{tag}_acc",
            accuracy,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=sequence_tokens.size(0),
            add_dataloader_idx=False,
        )
        self.log(
            f"test/{tag}_ppl",
            perplexity,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=sequence_tokens.size(0),
            add_dataloader_idx=False,
        )
        return loss

    def on_fit_end(self):
        # Persist LoRA adapters if available
        try:
            if self.lora_cfg.get("enabled", False):
                save_fn = getattr(self.model, "save_pretrained", None)
                if callable(save_fn):
                    out_dir = self.trainer.default_root_dir if self.trainer else "."
                    import os

                    path = os.path.join(out_dir, "lora_adapter")
                    os.makedirs(path, exist_ok=True)
                    save_fn(str(path))
        except Exception:
            pass

    def configure_optimizers(self):
        return configure_optimizers_with_warmup_cosine(
            self,
            learning_rate=self.learning_rate,
            weight_decay=self.weight_decay,
            warmup_ratio=self.warmup_ratio,
        )


def parse_args():
    parser = argparse.ArgumentParser(description="Train ESM3 SFT on fitness data")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--max_epochs", type=int, default=None)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--accumulate_grad_batches", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg["data"]
    split_cfg = cfg["splits"]
    model_cfg = cfg["model"]
    trainer_cfg = cfg.get("trainer", {})

    # Apply CLI overrides
    if args.learning_rate is not None:
        model_cfg["learning_rate"] = args.learning_rate
    if args.weight_decay is not None:
        model_cfg["weight_decay"] = args.weight_decay
    if args.batch_size is not None:
        trainer_cfg["batch_size"] = args.batch_size
    if args.max_epochs is not None:
        trainer_cfg["max_epochs"] = args.max_epochs
    if args.max_steps is not None:
        trainer_cfg["max_steps"] = args.max_steps
    if args.accumulate_grad_batches is not None:
        trainer_cfg["accumulate_grad_batches"] = args.accumulate_grad_batches

    # Seed
    pl.seed_everything(int(cfg.get("seed", 42)))

    # Construct run name and output directory
    base_run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    if model_cfg.get("lora", {}).get("enabled", False):
        base_run_name += "_lora"

    # Append holdout settings if holdout is enabled
    if bool(split_cfg.get("holdout", True)):
        ho_pct = split_cfg.get("percentile", [0.0, 1.0])
        if isinstance(ho_pct, (list, tuple)) and len(ho_pct) == 2:
            ho_low, ho_high = float(ho_pct[0]), float(ho_pct[1])
        else:
            # Fallback: treat scalar as [0, scalar]
            ho_low, ho_high = 0.0, float(ho_pct)
        ho_low = max(0.0, min(1.0, ho_low))
        ho_high = max(0.0, min(1.0, ho_high))
        if ho_high < ho_low:
            ho_low, ho_high = ho_high, ho_low
        min_md = int(split_cfg.get("min_mutant_dist", 0))
        base_run_name += f"_holdout_{ho_low:.3f}-{ho_high:.3f}"
        if min_md > 0:
            base_run_name += f"_md{min_md}"

    # Append SFT percentile range if available
    sft_thr = split_cfg.get("sft_threshold", None)
    if sft_thr is not None:
        # Normalize to (low, high) with backward-compat for scalar
        if isinstance(sft_thr, (list, tuple)) and len(sft_thr) == 2:
            low_p, high_p = float(sft_thr[0]), float(sft_thr[1])
        else:
            low_p, high_p = float(sft_thr), 1.0
        # Clamp and order
        low_p = max(0.0, min(1.0, low_p))
        high_p = max(0.0, min(1.0, high_p))
        if high_p < low_p:
            low_p, high_p = high_p, low_p
        base_run_name += f"_sftp_{low_p:.2f}-{high_p:.2f}"

    if cfg.get("run_name"):
        run_name = f"{base_run_name}_{cfg['run_name']}"  # add config suffix
    else:
        run_name = base_run_name  # use timestamp only

    output_dir = Path(trainer_cfg.get("output_dir", "outputs/fitness_sft")) / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Output directory: {str(output_dir)}")

    # DataModule with holdout-by-difficulty and SFT policy
    dm = FitnessDataModule(
        dataset_name=data_cfg["name"],
        processed_path=data_cfg["processed_path"],
        batch_size=int(trainer_cfg.get("batch_size", 64)),
        holdout_val_max_samples=split_cfg.get("holdout_val_max_samples"),
        holdout_cfg=HoldoutConfig(
            enabled=bool(split_cfg.get("holdout", True)),
            percentile=tuple(split_cfg.get("percentile", (0.0, 1.0))),
            min_mutant_dist=int(split_cfg.get("min_mutant_dist", 0)),
            top_quantile=float(split_cfg.get("top_quantile", 0.99)),
        ),
        split_policy=SplitPolicy(
            task="sft",
            train_frac=float(split_cfg.get("train_frac", 0.9)),
            val_frac=float(split_cfg.get("val_frac", 0.1)),
            sft_threshold=split_cfg.get("sft_threshold", None),
        ),
        overwrite_cache=bool(data_cfg.get("overwrite_cache", False)),
        tokenizer=data_cfg.get("tokenizer", "esm3"),
    )

    # Materialize splits so we can choose the correct monitor metric.
    # This is idempotent (FitnessDataModule guards repeated setup).
    dm.prepare_data()
    dm.setup()

    monitor_metric = "test/val_loss"
    if bool(split_cfg.get("holdout", True)) and dm.holdout_set is not None:
        try:
            if len(dm.holdout_set) > 0:
                monitor_metric = "test/holdout_loss"
        except TypeError:
            # If holdout_set doesn't implement __len__ for some reason, fall back to val.
            monitor_metric = "test/val_loss"

    logger.info(f"Checkpoint/EarlyStopping monitor metric: {monitor_metric}")

    # Initialize model
    lora_cfg = model_cfg.get("lora", {"enabled": False})
    full_length_input = bool(model_cfg.get("full_length_input", False))
    model = ESM3SequenceSFTModule(
        learning_rate=float(model_cfg.get("learning_rate", 1e-4)),
        weight_decay=float(model_cfg.get("weight_decay", 0.0)),
        warmup_ratio=float(model_cfg.get("warmup_ratio", 0.1)),
        lora_cfg=lora_cfg,
        structure_cif_path=model_cfg.get("structure_cif_path"),
        full_length_input=full_length_input,
        dataset_name=data_cfg["name"] if full_length_input else None,
    )

    # Callbacks
    callbacks = []

    checkpoint_callback = ModelCheckpoint(
        dirpath=output_dir / "checkpoints",
        save_last=True,
        save_top_k=int(cfg.get("save_top_k", 1)),
        every_n_epochs=int(cfg.get("save_every_n_epochs", 1)),
        monitor=monitor_metric,
        mode="min",
    )
    callbacks.append(checkpoint_callback)

    early_stop_callback = EarlyStopping(
        monitor=monitor_metric,
        patience=int(cfg.get("patience", 20)),
        mode="min",
        min_delta=1e-3,
        check_on_train_epoch_end=False,
    )
    callbacks.append(early_stop_callback)

    lr_monitor = LearningRateMonitor(logging_interval="step")
    callbacks.append(lr_monitor)

    if model_cfg.get("lora", {}).get("enabled", False) and model_cfg.get(
        "lora", {}
    ).get("save_adapter_every_val", True):
        callbacks.append(SaveLoraAdapters(out_dir=output_dir / "lora_adapters"))

    # Logger (optional Wandb)
    run_id = wandb.util.generate_id()
    if cfg.get("wandb", False) or trainer_cfg.get("wandb_project"):
        wandb_logger = WandbLogger(
            project=trainer_cfg.get(
                "wandb_project", cfg.get("wandb_project", "pdg_fitness")
            ),
            entity=trainer_cfg.get("wandb_entity", cfg.get("wandb_entity")),
            name=run_name,
            save_dir=str(output_dir),
            resume="never",
            id=run_id,
            reinit=True,
        )
        wandb_logger.log_hyperparams(cfg)
    else:
        wandb_logger = None

    # Trainer
    trainer = pl.Trainer(
        max_epochs=int(trainer_cfg.get("max_epochs", 20)),
        max_steps=int(trainer_cfg.get("max_steps", -1)),
        min_steps=int(trainer_cfg.get("min_steps", 0)),
        accelerator=trainer_cfg.get("accelerator", "auto"),
        devices=trainer_cfg.get("devices", None),
        precision=trainer_cfg.get("precision", None),
        logger=wandb_logger,
        callbacks=callbacks,
        gradient_clip_val=float(trainer_cfg.get("gradient_clip_val", 0.0)),
        accumulate_grad_batches=int(trainer_cfg.get("accumulate_grad_batches", 1)),
        fast_dev_run=bool(cfg.get("debug", False)),
        log_every_n_steps=int(trainer_cfg.get("log_every_n_steps", 5)),
    )

    logger.info(
        f"Starting ESM3 fitness SFT training with seed {int(cfg.get('seed', 42))}"
    )
    logger.info(f"Run name: {run_name}")
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

    # Fit and validate
    if cfg.get("resume_ckpt_path"):
        trainer.fit(model, dm, ckpt_path=cfg["resume_ckpt_path"])
    else:
        trainer.fit(model, dm)

    best_model_path = checkpoint_callback.best_model_path
    best_model_score = checkpoint_callback.best_model_score
    logger.info(f"Best model path: {best_model_path}")
    logger.info(f"Best model score: {best_model_score}")

    if wandb_logger is not None:
        try:
            wandb_logger.finalize("success")
            wandb.finish()
        except Exception:
            pass


if __name__ == "__main__":
    main()
