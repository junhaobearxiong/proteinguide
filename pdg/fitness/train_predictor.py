from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import yaml
import pytorch_lightning as pl
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    LearningRateMonitor,
)
from loguru import logger
import wandb
import torch

from pdg.fitness.datamodule import FitnessDataModule, HoldoutConfig, SplitPolicy
from pdg.fitness.models import PredictorRegressor


def main():
    parser = argparse.ArgumentParser(description="Train a fitness predictor.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    pl.seed_everything(int(cfg.get("seed", 42)))

    data_cfg = cfg["data"]
    split_cfg = cfg["splits"]
    model_cfg = cfg["model"]
    trainer_cfg = cfg.get("trainer", {})
    training_cfg = cfg["training"]

    # --- Run Name and Output Dir ---
    base_run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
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

    run_name_parts = [
        "predictor",
        data_cfg["name"],
        model_cfg.get("predictor_type", "mlp"),
    ]
    if training_cfg.get("noisy_input", False):
        run_name_parts.append("noisy")
    else:
        run_name_parts.append("clean")

    variance_pred_type = model_cfg.get("variance_prediction_type", "mean_only")
    run_name_parts.append(variance_pred_type)

    base_run_name = f"{base_run_name}_{'_'.join(run_name_parts)}"
    if cfg.get("run_name"):
        run_name = f"{base_run_name}_{cfg['run_name']}"
    else:
        run_name = base_run_name

    output_dir = Path(trainer_cfg.get("output_dir", "outputs/predictors")) / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Output directory: {str(output_dir)}")

    # --- DataModule ---
    dm = FitnessDataModule(
        dataset_name=data_cfg["name"],
        processed_path=data_cfg["processed_path"],
        batch_size=trainer_cfg.get("batch_size", 128),
        holdout_cfg=HoldoutConfig(
            enabled=split_cfg.get("holdout", True),
            percentile=tuple(split_cfg["percentile"]),
            min_mutant_dist=split_cfg.get("min_mutant_dist", 0),
            top_quantile=split_cfg.get("top_quantile", 0.99),
        ),
        split_policy=SplitPolicy(
            task="classifier",
            train_frac=split_cfg.get("train_frac", 0.9),
            val_frac=split_cfg.get("val_frac", 0.1),
        ),
        overwrite_cache=data_cfg.get("overwrite_cache", False),
        tokenizer=data_cfg.get("tokenizer", "default"),
        holdout_val_max_samples=split_cfg.get("holdout_val_max_samples"),
        train_max_samples=split_cfg.get("train_max_samples"),
        seed=int(cfg.get("seed", 42)),
    )
    dm.prepare_data()
    dm.setup()

    # --- Full Batch Gradient Option ---
    if trainer_cfg.get("full_batch_gradient", False):
        train_size = len(dm.train_set)
        dm.batch_size = train_size
        logger.info(f"Full batch gradient enabled: batch_size set to {train_size}")

    # --- Sigma Noised Calculation ---
    sigma_noised = None
    if model_cfg.get("variance_prediction_type") == "homo_var":
        train_targets = dm.train_set.tensors[1]
        sigma_noised = train_targets.std().item()
        logger.info(f"Computed sigma_noised for homo_var: {sigma_noised:.4f}")
        # Log sigma_noised to config for reproducibility
        cfg["model"]["sigma_noised"] = sigma_noised
        logger.info(f"sigma_noised: {sigma_noised:.4f}")

    # --- Ensemble Training Loop ---
    ensemble_size = training_cfg.get("ensemble_size", 1)

    for i in range(ensemble_size):
        # --- Model ---
        predictor_type = model_cfg.get("predictor_type", "conv")
        variance_pred_type = model_cfg.get("variance_prediction_type", "mean_only")

        # Build predictor_cfg to let PredictorRegressor construct internally
        predictor_cfg = {"predictor_type": predictor_type}

        if predictor_type == "conv":
            conv_kwargs = dict(model_cfg.get("conv1d", {}))
            if "num_classes" in model_cfg and "n_tokens" not in conv_kwargs:
                conv_kwargs["n_tokens"] = int(model_cfg["num_classes"])
            predictor_cfg["conv1d"] = conv_kwargs
        elif predictor_type == "mlp":
            mlp_kwargs = dict(model_cfg.get("mlp", {}))
            if "input_dim" in model_cfg and "input_dim" not in mlp_kwargs:
                mlp_kwargs["input_dim"] = int(model_cfg["input_dim"])
            if "num_classes" in model_cfg and "num_classes" not in mlp_kwargs:
                mlp_kwargs["num_classes"] = int(model_cfg["num_classes"])
            predictor_cfg["mlp"] = mlp_kwargs
        elif predictor_type == "potts":
            potts_kwargs = dict(model_cfg.get("potts", {}))
            if "L" in model_cfg and "L" not in potts_kwargs:
                potts_kwargs["L"] = int(model_cfg["L"])
            elif "sequence_length" in model_cfg and "L" not in potts_kwargs:
                potts_kwargs["L"] = int(model_cfg["sequence_length"])
            if "num_classes" in model_cfg and "A" not in potts_kwargs:
                potts_kwargs["A"] = int(model_cfg["num_classes"])
            elif "n_tokens" in model_cfg and "A" not in potts_kwargs:
                potts_kwargs["A"] = int(model_cfg["n_tokens"])
            predictor_cfg["potts"] = potts_kwargs
        else:
            raise ValueError(f"Unknown predictor_type: {predictor_type}")

        # Include variance-related args in predictor_cfg so submodule gets them
        predictor_cfg["variance_prediction_type"] = variance_pred_type
        if sigma_noised is not None:
            predictor_cfg["sigma_noised"] = sigma_noised

        model = PredictorRegressor(
            predictor_cfg=predictor_cfg,
            optimizer_cfg=training_cfg.get("optimizer", {"lr": 1e-3}),
            noisy_input=training_cfg.get("noisy_input", False),
            tokenizer=data_cfg.get("tokenizer", "default"),
        )

        # --- Logger (Wandb) ---
        wandb_logger = WandbLogger(
            project=trainer_cfg.get("wandb_project", "pdg_fitness"),
            name=f"{run_name}_member_{i}",
            save_dir=str(output_dir),
            resume="never",
            reinit=True,
            group=run_name,
            settings=wandb.Settings(console="wrap"),
        )
        # Force initialization so console capture starts before logger.info
        _ = wandb_logger.experiment
        if i == 0:
            wandb_logger.log_hyperparams(cfg)

        # --- Callbacks ---
        member_ckpt_dir = output_dir / "checkpoints" / f"member_{i}"
        checkpoint_cb = ModelCheckpoint(
            dirpath=str(member_ckpt_dir),
            save_last=True,
            save_top_k=int(trainer_cfg.get("save_top_k", 1)),
            every_n_epochs=int(trainer_cfg.get("save_every_n_epochs", 1)),
            monitor=trainer_cfg.get("monitor", None),
            mode=trainer_cfg.get("monitor_mode", "min"),
        )
        callbacks = [checkpoint_cb]
        if bool(trainer_cfg.get("early_stopping", True)):
            early_stop_cb = EarlyStopping(
                monitor=trainer_cfg.get("monitor", "test/val_loss"),
                patience=trainer_cfg.get("patience", 10),
                mode=trainer_cfg.get("monitor_mode", "min"),
                min_delta=1e-3,
                check_on_train_epoch_end=False,
            )
            callbacks.append(early_stop_cb)
        lr_monitor = LearningRateMonitor(logging_interval="step")
        callbacks.append(lr_monitor)
        # --- Trainer ---
        trainer = pl.Trainer(
            max_epochs=trainer_cfg.get("max_epochs", 100),
            max_steps=trainer_cfg.get("max_steps", -1),
            min_steps=trainer_cfg.get("min_steps", 0),
            accelerator=trainer_cfg.get("accelerator", "auto"),
            devices=trainer_cfg.get("devices", None),
            precision=trainer_cfg.get("precision", None),
            logger=wandb_logger,
            callbacks=callbacks,
            gradient_clip_val=float(trainer_cfg.get("gradient_clip_val", 0.0)),
            accumulate_grad_batches=int(trainer_cfg.get("accumulate_grad_batches", 1)),
            fast_dev_run=bool(cfg.get("debug", False)),
            log_every_n_steps=trainer_cfg.get("log_every_n_steps", 10),
        )

        logger.info(
            f"Starting predictor training with seed {int(cfg.get('seed', 42)),}"
        )
        logger.info(f"Ensemble member: {i+1}/{ensemble_size}")
        logger.info(f"Run name: {run_name}")
        logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

        if cfg.get("resume_ckpt_path"):
            if cfg.get("resume_weights_only", False):
                # Load only model weights, reset training state
                logger.info(
                    f"Loading weights only from checkpoint: {cfg['resume_ckpt_path']}"
                )
                ckpt = torch.load(
                    cfg["resume_ckpt_path"], map_location="cpu", weights_only=False
                )
                state_dict = ckpt.get("state_dict", {})

                # Extract only predictor weights (keys starting with "predictor.")
                predictor_state = {
                    k.replace("predictor.", ""): v
                    for k, v in state_dict.items()
                    if k.startswith("predictor.")
                }

                # Load into the predictor module
                missing_keys, unexpected_keys = model.predictor.load_state_dict(
                    predictor_state, strict=False
                )
                if missing_keys:
                    logger.warning(f"Missing keys when loading weights: {missing_keys}")
                if unexpected_keys:
                    logger.warning(
                        f"Unexpected keys when loading weights: {unexpected_keys}"
                    )

                logger.info(
                    f"Training from scratch with loaded weights from checkpoint:"
                    f" {cfg['resume_ckpt_path']} (optimizer/epoch state reset)"
                )
                trainer.fit(model, dm)
            else:
                # Full resume (current behavior)
                logger.info(f"Resuming from checkpoint: {cfg['resume_ckpt_path']}")
                trainer.fit(model, dm, ckpt_path=cfg["resume_ckpt_path"])
        else:
            logger.info("Training from scratch")
            trainer.fit(model, dm)

        best_model_path = checkpoint_cb.best_model_path
        best_model_score = checkpoint_cb.best_model_score
        logger.info(f"Best model path: {best_model_path}")
        logger.info(f"Best model score: {best_model_score}")

        # Finalize the wandb run for this member
        try:
            wandb_logger.finalize("success")
            wandb.finish()
        except Exception:
            pass


if __name__ == "__main__":
    main()
