"""
Backbones and Lightning modules for protein fitness prediction.

Includes:
- Conv1dBackbone mirroring the GGS BaseCNN pattern (configurable)
- PooledMLPBackbone (placeholder to be implemented next)
"""

from __future__ import annotations

import math
from typing import Optional, Any, Dict, Iterable
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from torchmetrics import SpearmanCorrCoef, MeanAbsoluteError, MeanSquaredError, Accuracy

from pdg.fitness.model_utils import (
    mask_x1_to_xt,
    configure_optimizers_with_warmup_cosine,
)
from esm.utils.constants.esm3 import (
    SEQUENCE_MASK_TOKEN,
    SEQUENCE_BOS_TOKEN,
    SEQUENCE_EOS_TOKEN,
    SEQUENCE_PAD_TOKEN,
)
from potts import Potts


class LengthMaxPool1D(nn.Module):
    """Global max pooling over sequence length with optional linear projection.

    This mirrors the pooling shape used in GGS' BaseCNN: conv → (optional linear) → max pool.
    """

    def __init__(
        self, in_dim: int, out_dim: int, linear: bool = True, activation: str = "relu"
    ):
        super().__init__()
        self.linear = linear
        if self.linear:
            self.layer = nn.Linear(in_dim, out_dim)

        if activation == "swish":
            self.act_fn = lambda x: x * torch.sigmoid(100.0 * x)
        elif activation == "softplus":
            self.act_fn = nn.Softplus()
        elif activation == "sigmoid":
            self.act_fn = nn.Sigmoid()
        elif activation == "leakyrelu":
            self.act_fn = nn.LeakyReLU()
        elif activation == "relu":
            self.act_fn = lambda x: F.relu(x)
        else:
            raise NotImplementedError(f"Unsupported activation: {activation}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.linear:
            x = self.act_fn(self.layer(x))
        # x: (B, L, C) → max over L
        x = torch.max(x, dim=1)[0]
        return x


class Conv1dPredictor(nn.Module):
    """Compact Conv1d stack with global pooling → MLP → scalar fitness.

    Inputs are integer token sequences of shape (B, L). If `make_one_hot=True`, they are
    one-hot encoded to (B, L, n_tokens) internally (as in GGS BaseCNN), then permuted
    to (B, C, L) for Conv1d.
    """

    def __init__(
        self,
        n_tokens: int = 20,
        kernel_size: int = 5,
        input_size: int = 256,
        dropout: float = 0.0,
        activation: str = "relu",
        linear: bool = True,
        variance_prediction_type: str = "mean_only",  # "mean_only", "hetero_var", "homo_var"
        sigma_noised: Optional[float] = None,
    ) -> None:
        super().__init__()
        self.n_tokens = n_tokens
        self.input_size = input_size
        self.variance_prediction_type = variance_prediction_type

        if self.variance_prediction_type == "homo_var":
            if sigma_noised is None:
                raise ValueError(
                    "sigma_noised must be provided for homo_var prediction."
                )
            self.sigma_noised = sigma_noised
            self.log_sigma_unnoised = torch.nn.Parameter(
                torch.log(torch.tensor(sigma_noised))
            )

        # Encoder: project tokens into channels via a 1D conv
        self.encoder = nn.Conv1d(
            n_tokens, input_size, kernel_size=kernel_size, padding=kernel_size // 2
        )
        self.dropout = nn.Dropout(dropout)
        # Pooling + head: LengthMaxPool1D to 2x hidden, then linear to scalar
        self.embedding = LengthMaxPool1D(
            in_dim=input_size,
            out_dim=input_size * 2,
            linear=linear,
            activation=activation,
        )
        output_dim = 2 if self.variance_prediction_type == "hetero_var" else 1
        self.decoder = nn.Linear(input_size * 2, output_dim)

    def get_sigma_t(self, t: torch.tensor) -> torch.tensor:
        """
        Return sigma(t) as a linear interpolation between the
        noised sigma at t=0 and the unnoised sigma at t=1.
        """
        if self.variance_prediction_type != "homo_var":
            raise NotImplementedError("get_sigma_t is only for homo_var prediction.")
        sigma_unnoised = torch.exp(self.log_sigma_unnoised)
        return t * sigma_unnoised + (1 - t) * self.sigma_noised

    def forward(
        self, x: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # x: (B, L) integers or (B, L, n_tokens) one-hot
        if x.dim() == 2:
            x = F.one_hot(x.long(), num_classes=self.n_tokens)
        x = x.permute(0, 2, 1).float()  # (B, C, L)
        x = self.encoder(x).permute(0, 2, 1)  # (B, L, C)
        x = self.dropout(x)
        x = self.embedding(x)  # (B, 2*hidden)
        out = self.decoder(x)
        if self.variance_prediction_type == "hetero_var":
            mu, log_var = out.chunk(2, dim=-1)
            return mu.squeeze(-1), log_var.squeeze(-1)
        return out.squeeze(1)  # (B,)


class MLPPredictor(nn.Module):
    def __init__(
        self,
        input_dim: int = 2380,
        hidden_dim: int = 400,
        dropout_rate: float = 0.1,
        num_classes: int = 20,
        num_layers: int = 2,
        variance_prediction_type: str = "mean_only",  # "mean_only", "hetero_var", "homo_var"
        sigma_noised: float = 1.0,
        include_classification_logit: bool = False,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.variance_prediction_type = variance_prediction_type
        self.include_classification_logit = include_classification_logit

        if self.variance_prediction_type == "homo_var":
            self.sigma_noised = sigma_noised
            self.log_sigma_unnoised = torch.nn.Parameter(
                torch.log(torch.tensor(sigma_noised))
            )

        layers = []
        current_dim = input_dim
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            current_dim = hidden_dim
        self.layers = nn.Sequential(*layers)

        output_dim = 2 if self.variance_prediction_type == "hetero_var" else 1
        if self.include_classification_logit:
            output_dim += 1
        self.output_layer = nn.Linear(current_dim, output_dim)

    def get_sigma_t(self, t: torch.tensor) -> torch.tensor:
        """
        Return sigma(t) as a linear interpolation between the
        noised sigma at t=0 and the unnoised sigma at t=1.
        """
        if self.variance_prediction_type != "homo_var":
            raise NotImplementedError("get_sigma_t is only for homo_var prediction.")
        sigma_unnoised = torch.exp(self.log_sigma_unnoised)
        return t * sigma_unnoised + (1 - t) * self.sigma_noised

    def forward(
        self, x: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # x: (B, L) integers or (B, L, n_tokens) one-hot
        if x.dim() == 2:
            x = F.one_hot(x.long(), num_classes=self.num_classes)
        x = x.view(x.size(0), -1).float()
        x = self.layers(x)
        out = self.output_layer(x)

        if self.variance_prediction_type == "hetero_var":
            if self.include_classification_logit:
                mu, log_var, clf_logit = out.chunk(3, dim=-1)
                return mu.squeeze(-1), log_var.squeeze(-1), clf_logit.squeeze(-1)
            else:
                mu, log_var = out.chunk(2, dim=-1)
                return mu.squeeze(-1), log_var.squeeze(-1)
        elif self.include_classification_logit:
            reg_out, clf_logit = out.chunk(2, dim=-1)
            return reg_out.squeeze(-1), clf_logit.squeeze(-1)
        return out.squeeze(1)


class PottsPredictor(nn.Module):
    """Potts model predictor for fitness prediction.

    Uses a Potts model with single-site (h) and pairwise (W) terms, plus an offset.
    Supports only mean prediction (not variance prediction).
    """

    def __init__(
        self,
        L: int,
        A: int,
        variance_prediction_type: str = "mean_only",
    ):
        super().__init__()
        self.L = L
        self.A = A
        self.variance_prediction_type = variance_prediction_type

        if variance_prediction_type != "mean_only":
            raise ValueError(
                f"PottsPredictor only supports variance_prediction_type='mean_only', "
                f"got '{variance_prediction_type}'"
            )

        self.potts = Potts(L, A)
        self.offset = nn.Parameter(torch.tensor(0.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L) integers or (B, L, A) one-hot
        B = x.shape[0]

        if x.dim() == 2:
            # Convert integer tokens to one-hot
            x = F.one_hot(x.long(), num_classes=self.A).float()

        # Potts forward expects (B, L, A) shape (it will flatten internally)
        # Ensure shape is (B, L, A)
        if x.shape[1] == self.L * self.A:
            # Already flattened, reshape to (B, L, A)
            x = x.reshape(B, self.L, self.A)

        # Compute logit: potts energy + offset
        logit = self.potts(x) + self.offset

        return logit


class PredictorRegressor(pl.LightningModule):
    """Lightning module for clean/noisy predictor trained on x_t (masked) or x_1 (clean)."""

    def __init__(
        self,
        predictor_cfg: Dict[str, Any],
        optimizer_cfg: Optional[Dict[str, Any]] = None,
        noisy_input: bool = False,
        tokenizer: str = "default",
    ) -> None:
        super().__init__()
        # Save full hyperparameters; contains only simple dicts/values
        self.save_hyperparameters()
        self.predictor = self._build_predictor(predictor_cfg)
        self.variance_prediction_type = getattr(
            self.predictor, "variance_prediction_type", "mean_only"
        )
        self.noisy_input = noisy_input
        self.tokenizer = tokenizer

        if self.variance_prediction_type in ["hetero_var", "homo_var"]:
            self.criterion = nn.GaussianNLLLoss()
        else:
            self.criterion = nn.MSELoss()

        # Separate metrics per stage/dataloader index
        self.train_sr = SpearmanCorrCoef()
        self.train_mae = MeanAbsoluteError()
        self.train_mse = MeanSquaredError()
        self.val_sr = SpearmanCorrCoef()
        self.val_mae = MeanAbsoluteError()
        self.val_mse = MeanSquaredError()
        self.holdout_sr = SpearmanCorrCoef()
        self.holdout_mae = MeanAbsoluteError()
        self.holdout_mse = MeanSquaredError()
        self.optimizer_cfg = optimizer_cfg or {"lr": 1e-3}

        # Define the mask_x1_to_xt function based on the tokenizer
        if self.tokenizer == "esm3":
            self._mask_x1_to_xt = partial(
                mask_x1_to_xt,
                mask_idx=SEQUENCE_MASK_TOKEN,
                special_token_ids=[
                    SEQUENCE_BOS_TOKEN,
                    SEQUENCE_EOS_TOKEN,
                    SEQUENCE_PAD_TOKEN,
                ],
            )
        elif self.tokenizer == "default":
            # Select mask_idx consistent with predictor class space
            if hasattr(self.predictor, "num_classes"):
                mask_idx = int(self.predictor.num_classes) - 1
            elif hasattr(self.predictor, "n_tokens"):
                mask_idx = int(self.predictor.n_tokens) - 1
            elif hasattr(self.predictor, "A"):
                mask_idx = int(self.predictor.A) - 1
            else:
                mask_idx = 20
            self._mask_x1_to_xt = partial(
                mask_x1_to_xt, mask_idx=mask_idx, special_token_ids=[]
            )
        else:
            raise ValueError(f"Unknown tokenizer: {self.tokenizer}")

    def forward(
        self, x: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        return self.predictor(x)

    def _shared_step(
        self, batch: Any, batch_idx: int, include_var_for_logging: bool = False
    ):
        x, y = batch
        t = None
        if self.noisy_input:
            t = torch.rand(x.shape[0], device=x.device)
            x = self._mask_x1_to_xt(x, t)

        preds = self(x)

        if self.variance_prediction_type == "hetero_var":
            mu, log_var = preds
            var = torch.exp(log_var)
            loss = self.criterion(mu, y, var)
            if include_var_for_logging:
                return mu, loss, var
            return mu, loss
        elif self.variance_prediction_type == "homo_var":
            mu = preds
            if self.noisy_input:
                sigma = self.predictor.get_sigma_t(t)
            else:
                sigma = torch.exp(self.predictor.log_sigma_unnoised)
            var = sigma.pow(2).expand_as(mu)
            loss = self.criterion(mu, y, var)
            return mu, loss
        else:  # "mean_only"
            loss = self.criterion(preds, y)
            return preds, loss

    def training_step(self, batch: Any, batch_idx: int):
        preds, loss = self._shared_step(batch, batch_idx)
        self.log("train/loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.train_sr.update(preds, batch[1])
        self.train_mae.update(preds, batch[1])
        self.train_mse.update(preds, batch[1])
        self.log(
            "train/spearmanr",
            self.train_sr,
            on_step=False,
            on_epoch=True,
            prog_bar=False,
        )
        self.log(
            "train/mae", self.train_mae, on_step=False, on_epoch=True, prog_bar=False
        )
        self.log(
            "train/mse", self.train_mse, on_step=False, on_epoch=True, prog_bar=False
        )
        return loss

    def validation_step(self, batch: Any, batch_idx: int, dataloader_idx: int = 0):
        if self.variance_prediction_type == "hetero_var":
            preds, loss, var = self._shared_step(
                batch, batch_idx, include_var_for_logging=True
            )
            avg_var = var.mean()
        else:
            preds, loss = self._shared_step(batch, batch_idx)
            avg_var = None
        tag = "val" if dataloader_idx == 0 else "holdout"
        if dataloader_idx == 0:
            self.val_sr.update(preds, batch[1])
            self.val_mae.update(preds, batch[1])
            self.val_mse.update(preds, batch[1])
            sr_metric = self.val_sr
            mae_metric = self.val_mae
            mse_metric = self.val_mse
        else:
            self.holdout_sr.update(preds, batch[1])
            self.holdout_mae.update(preds, batch[1])
            self.holdout_mse.update(preds, batch[1])
            sr_metric = self.holdout_sr
            mae_metric = self.holdout_mae
            mse_metric = self.holdout_mse
        self.log(
            f"test/{tag}_loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            add_dataloader_idx=False,
        )
        self.log(
            f"test/{tag}_spearmanr",
            sr_metric,
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            add_dataloader_idx=False,
        )
        self.log(
            f"test/{tag}_mae",
            mae_metric,
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            add_dataloader_idx=False,
        )
        self.log(
            f"test/{tag}_mse",
            mse_metric,
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            add_dataloader_idx=False,
        )
        # Additional variance logging per variance type
        if self.variance_prediction_type == "homo_var":
            # Log the learned unnoised variance parameter: exp(2 * log_sigma_unnoised)
            var_param = torch.exp(2.0 * self.predictor.log_sigma_unnoised.detach())
            self.log(
                f"test/{tag}_var_param",
                var_param,
                on_step=False,
                on_epoch=True,
                prog_bar=False,
                add_dataloader_idx=False,
            )
        elif self.variance_prediction_type == "hetero_var":
            self.log(
                f"test/{tag}_avg_var",
                avg_var.detach(),
                on_step=False,
                on_epoch=True,
                prog_bar=False,
                add_dataloader_idx=False,
            )
        return loss

    def configure_optimizers(self):
        # Special handling for PottsPredictor: apply weight decay only to pairwise terms
        # Use constant learning rate (no scheduling)
        if isinstance(self.predictor, PottsPredictor):
            # Resolve hyperparameters
            def _resolve(name: str, default: float):
                if name == "learning_rate":
                    return (
                        getattr(self, "learning_rate", None)
                        or self.optimizer_cfg.get("lr")
                        or default
                    )
                if name == "weight_decay":
                    return (
                        getattr(self, "weight_decay", None)
                        or self.optimizer_cfg.get("weight_decay", None)
                        or default
                    )
                raise ValueError(name)

            lr = float(_resolve("learning_rate", 1e-3))
            wd = float(_resolve("weight_decay", 0.0))

            # Separate parameters: pairwise terms (W.weight) vs others (h, offset)
            pairwise_params = list(self.predictor.potts.W.parameters())
            other_params = [
                self.predictor.potts.h,
                self.predictor.offset,
            ]

            # Create parameter groups: pairwise with weight decay, others without
            param_groups = [
                {"params": pairwise_params, "weight_decay": wd},
                {"params": other_params, "weight_decay": 0.0},
            ]

            optimizer = torch.optim.AdamW(
                param_groups,
                lr=lr,
                betas=(0.9, 0.95),
                eps=1e-8,
            )

            # Return optimizer only (no scheduler - constant learning rate)
            return optimizer
        else:
            # Use shared helper for other predictors
            return configure_optimizers_with_warmup_cosine(self)

    def _build_predictor(self, predictor_cfg: Dict[str, Any]):
        """
        Build predictor module from config.

        Expected formats:
        - Flat dict including key 'predictor_type' and kwargs for that predictor
        - Or nested dict with 'mlp' / 'conv1d' / 'potts' containing sub-kwargs.
        """
        if not isinstance(predictor_cfg, dict):
            raise ValueError("predictor_cfg must be a dict")

        predictor_type = predictor_cfg.get("predictor_type", "mlp")
        # Allow nested or flat
        if predictor_type == "mlp":
            sub = dict(predictor_cfg.get("mlp", {}))
            # If flat kwargs provided, merge them (without overriding nested)
            flat_keys = {
                k: v
                for k, v in predictor_cfg.items()
                if k not in {"predictor_type", "mlp", "conv1d", "potts"}
            }
            mlp_kwargs = {**flat_keys, **sub}
            return MLPPredictor(**mlp_kwargs)
        elif predictor_type == "conv":
            sub = dict(predictor_cfg.get("conv1d", {}))
            flat_keys = {
                k: v
                for k, v in predictor_cfg.items()
                if k not in {"predictor_type", "mlp", "conv1d", "potts"}
            }
            conv_kwargs = {**flat_keys, **sub}
            return Conv1dPredictor(**conv_kwargs)
        elif predictor_type == "potts":
            sub = dict(predictor_cfg.get("potts", {}))
            flat_keys = {
                k: v
                for k, v in predictor_cfg.items()
                if k not in {"predictor_type", "mlp", "conv1d", "potts"}
            }
            potts_kwargs = {**flat_keys, **sub}
            return PottsPredictor(**potts_kwargs)
        else:
            raise ValueError(f"Unknown predictor_type: {predictor_type}")


class JointPredictor(PredictorRegressor):
    """Lightning module for joint fitness regression and in-family/OOD classification."""

    def __init__(
        self,
        predictor_cfg: Dict[str, Any],
        optimizer_cfg: Optional[Dict[str, Any]] = None,
        noisy_input: bool = False,
        tokenizer: str = "default",
        loss_weight_mse: float = 0.5,
        loss_weight_ce: float = 0.5,
    ) -> None:
        # Ensure include_classification_logit is True for MLPPredictor
        if "mlp" in predictor_cfg:
            predictor_cfg["mlp"]["include_classification_logit"] = True
        elif predictor_cfg.get("predictor_type") == "mlp":
            predictor_cfg["include_classification_logit"] = True
        else:
            # Force mlp predictor type if not specified
            if "predictor_type" not in predictor_cfg:
                predictor_cfg["predictor_type"] = "mlp"
            predictor_cfg["include_classification_logit"] = True

        super().__init__(
            predictor_cfg=predictor_cfg,
            optimizer_cfg=optimizer_cfg,
            noisy_input=noisy_input,
            tokenizer=tokenizer,
        )

        self.loss_weight_mse = loss_weight_mse
        self.loss_weight_ce = loss_weight_ce
        self.ce_criterion = nn.BCEWithLogitsLoss()

        # Classification metrics
        self.train_clf_acc = Accuracy(task="binary")
        self.val_clf_acc = Accuracy(task="binary")
        self.holdout_clf_acc = Accuracy(task="binary")

        # Ensure variance_prediction_type is mean_only for JointPredictor
        if self.variance_prediction_type != "mean_only":
            raise ValueError(
                f"JointPredictor only supports variance_prediction_type='mean_only', "
                f"got '{self.variance_prediction_type}'"
            )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (regression_output, classification_logit)."""
        output = self.predictor(x)
        if isinstance(output, tuple) and len(output) == 2:
            return output
        else:
            raise ValueError(
                f"JointPredictor expects predictor to return 2 outputs, got {type(output)}"
            )

    def _shared_step(
        self, batch: Any, batch_idx: int, include_var_for_logging: bool = False
    ):
        """Handle batches with structure (x, y, in_family_flag)."""
        x, y, in_family_flag = batch
        t = None
        if self.noisy_input:
            t = torch.rand(x.shape[0], device=x.device)
            x = self._mask_x1_to_xt(x, t)

        regression_preds, classification_logits = self(x)

        # MSE loss only on in-family samples
        in_family_mask = in_family_flag.bool()
        if in_family_mask.any():
            # Filter out nan values
            valid_mask = in_family_mask & ~torch.isnan(y)
            if valid_mask.any():
                mse_loss = self.criterion(regression_preds[valid_mask], y[valid_mask])
            else:
                mse_loss = torch.tensor(0.0, device=x.device)
        else:
            mse_loss = torch.tensor(0.0, device=x.device)

        # CE loss on all samples
        ce_loss = self.ce_criterion(classification_logits, in_family_flag.float())

        # Combined loss
        combined_loss = self.loss_weight_mse * mse_loss + self.loss_weight_ce * ce_loss

        return (
            regression_preds,
            classification_logits,
            mse_loss,
            ce_loss,
            combined_loss,
            in_family_mask,
        )

    def training_step(self, batch: Any, batch_idx: int):
        (
            regression_preds,
            classification_logits,
            mse_loss,
            ce_loss,
            combined_loss,
            in_family_mask,
        ) = self._shared_step(batch, batch_idx)

        # Log losses
        self.log(
            "train/loss_mse",
            mse_loss,
            on_step=False,
            on_epoch=True,
            prog_bar=False,
        )
        self.log(
            "train/loss_ce",
            ce_loss,
            on_step=False,
            on_epoch=True,
            prog_bar=False,
        )
        self.log(
            "train/loss_total",
            combined_loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
        )

        # Regression metrics on in-family samples only
        if in_family_mask.any():
            valid_mask = in_family_mask & ~torch.isnan(batch[1])
            if valid_mask.any():
                self.train_sr.update(regression_preds[valid_mask], batch[1][valid_mask])
                self.train_mae.update(
                    regression_preds[valid_mask], batch[1][valid_mask]
                )
                self.train_mse.update(
                    regression_preds[valid_mask], batch[1][valid_mask]
                )

        # Classification metrics on all samples
        self.train_clf_acc.update(classification_logits, batch[2].long())

        self.log(
            "train/spearmanr",
            self.train_sr,
            on_step=False,
            on_epoch=True,
            prog_bar=False,
        )
        self.log(
            "train/mae",
            self.train_mae,
            on_step=False,
            on_epoch=True,
            prog_bar=False,
        )
        self.log(
            "train/mse",
            self.train_mse,
            on_step=False,
            on_epoch=True,
            prog_bar=False,
        )
        self.log(
            "train/clf_acc",
            self.train_clf_acc,
            on_step=False,
            on_epoch=True,
            prog_bar=False,
        )

        return combined_loss

    def validation_step(self, batch: Any, batch_idx: int, dataloader_idx: int = 0):
        (
            regression_preds,
            classification_logits,
            mse_loss,
            ce_loss,
            combined_loss,
            in_family_mask,
        ) = self._shared_step(batch, batch_idx)

        tag = "val" if dataloader_idx == 0 else "holdout"

        # Log losses
        self.log(
            f"test/{tag}_loss_mse",
            mse_loss,
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            add_dataloader_idx=False,
        )
        self.log(
            f"test/{tag}_loss_ce",
            ce_loss,
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            add_dataloader_idx=False,
        )
        self.log(
            f"test/{tag}_loss",
            combined_loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            add_dataloader_idx=False,
        )

        # Regression metrics on in-family samples only
        if dataloader_idx == 0:
            if in_family_mask.any():
                valid_mask = in_family_mask & ~torch.isnan(batch[1])
                if valid_mask.any():
                    self.val_sr.update(
                        regression_preds[valid_mask], batch[1][valid_mask]
                    )
                    self.val_mae.update(
                        regression_preds[valid_mask], batch[1][valid_mask]
                    )
                    self.val_mse.update(
                        regression_preds[valid_mask], batch[1][valid_mask]
                    )
            sr_metric = self.val_sr
            mae_metric = self.val_mae
            mse_metric = self.val_mse
            clf_acc_metric = self.val_clf_acc
        else:
            if in_family_mask.any():
                valid_mask = in_family_mask & ~torch.isnan(batch[1])
                if valid_mask.any():
                    self.holdout_sr.update(
                        regression_preds[valid_mask], batch[1][valid_mask]
                    )
                    self.holdout_mae.update(
                        regression_preds[valid_mask], batch[1][valid_mask]
                    )
                    self.holdout_mse.update(
                        regression_preds[valid_mask], batch[1][valid_mask]
                    )
            sr_metric = self.holdout_sr
            mae_metric = self.holdout_mae
            mse_metric = self.holdout_mse
            clf_acc_metric = self.holdout_clf_acc

        # Classification metrics on all samples
        clf_acc_metric.update(classification_logits, batch[2].long())

        # Log regression metrics
        if in_family_mask.any():
            valid_mask = in_family_mask & ~torch.isnan(batch[1])
            if valid_mask.any():
                self.log(
                    f"test/{tag}_spearmanr",
                    sr_metric,
                    on_step=False,
                    on_epoch=True,
                    prog_bar=False,
                    add_dataloader_idx=False,
                )
                self.log(
                    f"test/{tag}_mae",
                    mae_metric,
                    on_step=False,
                    on_epoch=True,
                    prog_bar=False,
                    add_dataloader_idx=False,
                )
                self.log(
                    f"test/{tag}_mse",
                    mse_metric,
                    on_step=False,
                    on_epoch=True,
                    prog_bar=False,
                    add_dataloader_idx=False,
                )

        # Log classification metrics
        self.log(
            f"test/{tag}_clf_acc",
            clf_acc_metric,
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            add_dataloader_idx=False,
        )

        return combined_loss
