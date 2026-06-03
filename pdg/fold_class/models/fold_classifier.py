import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from typing import List, Dict, Tuple, Optional, Union, Any
import numpy as np
import torchmetrics

from pdg.fold_class.utils.globals import (
    VQVAE_VOCAB_SIZE,
    CATH_LABEL_NULL_IDX,
    CATH_NUM_CLASSES,
)
from pdg.utils.fm_utils import sample_xt
from esm.utils.constants.esm3 import STRUCTURE_MASK_TOKEN, STRUCTURE_PAD_TOKEN


class TransformerEncoder(nn.Module):
    """
    Transformer encoder for processing ESM structure tokens.
    """

    def __init__(
        self,
        d_model: int,
        nhead: int,
        num_encoder_layers: int,
        dropout: float = 0.1,
        activation: str = "gelu",
        layer_norm_eps: float = 1e-5,
        vocab_size: int = 4101,
        max_seq_length: int = 2048,
    ):
        """
        Args:
            vocab_size (int): Size of the vocabulary.
            d_model (int): Dimension of the model.
            nhead (int): Number of attention heads.
            num_encoder_layers (int): Number of encoder layers.
            dropout (float): Dropout probability.
            activation (str): Activation function.
            layer_norm_eps (float): Layer normalization epsilon.
            max_seq_length (int): Maximum sequence length.
        """
        super().__init__()

        self.d_model = d_model
        self.max_seq_length = max_seq_length

        # Token embedding
        self.token_embedding = nn.Embedding(vocab_size, d_model)

        # Position encoding
        self.pos_embedding = nn.Parameter(torch.zeros(1, max_seq_length, d_model))

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            activation=activation,
            batch_first=True,
            norm_first=True,
            layer_norm_eps=layer_norm_eps,
        )

        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=num_encoder_layers,
            norm=nn.LayerNorm(d_model, eps=layer_norm_eps),
        )

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize the weights."""
        # Initialize embedding
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=0.02)

        # Initialize position embedding
        nn.init.normal_(self.pos_embedding, mean=0.0, std=0.02)

    def forward(
        self, tokens: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass through the transformer encoder.

        Args:
            tokens (torch.Tensor): Token indices [batch_size, seq_len].
            attention_mask (torch.Tensor): Attention mask [batch_size, seq_len].
                1 for tokens, 0 for padding.

        Returns:
            torch.Tensor: Encoded sequence representations.
        """
        batch_size, seq_len = tokens.size()

        # Convert attention mask to transformer format (1 for padding, 0 for tokens)
        padding_mask = attention_mask == 0

        # Limit sequence length
        if seq_len > self.max_seq_length:
            tokens = tokens[:, : self.max_seq_length]
            padding_mask = padding_mask[:, : self.max_seq_length]
            seq_len = self.max_seq_length

        # Embed tokens
        x = self.token_embedding(tokens)  # [batch_size, seq_len, d_model]

        # Add position embeddings
        x = x + self.pos_embedding[:, :seq_len, :]

        # Apply transformer encoder
        encoded = self.transformer_encoder(x, src_key_padding_mask=padding_mask)

        return encoded


class CATHMetrics(nn.Module):
    """
    Module for tracking CATH classification metrics across the entire dataset.
    Handles both standard metrics and domain-based metrics.
    """

    def __init__(self, num_classes: List[Tuple[str, int]] = CATH_NUM_CLASSES):
        """
        Initialize metrics for all CATH levels.

        Args:
            num_classes: List of (level, num_classes) tuples. E.g., [('C', 5), ('A', 43), ('T', 1336)]
        """
        super().__init__()

        # Standard metrics for randomly sampled labels
        self.standard_metrics = nn.ModuleDict()

        # Create metrics for each CATH level
        for k, num_class in num_classes:
            # Micro-averaged accuracy - aggregate contributions of all classes
            self.standard_metrics[f"{k}_micro_acc"] = torchmetrics.Accuracy(
                task="multiclass",
                num_classes=num_class,
                average="micro",
                ignore_index=CATH_LABEL_NULL_IDX,
            )

            # Macro-averaged accuracy - compute accuracy for each class and average results
            self.standard_metrics[f"{k}_macro_acc"] = torchmetrics.Accuracy(
                task="multiclass",
                num_classes=num_class,
                average="macro",
                ignore_index=CATH_LABEL_NULL_IDX,
            )

        # Custom metrics for domain labels
        self.domains = {
            k: {"correct_per_class": {}, "total_per_class": {}} for k, _ in num_classes
        }
        self.levels = [k for k, _ in num_classes]

    def to(self, device):
        """
        Move the module to the specified device.
        This overrides the default to() method to also set the internal device variable.
        """
        self.device = device
        # Move all metrics to the device
        for metric in self.standard_metrics.values():
            metric.to(device)
        return super().to(device)

    def update_standard_metrics(
        self, predictions: Dict[str, torch.Tensor], labels: torch.Tensor
    ):
        """Update standard metrics with predictions and sampled labels."""
        for i, k in enumerate(self.levels):
            level_preds = predictions[k].argmax(dim=1)
            level_labels = labels[:, i]
            self.standard_metrics[f"{k}_micro_acc"](level_preds, level_labels)
            self.standard_metrics[f"{k}_macro_acc"](level_preds, level_labels)

    def update_domain_metrics(
        self,
        predictions: Dict[str, torch.Tensor],
        domain_labels: List[List[torch.Tensor]],
    ):
        """Update domain-based metrics considering all possible labels."""
        for i, k in enumerate(self.levels):
            preds = predictions[k].argmax(dim=1).detach().cpu()

            # Check each example against all its domain labels
            for pred, labels_list in zip(preds, domain_labels):
                # Get all labels for this example and this level
                domain_level_labels = [l[i] for l in labels_list]
                pred_class = pred.item()

                # Skip if no labels
                if len(labels_list) == 0:
                    continue

                # Initialize class counters if needed
                if pred_class not in self.domains[k]["total_per_class"]:
                    self.domains[k]["total_per_class"][pred_class] = 0
                    self.domains[k]["correct_per_class"][pred_class] = 0

                # Update counts
                self.domains[k]["total_per_class"][pred_class] += 1
                if pred in domain_level_labels:
                    self.domains[k]["correct_per_class"][pred_class] += 1

    def compute(self):
        """Compute all metrics."""
        results = {}

        # Compute standard metrics
        for name, metric in self.standard_metrics.items():
            results[name] = metric.compute()

        # Compute domain-based metrics
        for k in self.levels:
            domain_data = self.domains[k]

            # Micro accuracy (correctly classified samples / total samples)
            total_correct = sum(domain_data["correct_per_class"].values())
            total_samples = sum(domain_data["total_per_class"].values())
            micro_acc = total_correct / total_samples if total_samples > 0 else 0.0

            # Macro accuracy (average of per-class accuracies)
            class_accuracies = []
            for cls in domain_data["total_per_class"]:
                if domain_data["total_per_class"][cls] > 0:
                    acc = (
                        domain_data["correct_per_class"][cls]
                        / domain_data["total_per_class"][cls]
                    )
                    class_accuracies.append(acc)

            macro_acc = (
                sum(class_accuracies) / len(class_accuracies)
                if class_accuracies
                else 0.0
            )

            results[f"{k}_micro_acc_domain"] = torch.tensor(micro_acc)
            results[f"{k}_macro_acc_domain"] = torch.tensor(macro_acc)

        return results

    def reset(self):
        """Reset all metrics."""
        # Reset standard metrics
        for metric in self.standard_metrics.values():
            metric.reset()

        # Reset domain metrics
        for k in self.levels:
            self.domains[k] = {"correct_per_class": {}, "total_per_class": {}}


class CATHClassifier(pl.LightningModule):
    """
    PyTorch Lightning module for CATH classification.
    """

    def __init__(
        self,
        d_model: int = 512,
        nhead: int = 16,
        num_encoder_layers: int = 5,
        dropout: float = 0.1,
        num_classes: List[
            Tuple[str, int]
        ] = CATH_NUM_CLASSES,  # List of (level, num_classes)
        learning_rate: float = 1e-4,
        weight_decay: float = 0.01,
        warmup_steps: int = 1000,
        max_seq_length: int = 1024,
        aggregation_type: str = "mean",
        noisy_input: bool = False,
    ):
        """
        Args:
            d_model (int): Dimension of the model.
            nhead (int): Number of attention heads.
            num_encoder_layers (int): Number of encoder layers.
            dim_feedforward (int): Dimension of the feedforward network.
            dropout (float): Dropout probability.
            num_classes (List[Tuple[str, int]]): List of (level, num_classes) tuples.
                E.g., [('T', 1336), ('A', 43), ('C', 5)].
            learning_rate (float): Learning rate.
            weight_decay (float): Weight decay.
            warmup_steps (int): Number of warmup steps.
            max_seq_length (int): Maximum sequence length.
            aggregation_type (str): How to aggregate the per-residue embedding
                into one embedding for the entire sequence for prediction.
                Options: mean, cls
            noisy_input (bool): If True, for each training sample x0,
                sample t ~ Unif(0, 1), xt ~ p(xt | x0) under the masking noising process
                and train model to predict p(y | xt)
        """
        super().__init__()
        self.save_hyperparameters()

        # Whether we provide noisy inputs to the classifier
        self.noisy_input = noisy_input

        # Encoder
        self.encoder = TransformerEncoder(
            vocab_size=VQVAE_VOCAB_SIZE,
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            dropout=dropout,
            max_seq_length=max_seq_length,
        )

        # Classification heads
        self.output_dim = d_model
        self.dropout = nn.Dropout(dropout)
        self.aggregation_type = aggregation_type

        # Default to predefined CATH class numbers if not provided
        self.num_classes = num_classes or CATH_NUM_CLASSES

        # Create prediction heads for each CATH level
        for k, num_class in self.num_classes:
            setattr(self, f"pred_head_{k}", nn.Linear(self.output_dim, num_class))

        # Learning rate parameters
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.warmup_steps = warmup_steps

    def setup(self, stage: Optional[str] = None):
        """Set up metrics for evaluation."""
        device = self.device
        self.val_metrics = CATHMetrics(self.num_classes).to(device)
        self.test_metrics = CATHMetrics(self.num_classes).to(device)

    def forward(
        self, tokens: torch.Tensor, attention_mask: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through the model.

        Args:
            tokens (torch.Tensor): Token indices [batch_size, seq_len].
            attention_mask (torch.Tensor): Attention mask [batch_size, seq_len].
                1 for tokens, 0 for padding.

        Returns:
            Dict[str, torch.Tensor]: Dictionary of predictions for each CATH level.
        """
        # Get transformer encoder output
        encoded_seq = self.encoder(tokens, attention_mask)

        # Use mean pooling over the sequence for classification
        if self.aggregation_type == "mean":
            output = encoded_seq.mean(dim=1)
        elif self.aggregation_type == "cls":
            output = encoded_seq[:, 0]
        else:
            raise NotImplementedError(
                f"aggregation_type={self.aggregation_type} not implemented"
            )
        output = self.dropout(output)

        # Get predictions for each CATH level
        predictions = {}
        for k, _ in self.num_classes:
            pred_head = getattr(self, f"pred_head_{k}")
            predictions[k] = pred_head(output)

        return predictions

    def training_step(self, batch, batch_idx):
        """
        Perform a single training step.

        Args:
            batch: The current batch of data.
            batch_idx (int): The index of the current batch.

        Returns:
            torch.Tensor: The loss for the current batch.
        """
        tokens = batch["tokens"]
        attention_mask = batch["attention_mask"]
        labels = batch["labels"]  # Shape (B, 3)
        batch_size = tokens.shape[0]

        # Sample noisy input if we are training a noisy classifier
        if self.noisy_input:
            batch_size = tokens.shape[0]
            t = torch.rand((batch_size,)).to(tokens.device)
            # Note: for simplicity, BOS and EOS can also be noised
            input_tokens = sample_xt(
                x1=tokens,
                t=t,
                mask_idx=STRUCTURE_MASK_TOKEN,
                pad_idx=STRUCTURE_PAD_TOKEN,
            )
        else:
            input_tokens = tokens

        # Forward pass
        predictions = self(input_tokens, attention_mask)

        # Calculate loss for each CATH level
        total_loss = 0.0
        for i, (k, _) in enumerate(self.num_classes):
            level_labels = labels[:, i]
            # Skip if all labels for this level are null
            if (level_labels == CATH_LABEL_NULL_IDX).all():
                continue

            # Calculate cross-entropy loss for this level
            level_preds = predictions[k]
            level_loss = F.cross_entropy(
                level_preds, level_labels, ignore_index=CATH_LABEL_NULL_IDX
            )

            # Log level-specific loss
            # Step loss
            self.log(
                f"train_loss_{k}",
                level_loss,
                on_step=True,
                on_epoch=False,
                prog_bar=True,
                batch_size=batch_size,
            )
            # Epoch loss
            self.log(
                f"train_loss_{k}_epoch",
                level_loss,
                on_step=False,
                on_epoch=True,
                batch_size=batch_size,
            )

            total_loss += level_loss

        # Log total loss
        self.log(
            "train_loss",
            total_loss,
            on_step=True,
            on_epoch=False,
            prog_bar=True,
            batch_size=batch_size,
        )
        self.log(
            "train_loss_epoch",
            total_loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=batch_size,
        )

        return total_loss

    def validation_step(self, batch, batch_idx):
        """
        Perform a single validation step.

        Args:
            batch: The current batch of data.
            batch_idx (int): The index of the current batch.
        """
        tokens = batch["tokens"]
        attention_mask = batch["attention_mask"]
        labels = batch["labels"]
        all_domain_labels = batch["all_domain_labels"]  # All possible correct labels
        batch_size = tokens.shape[0]

        # Sample noisy input if we are training a noisy classifier
        if self.noisy_input:
            batch_size = tokens.shape[0]
            t = torch.rand((batch_size,)).to(tokens.device)
            # Note: for simplicity, BOS and EOS can also be noised
            input_tokens = sample_xt(
                x1=tokens,
                t=t,
                mask_idx=STRUCTURE_MASK_TOKEN,
                pad_idx=STRUCTURE_PAD_TOKEN,
            )
        else:
            input_tokens = tokens

        # Forward pass
        predictions = self(input_tokens, attention_mask)

        # Calculate loss and metrics for each CATH level
        total_loss = 0.0
        for i, (k, _) in enumerate(self.num_classes):
            level_labels = labels[:, i]
            # Calculate loss (same as training)
            if not (level_labels == CATH_LABEL_NULL_IDX).all():
                level_preds = predictions[k]
                level_loss = F.cross_entropy(
                    level_preds, level_labels, ignore_index=CATH_LABEL_NULL_IDX
                )

                self.log(
                    f"val_loss_{k}",
                    level_loss,
                    prog_bar=True,
                    sync_dist=True,
                    on_step=False,
                    on_epoch=True,
                    batch_size=batch_size,
                )
                total_loss += level_loss

        # Update metrics (these accumulate across batches)
        self.val_metrics.update_standard_metrics(predictions, labels)
        self.val_metrics.update_domain_metrics(predictions, all_domain_labels)

        # Log total loss
        self.log(
            "val_loss",
            total_loss,
            prog_bar=True,
            sync_dist=True,
            batch_size=batch_size,
            on_step=False,
            on_epoch=True,
        )

    def test_step(self, batch, batch_idx):
        """
        Perform a single test step.

        Args:
            batch: The current batch of data.
            batch_idx (int): The index of the current batch.
        """
        tokens = batch["tokens"]
        attention_mask = batch["attention_mask"]
        labels = batch["labels"]
        all_domain_labels = batch["all_domain_labels"]

        # Sample noisy input if we are training a noisy classifier
        if self.noisy_input:
            batch_size = tokens.shape[0]
            t = torch.rand((batch_size,)).to(tokens.device)
            # Note: for simplicity, BOS and EOS can also be noised
            input_tokens = sample_xt(
                x1=tokens,
                t=t,
                mask_idx=STRUCTURE_MASK_TOKEN,
                pad_idx=STRUCTURE_PAD_TOKEN,
            )
        else:
            input_tokens = tokens

        # Forward pass
        predictions = self(input_tokens, attention_mask)

        # Update metrics (these accumulate across batches)
        self.test_metrics.update_standard_metrics(predictions, labels)
        self.test_metrics.update_domain_metrics(predictions, all_domain_labels)

    def on_validation_epoch_end(self):
        """Log metrics at the end of each validation epoch."""
        # Compute and log all validation metrics
        metrics = self.val_metrics.compute()
        for name, value in metrics.items():
            self.log(f"val_{name}", value, prog_bar=True)

        # Reset metrics for next epoch
        self.val_metrics.reset()

    def on_test_epoch_end(self):
        """Log metrics at the end of each test epoch."""
        # Compute and log all test metrics
        metrics = self.test_metrics.compute()
        for name, value in metrics.items():
            self.log(f"test_{name}", value, prog_bar=True)

        # Reset metrics for next epoch
        self.test_metrics.reset()

    def configure_optimizers(self):
        """
        Configure optimizers and learning rate scheduler.

        Returns:
            Dict: Optimizer configuration.
        """
        # Define optimizer
        optimizer = torch.optim.AdamW(
            self.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )

        # Define learning rate scheduler
        scheduler = {
            "scheduler": get_linear_schedule_with_warmup(
                optimizer,
                num_warmup_steps=self.warmup_steps,
                num_training_steps=self.trainer.estimated_stepping_batches,
            ),
            "interval": "step",
            "frequency": 1,
        }

        return {"optimizer": optimizer, "lr_scheduler": scheduler}


def get_linear_schedule_with_warmup(
    optimizer, num_warmup_steps, num_training_steps, last_epoch=-1
):
    """
    Create a learning rate scheduler with linear warmup and decay.

    Args:
        optimizer: PyTorch optimizer.
        num_warmup_steps (int): Number of warmup steps.
        num_training_steps (int): Total number of training steps.
        last_epoch (int, optional): The index of the last epoch. Defaults to -1.

    Returns:
        torch.optim.lr_scheduler.LambdaLR: Learning rate scheduler.
    """

    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        return max(
            0.0,
            float(num_training_steps - current_step)
            / float(max(1, num_training_steps - num_warmup_steps)),
        )

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda, last_epoch)
