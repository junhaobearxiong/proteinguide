import torch
from typing import Iterable
from esm.utils.constants.esm3 import (
    SEQUENCE_MASK_TOKEN,
    SEQUENCE_BOS_TOKEN,
    SEQUENCE_EOS_TOKEN,
    SEQUENCE_PAD_TOKEN,
)


def get_num_trainable_params(model: torch.nn.Module) -> int:
    """Get the number of trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _mask_fraction_from_time(t: torch.Tensor, schedule: str = "linear") -> torch.Tensor:
    """Map time t in [0,1] to a masking fraction m(t). t=1 is unmasked, t=0 is fully masked."""
    t_clamped = t.clamp(0.0, 1.0)
    if schedule == "linear":
        return 1.0 - t_clamped
    if schedule == "cosine":
        # t=0 -> m=1 (fully masked), t=1 -> m=0 (fully unmasked)
        return (1.0 + torch.cos(torch.pi * t_clamped)) / 2.0
    raise ValueError(f"Unknown schedule: {schedule}")


@torch.no_grad()
def mask_x1_to_xt(
    tokens_x1: torch.Tensor,
    t: torch.Tensor,
    mask_idx: int = SEQUENCE_MASK_TOKEN,
    special_token_ids: Iterable[int] = [
        SEQUENCE_BOS_TOKEN,
        SEQUENCE_EOS_TOKEN,
        SEQUENCE_PAD_TOKEN,
    ],
    schedule: str = "linear",
) -> torch.Tensor:
    """Apply absorbing masking to clean tokens x1 to obtain xt at time t.

    - tokens_x1: (B, L) integer tokens
    - t: (B,) or scalar in [0,1]
    - mask_idx: index of the mask token
    - special_token_ids: tokens that must never be masked (<bos>, <eos>, etc.)
    - schedule: "linear" or "cosine" mapping t→masking fraction
    """
    if tokens_x1.dim() != 2:
        raise ValueError(
            f"Expected tokens_x1 shape (B, L), got {tuple(tokens_x1.shape)}"
        )

    device = tokens_x1.device
    B, L = tokens_x1.shape
    if t.dim() == 0:
        t = t.expand(B)
    elif t.dim() == 1 and t.shape[0] == B:
        pass
    else:
        raise ValueError(f"t must be scalar or shape (B,), got {tuple(t.shape)}")

    # Compute per-sample masking probability
    m = _mask_fraction_from_time(t.to(torch.float), schedule=schedule).to(
        device
    )  # (B,)
    # Broadcast to (B, L)
    p_mask = m[:, None].expand(B, L)

    # Never mask special tokens
    tokens = tokens_x1.clone()
    never_mask = torch.zeros((B, L), dtype=torch.bool, device=device)
    for tok_id in special_token_ids:
        never_mask |= tokens == int(tok_id)

    # Sample mask decisions
    mask_sample = torch.rand((B, L), device=device) < p_mask
    mask_sample &= ~never_mask

    xt = tokens.clone()
    xt[mask_sample] = int(mask_idx)
    return xt


def configure_optimizers_with_warmup_cosine(
    module,
    learning_rate: float | None = None,
    weight_decay: float | None = None,
    warmup_ratio: float | None = None,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
):
    """
    Create AdamW optimizer with linear warmup and cosine decay scheduler.

    Falls back to attributes on the provided LightningModule if args are None:
    - learning_rate -> module.learning_rate or module.optimizer_cfg['lr']
    - weight_decay  -> module.weight_decay or module.optimizer_cfg.get('weight_decay', 0.0)
    - warmup_ratio  -> module.warmup_ratio or module.optimizer_cfg.get('warmup_ratio', 0.1)
    """

    # Resolve hyperparameters from args or module attributes
    def _resolve(name: str, default: float):
        if name == "learning_rate":
            return (
                learning_rate
                if learning_rate is not None
                else getattr(module, "learning_rate", None)
                or (
                    getattr(module, "optimizer_cfg", {}).get("lr")
                    if hasattr(module, "optimizer_cfg")
                    else None
                )
                or default
            )
        if name == "weight_decay":
            return (
                weight_decay
                if weight_decay is not None
                else getattr(module, "weight_decay", None)
                or (
                    getattr(module, "optimizer_cfg", {}).get("weight_decay", None)
                    if hasattr(module, "optimizer_cfg")
                    else None
                )
                or default
            )
        if name == "warmup_ratio":
            return (
                warmup_ratio
                if warmup_ratio is not None
                else getattr(module, "warmup_ratio", None)
                or (
                    getattr(module, "optimizer_cfg", {}).get("warmup_ratio", None)
                    if hasattr(module, "optimizer_cfg")
                    else None
                )
                or default
            )
        raise ValueError(name)

    lr = float(_resolve("learning_rate", 1e-3))
    wd = float(_resolve("weight_decay", 0.0))
    wr = float(_resolve("warmup_ratio", 0.1))

    trainable_params = [p for p in module.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=lr,
        weight_decay=wd,
        betas=betas,
        eps=eps,
    )

    # Compute total steps from trainer
    trainer = getattr(module, "trainer", None)
    if trainer is None:
        # Fallback: return optimizer only (Lightning will still step)
        return optimizer

    total_steps = (
        trainer.max_steps
        if trainer and trainer.max_steps and trainer.max_steps > 0
        else int(trainer.estimated_stepping_batches)
    )
    warmup_steps = int(max(50, round(wr * total_steps)))
    decay_steps = max(1, total_steps - warmup_steps)

    from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR

    schedulers = []
    milestones = []
    if warmup_steps > 0:
        schedulers.append(
            LinearLR(
                optimizer,
                start_factor=1e-8,
                end_factor=1.0,
                total_iters=warmup_steps,
            )
        )
        milestones.append(warmup_steps)

    schedulers.append(CosineAnnealingLR(optimizer, T_max=decay_steps, eta_min=0.0))

    scheduler = SequentialLR(
        optimizer, schedulers=schedulers, milestones=milestones or [0]
    )

    return {
        "optimizer": optimizer,
        "lr_scheduler": {
            "scheduler": scheduler,
            "interval": "step",
            "frequency": 1,
        },
    }
