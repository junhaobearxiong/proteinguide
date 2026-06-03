import os
from pathlib import Path
from typing import Optional, Union

import torch
from loguru import logger
import re
import torch.nn as _nn
from fnmatch import fnmatch
import pytorch_lightning as pl

try:
    from peft import PeftModel
except Exception:
    PeftModel = None

from esm.models.esm3 import ESM3


DEFAULT_LORA_TARGET_PATTERNS = [
    "*attn*.layernorm_qkv.1",  # fused QKV Linear inside attention (Sequential index 1)
    "*attn*.out_proj",
]


def resolve_lora_targets(model, patterns=None):
    patterns = patterns or DEFAULT_LORA_TARGET_PATTERNS
    linear_names = [
        name for name, module in model.named_modules() if isinstance(module, _nn.Linear)
    ]
    keep = []
    for name in linear_names:
        if any(fnmatch(name, pat) for pat in patterns):
            keep.append(name)
    # de-duplicate and sort for determinism
    return sorted(set(keep))


def is_lora_checkpoint_state(state_dict: dict) -> bool:
    """Heuristically detect if a Lightning checkpoint contains PEFT/LoRA params.

    Looks for common PEFT markers like 'lora_A', 'lora_B', 'lora_' or 'peft'.
    """
    for key in state_dict.keys():
        if "lora_A" in key or "lora_B" in key or "lora_" in key or "peft" in key:
            return True
    return False


def infer_adapter_dir_from_ckpt(ckpt_path: Union[str, Path]) -> Optional[Path]:
    """Infer LoRA adapter directory from a checkpoint path.

    Preference order:
      1) <run_dir>/lora_adapters/step_{STEP_FROM_FILENAME}/ if present
      2) <run_dir>/lora_adapters/step_*/ (max step)
      3) <run_dir>/lora_adapter/
      4) <run_dir>/adapters/

    where <run_dir> = parent of 'checkpoints' directory enclosing the ckpt.
    """
    p = Path(ckpt_path)
    if p.name.endswith(".ckpt"):
        run_dir = p.parent.parent  # .../<run>/checkpoints/<ckpt>
    else:
        run_dir = p.parent

    # 1) step snapshots
    step_root = run_dir / "lora_adapters"
    if step_root.exists() and step_root.is_dir():
        # Prefer the exact step from the ckpt filename if available (e.g., epoch=7-step=1904.ckpt)
        m = re.search(r"step=(\d+)", p.name)
        if m:
            step_num = int(m.group(1))
            exact_dir = step_root / f"step_{step_num}"
            if exact_dir.exists() and exact_dir.is_dir():
                return exact_dir
        # Fallback to the highest available step
        candidates = [d for d in step_root.glob("step_*") if d.is_dir()]
        if candidates:

            def step_num_from_dir(d: Path) -> int:
                try:
                    return int(d.name.split("_")[-1])
                except Exception:
                    return -1

            candidates.sort(key=step_num_from_dir)
            return candidates[-1]

    # 2) final adapter dir
    final_dir = run_dir / "lora_adapter"
    if final_dir.exists():
        return final_dir

    # 3) legacy name
    legacy_dir = run_dir / "adapters"
    if legacy_dir.exists():
        return legacy_dir

    return None


def attach_lora_adapters(
    base_model, adapter_dir: Union[str, Path], is_trainable: bool = False
):
    """Attach LoRA adapters to a base model using PEFT."""
    if PeftModel is None:
        raise RuntimeError(
            "`peft` is required to load LoRA adapters. Please `pip install -U peft`."
        )
    adapter_dir = str(adapter_dir)
    logger.info(f"Attaching LoRA adapters from: {adapter_dir}")
    model = PeftModel.from_pretrained(
        base_model, adapter_dir, is_trainable=is_trainable
    )
    return model


def load_esm3_pretrained(device: Optional[torch.device] = None):
    """Load the base ESM3 model with open weights.

    Notes:
    - We intentionally do NOT call `huggingface_hub.login()` here.
      The ESM3 open weights are public, and repeatedly calling login can trigger
      rate limits or fail if an invalid token is present.
    - If you need authenticated access (private models), authenticate once outside
      the Python process (e.g. `huggingface-cli login`) or set environment variables
      per HuggingFace Hub conventions.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ESM3.from_pretrained("esm3_sm_open_v1", device=device)
    return model


def load_sft_into_esm3(
    base_model,
    ckpt_path: Union[str, Path],
    device: torch.device,
    lora_adapter_dir: Optional[Union[str, Path]] = None,
    is_trainable: bool = False,
    make_eval: bool = True,
):
    """Load an SFT checkpoint into ESM3, handling LoRA adapters when present.

    - If `lora_adapter_dir` is provided or the checkpoint contains LoRA keys, attach adapters via PEFT.
    - Otherwise, load raw SFT weights into the base model under the 'model.' prefix.
    """
    ckpt_path = str(ckpt_path)
    logger.info(f"Loading SFT checkpoint: {ckpt_path}")
    ckpt_obj = torch.load(ckpt_path, map_location=device)
    state_dict = ckpt_obj.get("state_dict", ckpt_obj)

    is_lora = lora_adapter_dir is not None or is_lora_checkpoint_state(state_dict)

    if is_lora:
        adapter_path = (
            Path(lora_adapter_dir)
            if lora_adapter_dir is not None
            else infer_adapter_dir_from_ckpt(ckpt_path)
        )
        if adapter_path is None or not adapter_path.exists():
            raise FileNotFoundError(
                "LoRA checkpoint detected but adapter directory could not be found. "
                "Provide `lora_adapter_dir` pointing to saved adapters (e.g., .../lora_adapters/step_xxx)."
            )
        model = attach_lora_adapters(
            base_model, adapter_path, is_trainable=is_trainable
        )
        if make_eval and not is_trainable:
            model.eval()
        return model

    # Plain SFT load: filter to 'model.' prefix
    filtered = {}
    for k, v in state_dict.items():
        if k.startswith("model."):
            filtered[k[len("model.") :]] = v
    missing, unexpected = base_model.load_state_dict(filtered, strict=False)
    logger.info(
        f"Loaded SFT checkpoint (non-LoRA). Missing={len(missing)} Unexpected={len(unexpected)}"
    )
    if make_eval and not is_trainable:
        base_model.eval()
    return base_model


# ------------------------------
# LoRA adapter manager (single base model, multiple adapters)
# ------------------------------


class SaveLoraAdapters(pl.Callback):
    """Snapshot LoRA adapters at the end of each validation epoch."""

    def __init__(self, out_dir: str = "adapters"):
        super().__init__()
        self.out_dir = out_dir

    def on_validation_end(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        model_obj = getattr(pl_module, "model", None)
        if model_obj is None:
            return
        save_fn = getattr(model_obj, "save_pretrained", None)
        if callable(save_fn):
            d = (
                Path(trainer.default_root_dir)
                / self.out_dir
                / f"step_{trainer.global_step}"
            )
            try:
                d.mkdir(parents=True, exist_ok=True)
                save_fn(str(d))
                logger.info(f"Saved LoRA adapters at validation end to: {d}")
            except Exception as e:
                logger.warning(f"LoRA adapter save (validation end) failed: {e}")
