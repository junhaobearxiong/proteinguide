import os
import yaml
import torch
import random
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Union, Any
from huggingface_hub import login
import time
from loguru import logger
import pytorch_lightning as pl
from peft import PeftModel

from esm.models.esm3 import ESM3
from esm.utils.constants.esm3 import STRUCTURE_PAD_TOKEN

from pdg.fold_class.datasets.cath_dataset import get_label_for_cath_code
from pdg.fold_class.generation.generation_utils import (
    get_fold_class_predictor_log_prob_func,
    load_structure_token_fold_classifier,
    FoldClassGenDataset,
    tokens_to_pdb,
)
from pdg.fold_class.generation.metrics import compute_fold_class_generation_metrics
from pdg.fold_class.utils.globals import ESM_LOGIN_TOKEN
from pdg.fold_class.utils.io import format_time
from pdg.esm_utils.esm_sampling import (
    esm_structure_fm_sample,
    esm_structure_default_sample,
    esm_structure_cond_annot_sample,
    esm_structure_forward,
)
from pdg.fold_class.datasets.create_cath_interpro_mapping import (
    map_cath_code_to_interpro_labels,
    load_cath_to_interpro_mapping,
)

# LoRA/SFT-aware model loaders
from pdg.utils.model_utils import (
    load_esm3_pretrained,
    infer_adapter_dir_from_ckpt,
)

import torch.nn as nn


class LoRAAdapterManager:
    """Manage multiple LoRA adapters on a single ESM3 base model.

    - Lazily upgrades base model to PeftModel upon loading the first adapter
    - Supports loading multiple adapters and switching active adapter by CATH code
    - Provides optional deletion of adapters to free memory
    """

    def __init__(self, base_model, device: torch.device):
        self._base_model = base_model
        self._device = device
        self._model = base_model  # becomes PeftModel after first adapter is attached
        self._code_to_adapter_name: dict[str, str] = {}

    @staticmethod
    def _adapter_name_for_code(cath_code: str) -> str:
        # sanitize: replace dots with underscores and prefix
        return f"adapter_{cath_code.replace('.', '_')}"

    @property
    def model(self):
        """Return the underlying model (PeftModel once any adapter is loaded)."""
        return self._model

    def ensure_loaded(self, cath_code: str, adapter_dir: Union[str, Path]):
        """Ensure the adapter for cath_code is loaded; load if missing.

        If this is the first adapter, convert base model to PeftModel via from_pretrained.
        Otherwise, call load_adapter on the existing PeftModel.
        """
        if PeftModel is None:
            raise RuntimeError(
                "`peft` is required to manage LoRA adapters. Please `pip install -U peft`."
            )

        adapter_name = self._adapter_name_for_code(cath_code)
        adapter_dir = str(adapter_dir)

        # If already loaded, nothing to do
        existing_cfg = getattr(self._model, "peft_config", {})
        if adapter_name in existing_cfg:
            # Ensure mapping exists even if adapter already present
            self._code_to_adapter_name[cath_code] = adapter_name
            return

        if isinstance(self._model, PeftModel):
            logger.info(
                f"Loading additional LoRA adapter '{adapter_name}' from: {adapter_dir}"
            )
            pre_names = set(getattr(self._model, "peft_config", {}).keys())
            try:
                self._model.load_adapter(adapter_dir, adapter_name=adapter_name)
            except TypeError:
                # older PEFT might not accept named load; fallback to default then map name
                self._model.load_adapter(adapter_dir)
            # Determine the actual loaded adapter name
            post_names = set(getattr(self._model, "peft_config", {}).keys())
            new_names = list(post_names - pre_names)
            if adapter_name in post_names:
                self._code_to_adapter_name[cath_code] = adapter_name
            elif len(new_names) == 1:
                self._code_to_adapter_name[cath_code] = new_names[0]
            else:
                # Fallback: if only one adapter exists, map to it
                if len(post_names) == 1:
                    self._code_to_adapter_name[cath_code] = list(post_names)[0]
                else:
                    # Ambiguous; map to requested name but warn
                    logger.warning(
                        f"Unable to determine loaded adapter name for code {cath_code}; mapping to requested '{adapter_name}'."
                    )
                    self._code_to_adapter_name[cath_code] = adapter_name
            return

        # First adapter: wrap base model
        logger.info(
            f"Attaching first LoRA adapter '{adapter_name}' from: {adapter_dir}"
        )
        try:
            self._model = PeftModel.from_pretrained(
                self._base_model,
                adapter_dir,
                is_trainable=False,
                adapter_name=adapter_name,
            )
        except TypeError:
            # adapter_name not supported; attach then rely on default name
            self._model = PeftModel.from_pretrained(
                self._base_model, adapter_dir, is_trainable=False
            )
        self._code_to_adapter_name[cath_code] = adapter_name

        # Sanity-check adapter presence
        try:
            loaded_names = list(getattr(self._model, "peft_config", {}).keys())
            if adapter_name not in loaded_names and len(loaded_names) == 1:
                # If adapter_name not honored by PEFT version, remap to the single loaded name
                fallback_name = loaded_names[0]
                logger.warning(
                    f"Requested adapter name '{adapter_name}' not found; using fallback loaded adapter '{fallback_name}'."
                )
                self._code_to_adapter_name[cath_code] = fallback_name
        except Exception:
            pass

    def set_active(self, cath_code: str):
        """Set active adapter by CATH code for subsequent forward passes."""
        # Attribute-based guard to be robust across PEFT versions/builds
        peft_cfg = getattr(self._model, "peft_config", None)
        if peft_cfg is None or (
            hasattr(peft_cfg, "keys") and len(peft_cfg.keys()) == 0
        ):
            raise RuntimeError("No adapters loaded; cannot set active adapter.")
        adapter_name = self._code_to_adapter_name.get(cath_code)
        if adapter_name is None:
            raise KeyError(
                f"Adapter for code {cath_code} not loaded. Call ensure_loaded first."
            )
        logger.info(f"Setting active LoRA adapter: {adapter_name}")
        try:
            self._model.set_adapter(adapter_name)
        except AttributeError:
            # Some PEFT versions use set_active_adapters
            self._model.set_active_adapters(adapter_name)

    def delete_except(self, keep_codes: set[str]):
        """Delete all adapters except those for cath codes in keep_codes.

        Note: For now we will keep all adapters in memory as requested. This method is provided
        for future memory pressure mitigation.
        """
        if not isinstance(self._model, PeftModel):
            return
        # Intentionally no-op per current policy; leave commented guidance below.
        # for code, name in list(self._code_to_adapter_name.items()):
        #     if code not in keep_codes:
        #         logger.info(f"Deleting LoRA adapter: {name} (code={code})")
        #         self._model.delete_adapter(name)
        #         del self._code_to_adapter_name[code]


def _resolve_per_class_ckpt_for_code(
    code: str,
    per_class_ckpt_map: Optional[Dict[str, str]],
    per_class_ckpt_search: Optional[Dict[str, str]],
) -> str:
    """Resolve checkpoint for per-class classifier for a given CATH code.

    Preference:
      1) per_class_ckpt_map[code]
      2) Discover latest under per_class_ckpt_search[runs_base_dir], matching cath-<code>
         with priority: best.ckpt -> last.ckpt -> newest *.ckpt
    """
    if isinstance(per_class_ckpt_map, dict) and code in per_class_ckpt_map:
        return str(per_class_ckpt_map[code])

    # Discover
    if not isinstance(per_class_ckpt_search, dict):
        raise KeyError(
            "guided_per_class requires 'per_class_checkpoints' map or 'per_class_ckpt_search' config."
        )
    runs_base_dir = per_class_ckpt_search.get(
        "runs_base_dir", "outputs/fold_classifier_per_class"
    )
    base = Path(runs_base_dir).expanduser().resolve()
    if not base.exists() or not base.is_dir():
        raise FileNotFoundError(f"Per-class runs base directory not found: {base}")

    tag = "cath-" + code.replace(".", "-")
    candidates: List[Path] = []
    for sub in base.iterdir():
        if not sub.is_dir():
            continue
        if tag in sub.name and (sub / "checkpoints").is_dir():
            candidates.append(sub)
    if not candidates:
        raise FileNotFoundError(
            f"No per-class run dir found under {base} for code {code}"
        )
    selected_dir = max(candidates, key=lambda d: d.stat().st_mtime)
    ckpt_dir = selected_dir / "checkpoints"

    # Priority simplified: select the single non-last checkpoint (best is the one we save)
    all_ckpts = [
        p for p in ckpt_dir.glob("*.ckpt") if p.is_file() and p.name != "last.ckpt"
    ]
    if not all_ckpts:
        raise FileNotFoundError(f"No non-last ckpt files in {ckpt_dir}")
    # If multiple exist, pick most recent
    return str(max(all_ckpts, key=lambda p: p.stat().st_mtime))


def _get_per_class_predictor_log_prob_func(
    binary_classifier,
    batch_size: int = 128,
):
    """Return predictor_log_prob for FM sampler that maximizes positive probability.

    Batching mirrors get_token_fold_classifier_log_prob: we only chunk by batch_size
    along dim 0, and compute attention masks directly from xt. We assume that if
    xt is one-hot, the classifier was loaded with a one-hot compatible encoder.
    """

    device = next(binary_classifier.parameters()).device

    def predictor_log_prob(xt: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        num_samples = xt.shape[0]
        if batch_size > num_samples:
            local_bs = num_samples
        else:
            local_bs = batch_size

        all_ll = []
        for i in range(0, num_samples, local_bs):
            batch_tokens = xt[i : i + local_bs]
            # Build attention mask from tokens as-is; do not argmax one-hot
            if batch_tokens.dim() == 3:
                attention_mask = batch_tokens.argmax(dim=-1) != STRUCTURE_PAD_TOKEN
            else:
                attention_mask = batch_tokens != STRUCTURE_PAD_TOKEN
            preds = binary_classifier(
                tokens=batch_tokens.to(device),
                attention_mask=attention_mask.to(device),
            )
            logit = binary_classifier.compute_binary_logit(preds)
            ll = torch.nn.functional.logsigmoid(logit)
            all_ll.append(ll)

        return torch.cat(all_ll, dim=0)

    return predictor_log_prob


def find_latest_sft_checkpoint_for_code(
    runs_base_dir: str,
    search_suffix: str,
    cath_code: str,
) -> str:
    """Discover the latest SFT checkpoint for a given CATH code.

    Args:
        runs_base_dir: Absolute or project-root-relative path to the runs directory
            that contains timestamped subfolders (e.g., outputs/esm3_cath_sft).
        search_suffix: Trailing run suffix used during training (e.g., "lora" or
            "lora_r-16"). Matched as a directory name suffix: *_{suffix}.
        cath_code: Full CATH code string (e.g., "2.40.190.10").

    Returns:
        Absolute path to the selected checkpoint file (.ckpt).

    Raises:
        FileNotFoundError: If no suitable run directory or checkpoint file is found.
    """
    base = Path(runs_base_dir).expanduser().resolve()
    if not base.exists() or not base.is_dir():
        raise FileNotFoundError(f"Runs base directory not found: {base}")

    parts = cath_code.split(".")
    tag = "cath-" + "-".join(parts)
    matching_dirs = []

    for sub in base.iterdir():
        if not sub.is_dir():
            continue
        name = sub.name
        # Must end with _{suffix}
        if not name.endswith(f"_{search_suffix}"):
            continue
        # Remove the suffix segment to inspect the preceding token
        base_without_suffix = name[: -(len(search_suffix) + 1)]  # strip _{suffix}
        # Must end with _{cath-tag} exactly
        if base_without_suffix.endswith(f"_{tag}"):
            if (sub / "checkpoints").is_dir():
                matching_dirs.append(sub)

    if not matching_dirs:
        raise FileNotFoundError(
            f"No run directory matching CATH {cath_code} with suffix '{search_suffix}' under {base}"
        )

    if len(matching_dirs) > 1:
        logger.info(
            f"Found multiple run directories for CATH {cath_code} and suffix '{search_suffix}': "
            + ", ".join(str(d) for d in matching_dirs)
        )

    # Select the most recently modified directory
    selected_dir = max(matching_dirs, key=lambda d: d.stat().st_mtime)
    logger.info(f"Selected run directory for {cath_code}: {selected_dir}")

    ckpt_dir = selected_dir / "checkpoints"
    ckpts = list(ckpt_dir.glob("*.ckpt"))
    # Ignore last.ckpt
    ckpts = [p for p in ckpts if p.is_file() and p.name != "last.ckpt"]
    ckpts = sorted(ckpts, key=lambda p: p.stat().st_mtime)
    if not ckpts:
        raise FileNotFoundError(f"No checkpoint files found in {ckpt_dir}")

    if len(ckpts) > 1:
        logger.info(
            f"Found multiple checkpoints in {ckpt_dir}. Selecting most recent: {ckpts[-1].name}"
        )

    selected_ckpt = ckpts[-1]
    return str(selected_ckpt)


def _group_indices_by_code(batch_cath_codes: List[str]) -> Dict[str, List[int]]:
    """Group batch indices by their CATH code."""
    code_to_indices: Dict[str, List[int]] = {}
    for idx, code in enumerate(batch_cath_codes):
        code_to_indices.setdefault(code, []).append(idx)
    return code_to_indices


def _resolve_adapter_dir_for_code(
    code: str,
    sft_ckpt_map: Optional[Dict[str, str]],
    sft_ckpt_search: Optional[Dict[str, str]],
    lora_adapter_dirs: Optional[Dict[str, str]],
) -> str:
    """Resolve LoRA adapter directory for a given CATH code.

    Preference:
      1) Explicit lora_adapter_dirs[code]
      2) Infer from sft_checkpoints[code]
      3) Discover latest ckpt via sft_ckpt_search and infer adapter dir
    """
    # 1) explicit adapter dir mapping
    if isinstance(lora_adapter_dirs, dict) and code in lora_adapter_dirs:
        return str(lora_adapter_dirs[code])

    ckpt_path: Optional[str] = None
    # 2) explicit ckpt map
    if sft_ckpt_map is not None and code in sft_ckpt_map:
        ckpt_path = sft_ckpt_map[code]
    else:
        # 3) discover via search
        if sft_ckpt_search is None:
            raise KeyError(
                "SFT adapter resolution requires either 'sft_checkpoints' map or 'sft_ckpt_search' config."
            )
        runs_base_dir = sft_ckpt_search.get("runs_base_dir", None)
        search_suffix = sft_ckpt_search.get("search_suffix", None)
        if runs_base_dir is None or search_suffix is None:
            raise KeyError(
                "'sft_ckpt_search' must contain both 'runs_base_dir' and 'search_suffix'."
            )
        ckpt_path = find_latest_sft_checkpoint_for_code(
            runs_base_dir=runs_base_dir,
            search_suffix=search_suffix,
            cath_code=code,
        )

    # Infer adapter directory from ckpt
    adapter_dir = infer_adapter_dir_from_ckpt(ckpt_path)
    if adapter_dir is None:
        raise FileNotFoundError(
            f"Could not infer LoRA adapter dir for code {code}; provide lora_adapter_dirs[{code}] in config."
        )
    return str(adapter_dir)


def _ensure_adapter_loaded_and_active(
    adapter_manager: LoRAAdapterManager, code: str, adapter_dir: str
) -> None:
    """Load adapter if needed and set it active for given code."""
    adapter_manager.ensure_loaded(code, adapter_dir)
    # Defensive: verify PEFT wrap and set active
    if not hasattr(adapter_manager.model, "peft_config"):
        logger.warning(
            "Adapter model not PEFT-wrapped after ensure_loaded; retrying attach"
        )
        adapter_manager.ensure_loaded(code, adapter_dir)
    adapter_manager.set_active(code)


def load_config(config_path: str) -> Dict:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def setup_output_directory(base_dir: str, experiment_name: Optional[str] = None) -> str:
    """Create and return output directory with timestamp and optional experiment name."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dir_name = f"generation_{timestamp}"
    if experiment_name:
        dir_name = f"{dir_name}_{experiment_name}"
    output_dir = os.path.join(base_dir, dir_name)
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


def process_generation_tasks(config: Dict, dataset) -> List[Dict]:
    """Process generation tasks from config and prepare CATH codes with sample counts."""
    tasks = []

    for task in config["generation"]:
        level = task["level"]
        codes = task["codes"]
        samples_per_code = task["samples_per_code"]
        fixed_length = task.get("length", None)

        if codes == "all":
            # Generate for all codes at this level
            cath_codes = dataset.get_all_cath_codes(level)
        elif codes == "random":
            # Generate `num_codes` random codes for each group this level
            num_codes = task.get("num_codes", 10)
            cath_codes = dataset.get_random_cath_codes(level, num_codes)
        elif level == "custom" and isinstance(codes, list):
            cath_codes = codes

        tasks.append(
            {
                "cath_codes": cath_codes,
                "samples_per_code": [samples_per_code] * len(cath_codes),
                "fixed_length": fixed_length,
            }
        )
        if fixed_length is not None:
            logger.info(
                f"Level {level}: # cath codes={len(cath_codes)}, # samples per code={samples_per_code}, fixed_length={fixed_length}"
            )
        else:
            logger.info(
                f"Level {level}: # cath codes={len(cath_codes)}, # samples per code={samples_per_code}"
            )

    return tasks


def generate_fold_guided_proteins(
    config: Dict,
    model,
    noisy_classifier,
    dataset,
    sampling_config: Dict,
    output_dir: str,
    generation_tasks,
):
    """
    Generate protein structures guided by fold class conditions and save as PDB files.

    Args:
        config: Full configuration dictionary
        model: Pretrained ESM structure generation model
        noisy_classifier: Noisy fold classifier for guidance
        dataset: FoldClassDataset instance
        sampling_config: Specific sampling hyperparameters to use
        output_dir: Base output directory
        generation_tasks: Specify the generation task
    """
    config_name = sampling_config["name"]
    config_output_dir = os.path.join(output_dir, config_name)
    os.makedirs(config_output_dir, exist_ok=True)

    # Load InterPro mapping once for this configuration if using annotation conditioning
    cath_to_interpro_mapping = None
    if config["sampler_name"] == "esm_cond_annot":
        try:
            cath_to_interpro_mapping = load_cath_to_interpro_mapping()
            logger.info(
                f"Loaded CATH to InterPro mapping for {len(cath_to_interpro_mapping)} codes"
            )
        except FileNotFoundError as e:
            logger.warning(f"Could not load cached InterPro mapping: {e}")
            logger.warning("Will proceed without InterPro annotations")

    # Save this specific configuration
    specific_config = {
        "sampling": sampling_config,
        "dataset": config["dataset"],
        "generation": config["generation"],
    }

    with open(os.path.join(config_output_dir, "config.yaml"), "w") as f:
        yaml.dump(specific_config, f)

    # Track generation stats
    stats = {
        "sampling_config": sampling_config,
        "total_proteins": 0,
        "total_batches": 0,
        "generation_time": 0,
    }

    # Time tracking
    start_time = time.time()

    # Create directories for PDB files
    pdb_dir = os.path.join(config_output_dir, "pdb_files")
    os.makedirs(pdb_dir, exist_ok=True)

    sample_indices = {}  # Track the global sample index for each CATH code

    # Process each generation task
    for task_idx, task in enumerate(generation_tasks):
        logger.info(
            f"[{config_name}] Starting generation task {task_idx+1}/{len(generation_tasks)}"
        )
        # Optional SFT mapping (per CATH code) when using esm_sft
        sft_ckpt_map = (
            config.get("sft_checkpoints", None)
            if config.get("sampler_name") in ["esm_sft", "cfg"]
            else None
        )
        # Adapter manager for esm_sft/cfg (single base with multiple adapters)
        adapter_manager: LoRAAdapterManager | None = None
        if config.get("sampler_name") in ["esm_sft", "cfg"]:
            # Base model is always just the pretrained ESM3
            # IMPORTANT: use a separate base so unconditional (model) stays LoRA-free
            lora_base = load_esm3_pretrained(device=model.device)
            adapter_manager = LoRAAdapterManager(
                base_model=lora_base, device=model.device
            )

        # Initialize sample indices for new CATH codes in this task
        for cath_code in task["cath_codes"]:
            if cath_code not in sample_indices:
                sample_indices[cath_code] = 0

        # Prepare batches for generation
        batches = dataset.prepare_batches_for_generation(
            cath_codes=task["cath_codes"],
            samples_per_code=task["samples_per_code"],
            fixed_length=task.get("fixed_length", None),
        )

        # Process each batch
        for batch_idx, batch in enumerate(batches):
            logger.info(
                f"[{config_name}] Generating batch {batch_idx+1}/{len(batches)} of task {task_idx+1}"
            )

            # Get lengths and CATH codes for this batch
            batch_lengths = batch["nres"].to(model.device)
            batch_cath_codes = batch["cath_code"]

            if config["sampler_name"] == "guided":
                # Prepare labels for guidance
                batch_labels = []
                for cath_code in batch_cath_codes:
                    label = get_label_for_cath_code(
                        cath_code=cath_code,
                        cath_code_to_label_mapping=dataset.cath_code_to_label_mapping,
                    )
                    batch_labels.append(label)
                batch_labels = torch.tensor(batch_labels).to(model.device)

                # Get predictor log probability function
                predictor_log_prob = get_fold_class_predictor_log_prob_func(
                    noisy_classifier=noisy_classifier,
                    labels=batch_labels,
                    sum_level=sampling_config.get("sum_level", False),
                )

                # Generate samples
                outputs = esm_structure_fm_sample(
                    model=model,
                    batch_lengths=batch_lengths,
                    num_samples=len(batch_lengths),
                    dt=sampling_config["dt"],
                    x1_temp=sampling_config["x1_temp"],
                    guide_temp=sampling_config["guide_temp"],
                    stochasticity=sampling_config["stochasticity"],
                    predictor_log_prob=predictor_log_prob,
                    return_decoded_tokens=False,
                )

            elif config["sampler_name"] == "guided_per_class":
                # Group indices by CATH code
                code_to_indices = _group_indices_by_code(batch_cath_codes)

                # Prepare accumulator
                outputs = {
                    "structure_tokens": [],
                    "lengths": [],
                }

                # Simple cache to avoid reloading per code in the same config
                _per_class_model_cache: dict[str, nn.Module] = {}
                for code, indices in code_to_indices.items():
                    # Resolve per-class checkpoint path
                    ckpt_path = _resolve_per_class_ckpt_for_code(
                        code=code,
                        per_class_ckpt_map=config.get("per_class_checkpoints", None),
                        per_class_ckpt_search=config.get("per_class_ckpt_search", None),
                    )

                    # Load or fetch cached classifier
                    if code not in _per_class_model_cache:
                        clf = load_structure_token_fold_classifier(
                            ckpt_path,
                            device=model.device,
                            one_hot_encode_input=True,
                            per_class=True,
                        )
                        _per_class_model_cache[code] = clf
                    else:
                        clf = _per_class_model_cache[code]

                    predictor_log_prob = _get_per_class_predictor_log_prob_func(
                        binary_classifier=clf,
                        batch_size=int(sampling_config.get("max_batch_size", 128)),
                    )

                    # Sample for this subgroup
                    sub_lengths = batch_lengths[indices]
                    sub_outputs = esm_structure_fm_sample(
                        model=model,
                        batch_lengths=sub_lengths,
                        num_samples=len(sub_lengths),
                        dt=sampling_config["dt"],
                        x1_temp=sampling_config["x1_temp"],
                        stochasticity=sampling_config["stochasticity"],
                        guide_temp=sampling_config["guide_temp"],
                        predictor_log_prob=predictor_log_prob,
                        return_decoded_tokens=False,
                    )
                    outputs["structure_tokens"].extend(
                        list(sub_outputs["structure_tokens"])
                    )
                    outputs["lengths"].extend(list(sub_outputs["lengths"]))

            elif config["sampler_name"] == "esm_default":
                outputs = esm_structure_default_sample(
                    model=model,
                    batch_lengths=batch_lengths,
                    num_samples=len(batch_lengths),
                    x1_temp=sampling_config["x1_temp"],
                    return_decoded_tokens=False,
                )

            elif config["sampler_name"] == "esm_fm":
                outputs = esm_structure_fm_sample(
                    model=model,
                    batch_lengths=batch_lengths,
                    num_samples=len(batch_lengths),
                    dt=sampling_config["dt"],
                    x1_temp=sampling_config["x1_temp"],
                    stochasticity=sampling_config["stochasticity"],
                    return_decoded_tokens=False,
                )

            elif config["sampler_name"] == "esm_sft":
                # Group indices by CATH code
                code_to_indices = _group_indices_by_code(batch_cath_codes)

                # Prepare accumulator
                outputs = {
                    "structure_tokens": [],
                    "lengths": [],
                }

                for code, indices in code_to_indices.items():
                    # Resolve adapter directory
                    adapter_dir = _resolve_adapter_dir_for_code(
                        code=code,
                        sft_ckpt_map=sft_ckpt_map,
                        sft_ckpt_search=config.get("sft_ckpt_search", {}),
                        lora_adapter_dirs=config.get("lora_adapter_dirs", None),
                    )

                    # Ensure adapter loaded and active
                    try:
                        _ensure_adapter_loaded_and_active(
                            adapter_manager, code, adapter_dir
                        )
                    except Exception as e:
                        logger.error(
                            f"Failed to load LoRA adapter for code {code} from {adapter_dir}: {e}"
                        )
                        raise

                    # Sample for this subgroup using the shared model with active adapter
                    sub_lengths = batch_lengths[indices]
                    sub_outputs = esm_structure_default_sample(
                        model=adapter_manager.model,
                        batch_lengths=sub_lengths,
                        num_samples=len(sub_lengths),
                        x1_temp=sampling_config["x1_temp"],
                        return_decoded_tokens=False,
                    )
                    outputs["structure_tokens"].extend(
                        list(sub_outputs["structure_tokens"])
                    )
                    outputs["lengths"].extend(list(sub_outputs["lengths"]))

                # Keep all adapters for now. If memory issues arise, delete unused adapters here:
                # adapter_manager.delete_except(set())

            elif config["sampler_name"] == "cfg":
                # Group indices by CATH code
                code_to_indices = _group_indices_by_code(batch_cath_codes)

                # Prepare accumulator
                outputs = {
                    "structure_tokens": [],
                    "lengths": [],
                }

                for code, indices in code_to_indices.items():
                    # Resolve adapter directory
                    adapter_dir = _resolve_adapter_dir_for_code(
                        code=code,
                        sft_ckpt_map=sft_ckpt_map,
                        sft_ckpt_search=config.get("sft_ckpt_search", {}),
                        lora_adapter_dirs=config.get("lora_adapter_dirs", None),
                    )

                    # Ensure adapter loaded and active
                    try:
                        _ensure_adapter_loaded_and_active(
                            adapter_manager, code, adapter_dir
                        )
                    except Exception as e:
                        logger.error(
                            f"Failed to load LoRA adapter for code {code} from {adapter_dir}: {e}"
                        )
                        raise

                    # Conditional denoiser uses the active LoRA adapter model
                    cond_denoising_model = lambda xt, t: esm_structure_forward(
                        model=adapter_manager.model, xt=xt
                    )

                    # Sample for this subgroup using unconditional base + conditional LoRA
                    sub_lengths = batch_lengths[indices]
                    sub_outputs = esm_structure_fm_sample(
                        model=model,
                        batch_lengths=sub_lengths,
                        num_samples=len(sub_lengths),
                        dt=sampling_config["dt"],
                        x1_temp=sampling_config["x1_temp"],
                        stochasticity=sampling_config["stochasticity"],
                        guide_temp=sampling_config["guide_temp"],
                        return_decoded_tokens=False,
                        cond_denoising_model=cond_denoising_model,
                    )
                    outputs["structure_tokens"].extend(
                        list(sub_outputs["structure_tokens"])
                    )
                    outputs["lengths"].extend(list(sub_outputs["lengths"]))

            elif config["sampler_name"] == "esm_cond_annot":
                # Prepare function annotations and C-level classes for each sample in the batch
                batch_function_annotations = []
                batch_c_level_classes = []
                for cath_code in batch_cath_codes:
                    interpro_labels = map_cath_code_to_interpro_labels(
                        cath_code=cath_code, cached_mapping=cath_to_interpro_mapping
                    )
                    batch_function_annotations.append(interpro_labels)

                    # Extract C-level class from CATH code (e.g., "2.40.190.10" -> 2)
                    c_level_class = int(cath_code.split(".")[0])
                    batch_c_level_classes.append(c_level_class)

                logger.info(f"Batch cath codes: {batch_cath_codes}")
                logger.info(
                    f"Batch InterPro annotations: {len(batch_function_annotations)} InterPro labels"
                )
                logger.info(f"Batch C-level classes: {batch_c_level_classes}")

                outputs = esm_structure_cond_annot_sample(
                    model=model,
                    batch_lengths=batch_lengths,
                    batch_function_annotations=batch_function_annotations,
                    batch_c_level_classes=batch_c_level_classes,
                    num_samples=len(batch_lengths),
                    x1_temp=sampling_config["x1_temp"],
                    return_decoded_tokens=False,
                    annotation_is_interpro_tag=True,
                    use_secondary_structure_with_function_annotations=False,
                )

            else:
                raise NotImplementedError(
                    f"sampler={config['sampler_name']} not implemented"
                )

            # Save each generated structure as a separate PDB file
            # Note: for esm_sft we concatenated per-code outputs; we still save one file per input order
            # For esm_sft, we will iterate in the original input order and reindex from the concatenated outputs accordingly
            if config["sampler_name"] in ["esm_sft", "cfg"]:
                # Re-generate a flat list aligned with original order by sampling per code order above
                # We already extended outputs in code-group order; to keep things simple, save in that order with the corresponding cath codes
                flat_cath_codes = []
                for code, indices in code_to_indices.items():
                    flat_cath_codes.extend([code] * len(indices))
                iterator = zip(
                    outputs["structure_tokens"],
                    outputs["lengths"],
                    flat_cath_codes,
                )
            else:
                iterator = zip(
                    outputs["structure_tokens"],
                    batch_lengths,
                    batch_cath_codes,
                )

            for i, (tokens, length, cath_code) in enumerate(iterator):
                # Increment the global sample index for this CATH code
                sample_indices[cath_code] += 1

                # Create a descriptive filename with attributes separated by '-' and words by '_'
                pdb_filename = f"cath_{cath_code.replace('.', '_')}-len_{length}-sample_{sample_indices[cath_code]}.pdb"
                pdb_path = os.path.join(pdb_dir, pdb_filename)

                # Convert tokens to PDB file
                # Use the active LoRA-wrapped model for esm_sft; base model otherwise
                esm_for_save = (
                    adapter_manager.model
                    if config["sampler_name"] == "esm_sft"
                    else model
                )
                tokens_to_pdb(
                    esm_model=esm_for_save, tokens=tokens, output_path=pdb_path
                )

                logger.info(f"[{config_name}] Saved PDB file: {pdb_path}")

            # Update stats
            stats["total_proteins"] += len(batch_lengths)
            stats["total_batches"] += 1

    # Record generation time
    stats["generation_time"] = time.time() - start_time

    # Save statistics for this configuration
    with open(os.path.join(config_output_dir, "generation_stats.yaml"), "w") as f:
        yaml.dump(stats, f)

    logger.info(
        f"[{config_name}] Generation completed in {format_time(stats['generation_time'])} seconds"
    )
    logger.info(
        f"[{config_name}] Generated {stats['total_proteins']} proteins across {stats['total_batches']} batches"
    )

    return config_output_dir


def _create_config_name_from_params(sampling_config: dict, sampler_name: str):
    if sampler_name == "guided":
        hyperparams = ["dt", "x1_temp", "guide_temp", "stochasticity"]
        config_name = "-".join(
            [param + "_" + str(sampling_config[param]) for param in hyperparams]
        )
        if sampling_config.get("sum_level", False):
            config_name += "-sum_level"
    elif sampler_name == "guided_per_class":
        hyperparams = ["dt", "x1_temp", "guide_temp", "stochasticity"]
        config_name = "-".join(
            [param + "_" + str(sampling_config[param]) for param in hyperparams]
        )
    elif sampler_name == "esm_default":
        config_name = f"x1_temp_{str(sampling_config['x1_temp'])}"
    elif sampler_name == "esm_fm":
        hyperparams = ["x1_temp", "dt", "stochasticity"]
        config_name = "-".join(
            [param + "_" + str(sampling_config[param]) for param in hyperparams]
        )
        config_name = f"esm_fm_{config_name}"
    elif sampler_name == "esm_cond_annot":
        config_name = f"esm_cond_annot_x1_temp_{str(sampling_config['x1_temp'])}"
    elif sampler_name == "esm_sft":
        config_name = f"esm_sft_x1_temp_{str(sampling_config['x1_temp'])}"
    elif sampler_name == "cfg":
        hyperparams = ["dt", "x1_temp", "guide_temp", "stochasticity"]
        config_name = "-".join(
            [param + "_" + str(sampling_config[param]) for param in hyperparams]
        )
        config_name = f"cfg-{config_name}"
    else:
        raise NotImplementedError(f"sampler_name={sampler_name}")
    return config_name


def run_experiment(config_path: str, output_dir: Optional[str] = None):
    """
    Run a full experiment with parameter sweeping according to the config file.
    """
    # Load configuration
    config = load_config(config_path)

    # Set random seed
    pl.seed_everything(config["dataset"].get("seed", 42))

    # Set up output directory
    if output_dir is None:
        output_dir = setup_output_directory(config.get("output_dir", "results"))
    else:
        os.makedirs(output_dir, exist_ok=True)

    # Set up logging
    log_file = os.path.join(output_dir, "generation.log")
    logger.add(log_file, level="INFO")

    # Save the full config
    with open(os.path.join(output_dir, "full_config.yaml"), "w") as f:
        yaml.dump(config, f)

    # Load models
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Load ESM
    login(token=ESM_LOGIN_TOKEN)
    model = load_esm3_pretrained(device=torch.device("cuda"))

    if config["sampler_name"] == "guided":
        # Load noisy classifier
        # Make it accept one-hot encoded inputs so we can take gradients for TAG
        noisy_classifier = load_structure_token_fold_classifier(
            config["models"]["fold_classifier_path"], device, one_hot_encode_input=True
        )
    elif config["sampler_name"] == "guided_per_class":
        # Defer loading per-class classifier to sampling-time per code
        noisy_classifier = None
    else:
        noisy_classifier = None

    # Initialize dataset
    dataset = FoldClassGenDataset(
        length_cath_distribution_file=config["dataset"]["length_distribution_file"],
        max_batch_size=config["sampling_configs"][0]["max_batch_size"],
        cath_code_frequency_groups_file=config["dataset"][
            "cath_code_frequency_groups_file"
        ],
        seed=config["dataset"].get("seed", 42),
    )

    # Initialize generation tasks
    # The generation tasks are the same across all sampling configurations
    # This would specify which fold classes to generate and which lengths
    # to use for each fold class
    generation_tasks = process_generation_tasks(config, dataset)

    # Run generation for each sampling configuration
    results = {}
    for sampling_config in config["sampling_configs"]:
        # Setup output directory for this specific sampling configuration
        config_name = sampling_config.get("name", None)
        if config_name is None:
            config_name = _create_config_name_from_params(
                sampling_config=sampling_config, sampler_name=config["sampler_name"]
            )
            sampling_config["name"] = config_name
        logger.info(f"Starting generation with config: {sampling_config['name']}")

        config_output_dir = generate_fold_guided_proteins(
            config=config,
            model=model,
            noisy_classifier=noisy_classifier,
            dataset=dataset,
            sampling_config=sampling_config,
            output_dir=output_dir,
            generation_tasks=generation_tasks,
        )

        results[sampling_config["name"]] = config_output_dir

        # Computing metrics for this configuration
        metrics = compute_fold_class_generation_metrics(
            output_dir=config_output_dir,
            batch_size=96,
        )

    # Save summary of all configurations
    with open(os.path.join(output_dir, "experiment_summary.yaml"), "w") as f:
        yaml.dump(
            {
                "config_path": config_path,
                "output_dir": output_dir,
                "run_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "results": results,
            },
            f,
        )

    logger.info(f"Experiment completed. Results saved to {output_dir}")
    return output_dir


def main():
    """Main function for command-line usage."""
    parser = argparse.ArgumentParser(
        description="Generate fold-guided protein structures"
    )
    parser.add_argument(
        "--config", type=str, required=True, help="Path to generation config file"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory (overrides config)",
    )
    args = parser.parse_args()

    # Run the experiment
    run_experiment(config_path=args.config, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
