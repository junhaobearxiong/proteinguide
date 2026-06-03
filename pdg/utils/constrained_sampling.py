"""
Implements sampling algorithms with problem-specific contraints such as
tied-dimensions (e.g. homo-dimers), conditional inputs (e.g. motif scaffolding)
"""

import torch
import numpy as np
import torch.nn.functional as F
from typing import Optional, Callable, Union, Dict, Any, List
from tqdm import tqdm

from pdg.utils import get_guided_rates, sample_pads_for_x0

# The constraint_type that is currently implemented
constraint_types_implemented = ["cond_inputs"]


def flow_matching_sampling_with_constraints(
    num_samples: int,
    denoising_model: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    S: int,
    D: int,
    device: Union[torch.device, str],
    dt: float = 0.001,
    mask_idx: Optional[int] = None,
    pad_idx: Optional[int] = None,
    predictor_log_prob: Optional[
        Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    ] = None,
    cond_denoising_model: Optional[
        Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    ] = None,
    guide_temp: float = 1.0,
    stochasticity: float = 0,
    use_tag: bool = False,
    batch_size: int = 500,
    max_t: float = 1.0,
    x1_temp: float = 1.0,
    do_purity_sampling: bool = False,
    purity_temp: float = 1.0,
    num_unpadded_freq_dict: Optional[dict[int, float]] = None,
    eps: float = 1e-9,
    **kwargs,
) -> Union[np.ndarray, Dict[str, Any]]:
    """Generate samples with conditional inputs constraint.

    Only supports constraint_type="cond_inputs". When return_trajectory=True,
    returns dict with trajectory data; otherwise returns numpy array of samples.

    Args:
        num_samples: Number of samples to generate.
        denoising_model: Model function that takes (xt, t) and returns logits.
        S: Vocabulary size.
        D: Sequence length.
        device: Device to run on.
        dt: Time step size.
        mask_idx: Mask token index.
        pad_idx: Pad token index.
        predictor_log_prob: Optional predictor function for guidance.
        cond_denoising_model: Optional conditional model for predictor-free guidance.
        guide_temp: Guidance temperature.
        stochasticity: Stochasticity parameter.
        use_tag: Whether to use TAG approximation.
        batch_size: Batch size for generation.
        max_t: Maximum time value.
        x1_temp: Temperature for model logits.
        do_purity_sampling: Whether to use purity sampling.
        purity_temp: Temperature for purity sampling.
        num_unpadded_freq_dict: Optional dict for padding frequency.
        eps: Small epsilon for numerical stability.
        **kwargs: Additional arguments including return_trajectory, save_every_n_step, etc.

    Returns:
        If return_trajectory=False: numpy.ndarray of shape [num_samples, D]
        If return_trajectory=True: dict with keys:
            - samples: numpy.ndarray of shape [num_samples, D]
            - xt_history: torch.Tensor of shape [num_time_steps, num_samples, D]
            - t_history: List[float] (if return_trajectory=True, from last batch only)
            - log_prob_xt_history: torch.Tensor of shape [num_time_steps, num_samples] (if predictor_log_prob provided and return_trajectory=True)
    """
    # Check if using predictor guidance
    use_predictor_guidance = predictor_log_prob is not None
    # Check if using predictor-free guidance
    use_predictor_free_guidance = cond_denoising_model is not None
    return_trajectory = kwargs.get("return_trajectory", False)

    print(
        f"Generating {num_samples} samples: dt={dt}, "
        f"stochasticity={stochasticity}, "
        f"guide_temp={guide_temp}, "
        f"x1_temp={x1_temp}, "
        f"predictor_guidance={use_predictor_guidance}, "
        f"predictor_free_guidance={use_predictor_free_guidance}, "
        f"use_tag={use_tag}, "
        f"return_trajectory={return_trajectory}"
    )

    # Adjust batch size if needed
    if batch_size > num_samples:
        batch_size = num_samples

    # Process in batches
    samples = []
    xt_history_list: List[torch.Tensor] = []
    t_history_list: List[List[float]] = []
    log_prob_xt_history_list: List[torch.Tensor] = []

    counter = 0
    while True:
        current_batch_size = min(batch_size, num_samples - counter)

        # Pass return_trajectory to inner function
        batch_kwargs = dict(kwargs)
        if return_trajectory:
            batch_kwargs["return_trajectory"] = True

        x1_result = flow_matching_sampling_cond_inputs(
            denoising_model=denoising_model,
            batch_size=current_batch_size,
            S=S,
            D=D,
            device=device,
            dt=dt,
            mask_idx=mask_idx,
            pad_idx=pad_idx,
            predictor_log_prob=predictor_log_prob,
            cond_denoising_model=cond_denoising_model,
            guide_temp=guide_temp,
            stochasticity=stochasticity,
            use_tag=use_tag,
            max_t=max_t,
            x1_temp=x1_temp,
            do_purity_sampling=do_purity_sampling,
            purity_temp=purity_temp,
            num_unpadded_freq_dict=num_unpadded_freq_dict,
            eps=eps,
            **batch_kwargs,
        )

        # Handle both dict (trajectory) and array returns
        if isinstance(x1_result, dict):
            x1 = x1_result["samples"]
            if return_trajectory:
                xt_history_list.append(x1_result["xt_history"])
                t_history_list.append(x1_result["t_history"])
                if "log_prob_xt_history" in x1_result:
                    log_prob_xt_history_list.append(x1_result["log_prob_xt_history"])
        else:
            x1 = x1_result

        samples.append(x1)
        counter += current_batch_size
        print(f"{counter} out of {num_samples} generated")
        if counter >= num_samples:
            break

    # Concatenate and trim to exact number of samples requested
    samples = np.concatenate(samples, axis=0)[:num_samples]

    if return_trajectory:
        # Concatenate trajectory data from all batches using vectorized operations
        # Each batch returns tensors of shape [num_time_steps, batch_size, D] or [num_time_steps, batch_size]
        # Concatenate along dim=1 (batch dimension) to get [num_time_steps, num_samples, D] or [num_time_steps, num_samples]
        if xt_history_list:
            # Concatenate all batch xt_history tensors along batch dimension (dim=1)
            # xt_history_list contains tensors of shape [num_time_steps, batch_size_i, D]
            # Result: [num_time_steps, total_samples, D]
            xt_history_concatenated = torch.cat(xt_history_list, dim=1)

            # Trim to exact number of samples requested
            xt_history_concatenated = xt_history_concatenated[:, :num_samples, :]

            # t_history is the same for all batches, just use the first one
            t_history = t_history_list[0] if t_history_list else []

            # Concatenate log_prob_xt_history similarly
            log_prob_xt_history_concatenated = None
            if log_prob_xt_history_list:
                # Concatenate all batch log_prob_xt_history tensors along batch dimension (dim=1)
                # log_prob_xt_history_list contains tensors of shape [num_time_steps, batch_size_i]
                # Result: [num_time_steps, total_samples]
                log_prob_xt_history_concatenated = torch.cat(
                    log_prob_xt_history_list, dim=1
                )
                # Trim to exact number of samples requested
                log_prob_xt_history_concatenated = log_prob_xt_history_concatenated[
                    :, :num_samples
                ]

            result: Dict[str, Any] = {
                "samples": samples,
                "xt_history": xt_history_concatenated.long(),
                "t_history": t_history,
            }
            if log_prob_xt_history_concatenated is not None:
                result["log_prob_xt_history"] = log_prob_xt_history_concatenated
            return result

    return samples


@torch.no_grad()
def flow_matching_sampling_cond_inputs(
    denoising_model: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    batch_size: int,
    S: int,
    D: int,
    device: torch.device,
    dt: float = 0.001,
    mask_idx: Optional[int] = None,
    pad_idx: Optional[int] = None,
    predictor_log_prob: Optional[
        Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    ] = None,
    cond_denoising_model: Optional[
        Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    ] = None,
    guide_temp: float = 1.0,
    stochasticity: float = 0,
    use_tag: bool = False,
    max_t: float = 1.0,
    x1_temp: float = 1.0,
    do_purity_sampling: bool = False,
    purity_temp: float = 1.0,
    num_unpadded_freq_dict: Optional[dict[int, float]] = None,
    eps: float = 1e-9,
    x1_cond: Optional[torch.Tensor] = None,
    save_every_n_step: int = 5,
    return_trajectory: bool = False,
    **kwargs,
) -> Union[np.ndarray, Dict[str, Any]]:
    """
    Discrete flow matching sampling with supports for
        (a) Condition on some dimensions of the inputs (e.g. only want to redesign
            certain dimensions and not others)

    Args:
        denoising_model: Model that takes (x_t: [B,D], t: [B]) and returns logits [B,D,S]
        batch_size: Number of samples to generate in parallel
        S: Size of categorical state space (vocabulary size)
        D: Dimension of each sample (sequence length)
        device: Device to run generation on
        dt: Time step size for Euler integration
        mask_idx: Token index used for masking. Defaults to S-1
        pad_idx: Optional token index used for padding
        predictor_log_prob: Optional predictor function for guided sampling that takes (x,t)
            and returns log p(y|x,t) of shape [B]
        cond_denoising_model: Optional conditional model for predictor-free guidance that
            takes (x,t) and returns logits [B,D,S]
        guide_temp: Temperature for guidance (1 / gamma). Lower = stronger guidance
        stochasticity: Amount of stochastic noise in sampling
        use_tag: Whether to use Taylor approximation for predictor guidance
        max_t: Maximum time value to run sampling
        x1_temp: Temperature for softmax of model logits
        do_purity_sampling: Whether to weight sampling by prediction confidence
        purity_temp: Temperature for purity-based sampling weights
        num_unpadded_freq_dict: Optional dict mapping num unpadded tokens to frequencies
        eps: Small constant for numerical stability
        save_every_n_step: Save trajectory every N steps (default 5)
        return_trajectory: If True, return dict with trajectory data; else return array

    Returns:
        If return_trajectory=False: numpy.ndarray of generated samples shape [batch_size, D]
        If return_trajectory=True: dict with keys:
            - samples: numpy.ndarray of generated samples shape [batch_size, D]
            - xt_history: torch.Tensor of shape [num_time_steps, batch_size, D]
            - t_history: List[float] of time values
            - log_prob_xt_history: torch.Tensor of shape [num_time_steps, batch_size] (if predictor_log_prob provided)
    """
    if mask_idx is None:
        mask_idx = S - 1

    B = batch_size

    # Sample initial xt
    if x1_cond is not None:
        # If the conditional input is provided, we start the denoising from the conditional inputs
        # Note: this only works with stochasticity = 0
        xt = x1_cond
        # The positions where xt is fixed to the conditioning inputs
        # We use this to prevent these positions from being remasked (with stochasticity > 0)
        # Note that this ignores the cases where other tokens are conditioning
        # on the fixed positions = <mask>, but might be reasonable enough
        # Shape (B, D, 1), True if the position is fixed
        xt_is_fixed = (x1_cond != mask_idx).float().unsqueeze(-1)
    else:
        xt = mask_idx * torch.ones((B, D), dtype=torch.long, device=device)

    t = 0.0
    num_steps = int(1 / dt)
    mask_one_hot = torch.zeros((S,), device=device)
    mask_one_hot[mask_idx] = 1.0

    # Treat the case where fixed pads should be used
    if pad_idx is not None:
        pad_one_hot = torch.zeros((S,), device=device)
        pad_one_hot[pad_idx] = 1.0

        # If 'num_unpadded_freq_dict' is not None,
        # sample pads for x0 (=xt at time t=0) and pad xt
        # overwriting the current xt
        if num_unpadded_freq_dict is not None:
            xt = sample_pads_for_x0(xt, pad_idx, num_unpadded_freq_dict)

    verbose = kwargs.get("verbose", False)

    # Initialize trajectory tracking
    xt_history: List[torch.Tensor] = []
    t_history: List[float] = []
    log_prob_xt_history: List[torch.Tensor] = []
    step_counter = 0

    for _ in tqdm(range(num_steps)):
        # Get p(x1 | xt), scaled by temperature
        # This is the unconditional prediction
        # If denoising model trained unconditionally, it doesn't use the cls input
        # If it is trained conditionally, this is the index of the unconditional class
        logits = denoising_model(xt, t * torch.ones((B,), device=device))  # (B, D, S)
        pt_x1_probs = F.softmax(logits / x1_temp, dim=-1)  # (B, D, S)

        # If cls free guidance, also get the conditional prediction for the
        # class we want to guide towards
        # p(x1 | xt, y)
        if cond_denoising_model is not None:
            logits_cond = cond_denoising_model(xt, t * torch.ones((B,), device=device))
            pt_x1_probs_cond = F.softmax(logits_cond / x1_temp, dim=-1)

        # Compute the rates and the probabilities
        # See section F.1.1 in DFM

        # When the current state is masked, compute rates for unmasking
        xt_is_mask = (xt == mask_idx).view(B, D, 1).float()
        R_t = (
            xt_is_mask * pt_x1_probs * ((1 + stochasticity * t) / (1 - t))
        )  # (B, D, S)
        # When fixing the pads, do not allow unmasking to padded states by setting
        # the unmasking rates for transitions going to padded states to zero
        if pad_idx is not None:
            R_t *= 1 - pad_one_hot.view(1, 1, -1)

        if cond_denoising_model is not None:
            # Compute conditional rate
            R_t_cond = (
                xt_is_mask * pt_x1_probs_cond * ((1 + stochasticity * t) / (1 - t))
            )  # (B, D, S)

            # Same as in unconditional case above:
            # When fixing the pads, do not allow unmasking to padded states by setting
            # the unmasking rates for transitions going to padded states to zero
            if pad_idx is not None:
                R_t_cond *= 1 - pad_one_hot.view(1, 1, -1)

        if do_purity_sampling:
            # Get purity weight for each dimension for each batch point
            # Only consider dimensions that are currently masked to be eligible for unmasking
            masked_logits = (
                logits * (xt == mask_idx).view(B, D, 1).float()
                + -1e9 * (xt != mask_idx).view(B, D, 1).float()
            )
            # purity_weights: the value of the highest predicted prob at that dimension
            max_masked_logits = torch.max(masked_logits, dim=-1)[0]  # (B, D)
            purity_weights = torch.softmax(
                max_masked_logits / purity_temp, dim=-1
            )  # (B, D)
            # Dimensions with more masks will be upweighted
            R_t *= purity_weights.view(B, D, 1) * torch.sum(
                xt_is_mask, dim=(1, 2)
            ).view(B, 1, 1)
            if cond_denoising_model is not None:
                # Modify conditional rates with purity weights
                masked_logits_cond = (
                    logits_cond * (xt == mask_idx).view(B, D, 1).float()
                    + -1e9 * (xt != mask_idx).view(B, D, 1).float()
                )
                # purity_weights: the value of the highest predicted prob at that dimension
                max_masked_logits_cond = torch.max(masked_logits_cond, dim=-1)[
                    0
                ]  # (B, D)
                purity_weights_cond = torch.softmax(
                    max_masked_logits_cond / purity_temp, dim=-1
                )  # (B, D)
                R_t_cond *= purity_weights_cond.view(B, D, 1) * torch.sum(
                    xt_is_mask, dim=(1, 2)
                ).view(B, 1, 1)

        # When the current state is not a mask, compute rates for remasking
        # Only makes a difference when stochasticity > 0
        remask_rates = (1 - xt_is_mask) * mask_one_hot.view(1, 1, -1) * stochasticity

        # When fixing the pads, do not allow masking of padded states by setting
        # the masking rate for transitions going out of padded states to zero
        if pad_idx is not None:
            xt_is_pad = (xt == pad_idx).view(B, D, 1).float()
            remask_rates *= 1 - xt_is_pad

        # When fixing parts of the inputs (e.g. inpainting), do not allow masking
        # of the fixed states by setting the masking rates for transitions going
        # out of fixed states to zero
        # Since these positions are already unmasked from the start
        # this will prevent them from being changed even when stochasticity > 0
        if x1_cond is not None:
            remask_rates *= 1 - xt_is_fixed

        R_t += remask_rates

        # Perform predictor guidance by adjusting the unconditional rates
        log_prob_xt_step = None
        if predictor_log_prob is not None:
            if return_trajectory:
                # Request log_prob_xt when tracking trajectory
                R_t, log_prob_xt_step = get_guided_rates(
                    predictor_log_prob,
                    xt,
                    t,
                    R_t,
                    S,
                    use_tag=use_tag,
                    guide_temp=guide_temp,
                    verbose=verbose,
                    return_log_prob_xt=True,
                )
            else:
                R_t = get_guided_rates(
                    predictor_log_prob,
                    xt,
                    t,
                    R_t,
                    S,
                    use_tag=use_tag,
                    guide_temp=guide_temp,
                    verbose=verbose,
                )

        if return_trajectory and step_counter % save_every_n_step == 0:
            xt_history.append(xt.clone())
            t_history.append(float(t))
            if log_prob_xt_step is not None:
                log_prob_xt_history.append(log_prob_xt_step.clone())

        # Perform predictor-free guidance by using both the unconditional and conditional rates
        if cond_denoising_model is not None:
            # First add the remask rates to the conditional rates
            # Note the remask rate is the same for unconditional and conditional
            R_t_cond += remask_rates
            # Perform rate adjustment, note that we scale by the inverse temperature
            # If inverse_guide_temp = 0 (guide_temp = inf), equivalent to unconditional
            # If inverse_guide_temp = 1, (guide_temp = 1), equivalent to conditional
            inverse_guide_temp = 1 / guide_temp
            R_t = torch.exp(
                inverse_guide_temp * torch.log(R_t_cond + eps)
                + (1 - inverse_guide_temp) * torch.log(R_t + eps)
            )

        # Set the diagonal of the rates to negative row sum
        R_t.scatter_(-1, xt[:, :, None], 0.0)
        R_t.scatter_(-1, xt[:, :, None], (-R_t.sum(dim=-1, keepdim=True)))

        # Get probabilities
        step_probs = (R_t * dt).clamp(min=0.0, max=1.0)
        step_probs.scatter_(-1, xt[:, :, None], 0.0)
        step_probs.scatter_(
            -1,
            xt[:, :, None],
            (1.0 - torch.sum(step_probs, dim=-1, keepdim=True)).clamp(min=0.0),
        )
        step_probs = torch.clamp(step_probs, min=0.0, max=1.0)

        # Sample the next xt from the transition probabilities
        xt = torch.distributions.Categorical(step_probs).sample()  # [B, L]
        t += dt

        if t > max_t:
            break

        # Track trajectory
        step_counter += 1

    # For any state that is still masked, take the argmax of the logits
    # of the final xt
    xt_is_mask = (xt == mask_idx).view(B, D).float()
    if verbose:
        print(f"Mask tokens after the last sampling step: {torch.where(xt_is_mask)}")
    logits = denoising_model(xt, t * torch.ones((B,), device=device))  # (B, D, S)
    if cond_denoising_model is not None:
        logits_cond = cond_denoising_model(xt, t * torch.ones((B,), device=device))
        logits = inverse_guide_temp * logits_cond + (1 - inverse_guide_temp) * logits
    if predictor_log_prob is not None:
        prob = F.softmax(logits, dim=-1)
        prob = get_guided_rates(
            predictor_log_prob,
            xt,
            t,
            prob,
            S,
            use_tag=use_tag,
            guide_temp=guide_temp,
        )
        logits = torch.log(prob)
    xt = torch.argmax(logits, dim=-1) * xt_is_mask + xt * (1 - xt_is_mask)

    # Save final state if tracking trajectory
    if return_trajectory:
        xt_history.append(xt.clone())
        t_history.append(1.0)
        if predictor_log_prob is not None:
            # Get the log probability of the final xt
            _, log_prob_xt_final = get_guided_rates(
                predictor_log_prob,
                xt,
                t,
                prob,
                S,
                use_tag=use_tag,
                guide_temp=guide_temp,
                return_log_prob_xt=True,
                verbose=verbose,
            )
            log_prob_xt_history.append(log_prob_xt_final.clone())
    final_samples = xt.detach().cpu().numpy()

    if return_trajectory:
        # Stack trajectory tensors: [num_time_steps, batch_size, D]
        xt_history_tensor = (
            torch.stack(xt_history, dim=0)
            if xt_history
            else torch.empty((0, B, D), device=device, dtype=xt.dtype)
        )

        result: Dict[str, Any] = {
            "samples": final_samples,
            "xt_history": xt_history_tensor,
            "t_history": t_history,
        }
        if predictor_log_prob is not None and log_prob_xt_history:
            # Stack log prob tensors: [num_time_steps, batch_size]
            log_prob_xt_history_tensor = torch.stack(log_prob_xt_history, dim=0)
            result["log_prob_xt_history"] = log_prob_xt_history_tensor
        return result
    else:
        return final_samples


