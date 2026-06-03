import torch
import torch.nn.functional as F
from tqdm import tqdm
from pdg.utils import flow_matching_sampling
from pdg.utils.fm_utils import flow_matching_sampling_masking_gillespie_step
from esm.sdk.api import ESMProtein, LogitsConfig, GenerationConfig, FunctionAnnotation
from esm.models.esm3 import ESM3
from typing import cast, Tuple, List
from enum import Enum
class STEPS_CONFIG(Enum):
    ESM = "esm"
    ALL = "all"
    FIXED = "fixed"
    CUSTOM = "custom"
    GILLESPIE = "gillespie"


def esm1_class_guide_seq(
    model,
    classifier,
    target_class: Tuple[int, int],
    masked_sequences: List[str],
    dt=None,
    x1_temp=0.7,
    stochasticity=0.0,
    guide_temp=1.0,
    use_tag=True,
    max_steps=False,
    batch_size=4,
    **kwargs,
):
    """
    Main entry function for flow-matching sampling of ESM for inverse folding
    Wrapper function for sampling ESM inverse folding with rate matrix

    Returns:
        proteins (List[ESMProtein])
        tokens (List[torch.tensor])
    """
    model = cast(ESM3, model)
    tokenized_seqs = [model.tokenizers.sequence.tokenize(seq) for seq in masked_sequences]
    # TODO: make this batched using the padding frequency dictionary
    sampled_sequences = []

    # Define wrapper denoising function that works for a batch
    denoising_model_func_raw = lambda xt, t: model.forward(sequence_tokens=xt).sequence_logits[..., :model.tokenizers.sequence.vocab_size] # to get rid of the extra logits at index 34-63

    def denoising_model_func(xt, t):
        xt[:, 0] = 0  # Set first position to <cls>
        xt[:, -1] = 2  # Set last position to <eos>
        logits = denoising_model_func_raw(xt, t)
        logits[:, 0, 0] = 0.0  # Set <cls> to 0
        logits[:, 0, 1:] = -float("inf")  # Mask out rest
        logits[:, -1, 0] = 0.0  # Set <eos> to 0
        logits[:, -1, 1:] = -float("inf")  # Mask out rest
        logits[:, 1:-1, 0:4] = -float("inf")  # Mask out special tokens
        logits[:, 1:-1, 24:] = -float("inf")  # Mask out <mask> and non-standard amino acids
        return logits
    
    esm1b_vocab = classifier.embed.esm1b_alphabet.tok_to_idx
    esm3_vocab = model.tokenizers.sequence.get_vocab()
    # esm3_to_esm1b_tokens_A1L = torch.zeros((len(esm1b_vocab), 64)) # 64 is the logits output, not the alphabet
    # A1 is alphabet size of esm1b, A3 is alphabet size of esm3, L was 64, size of the defaults esm3 outputs
    esm3_to_esm1b_tokens_A1A3 = torch.zeros((len(esm1b_vocab), len(esm3_vocab))) # 64 is the logits output, not the alphabet
    for token in esm1b_vocab:
        if token in esm3_vocab:
            esm3_to_esm1b_tokens_A1A3[esm1b_vocab[token], esm3_vocab[token]] = 1
    esm3_to_esm1b_tokens_A1A3 = esm3_to_esm1b_tokens_A1A3.to(model.device)

    one_hot_to_idx_A11 = torch.arange(len(esm1b_vocab)).unsqueeze(0).float()
    one_hot_to_idx_A11 = one_hot_to_idx_A11.to(model.device).T

    def predictor_log_prob(xt_BSA3, t): # batch, sequence, logits=dim-64 (not alphabet=dim-33)
        # just for checking, manually convert the sequence
        # xt_SA3 = xt_BSA3[0].clone().detach() # only one sequence per batch right now
        # xt_SA3 = xt_SA3[1:-1]  # Remove special tokens
        # seq = model.tokenizers.sequence.decode(torch.argmax(xt_SA3, dim=1))
        # seq = seq.replace(" ", "") # Remove spaces from esm3 tokenizer output
        # # print(seq.replace("<mask>", "-"))
        # manual_seq = classifier.esm1b_embed.esm1b_tokenizer([seq]).to(xt_SA3.device)

        # convert in a differentiable way
        xt_RA3 = xt_BSA3.flatten(0, 1) # residue is batch * sequence
        xt_RA1 = (xt_RA3 @ esm3_to_esm1b_tokens_A1A3.T)
        mat_seq_R = (xt_RA1 @ one_hot_to_idx_A11).squeeze(1)
        mat_seq = mat_seq_R.view(xt_BSA3.shape[0], xt_BSA3.shape[1])
        mat_seq = mat_seq[:, :-1] # Remove eos for esm1b
        # assert torch.all(manual_seq == mat_seq), f"Expected {seq}, but got {mat_seq}"

        xt_BSA1 = xt_RA1.view(xt_BSA3.shape[0], xt_BSA3.shape[1], len(esm1b_vocab)).to(xt_BSA3.device)
        xt_BSA1 = xt_BSA1[:, :-1, :] # Remove eos for esm1b
        preds_LBC = classifier(xt_BSA1, t) 
        preds_B = preds_LBC[target_class[0]][:, target_class[1]] # second zero because only one sequence per batch
        return preds_B

    # Call fm_utils sampling
    for seq in tokenized_seqs:
        dt = (1 / max(len(seq) // 8, 1)) if dt is None else dt
        sampled_seq = flow_matching_sampling(
            num_samples=1,
            denoising_model=denoising_model_func,
            # S=64,
            S=33,
            # S=21,
            D=len(seq) + 2, # for <cls> and <eos> in esm3, need to tokenize first so <mask> is 1 token instead of 6
            device=model.device,
            dt=dt,
            mask_idx=model.tokenizers.sequence.mask_token_id,
            pad_idx=model.tokenizers.sequence.pad_token_id,
            batch_size=batch_size,
            stochasticity=stochasticity,
            x1_temp=x1_temp,
            predictor_log_prob=predictor_log_prob,
            # predictor_log_prob=(lambda xt, t: torch.zeros((xt.shape[0],), requires_grad=True).to(xt.device)),
            # predictor_log_prob=(lambda xt, t: 0 * xt.sum(dim=2).sum(dim=1)),
            # predictor_log_prob=None,
            guide_temp=guide_temp,
            use_tag=use_tag,
            **kwargs,
        )

        if torch.any(torch.tensor(sampled_seq) == 32):
            raise ValueError("Mask token found in the sampled sequence after FM end!")
        protein_sequence = model.tokenizers.sequence.decode(torch.tensor(sampled_seq[0, 1:-1]).int()) # shave off register tokens
        sampled_sequences.append(protein_sequence)
        
    return sampled_sequences


def esm3_class_guide_seq(
    model,
    classifier,
    target_class: Tuple[int, int], # (level of class, class index)
    masked_sequences: List[str],
    dt=None,
    x1_temp=0.7,
    stochasticity=0.0,
    guide_temp=1.0,
    use_tag=True,
    batch_size=4,
    save_paths=True,
    save_logits=True,
    num_classes=None,
    steps_strategy="esm",
    num_steps=None,
    contrast=False,
    verbose=False,
    unconditional=False,
    keywords=None,
    **kwargs,
):
    """
    Main entry function for flow-matching sampling of ESM for inverse folding
    Wrapper function for sampling ESM inverse folding with rate matrix

    Returns:
        proteins (List[ESMProtein])
        tokens (List[torch.tensor])
    """
    if steps_strategy == STEPS_CONFIG.GILLESPIE:
        assert not use_tag, "Gillespie sampling does not support tag atm"
    model = cast(ESM3, model)
    if unconditional:
        assert num_classes is not None, "num_classes must be provided if unconditional sampling is used so dummy classifier can be created"
    if steps_strategy == STEPS_CONFIG.FIXED:
        assert num_steps is not None, "num_steps must be provided if steps_strategy is fixed"
    if steps_strategy == STEPS_CONFIG.CUSTOM:
        assert dt is not None, "dt must be provided if steps_strategy is custom"
    # classifier = cast(FullEnsembleClassifier, classifier)
    tokenized_seqs = [model.tokenizers.sequence(seq)["input_ids"] for seq in masked_sequences]
    # TODO: make this batched using the padding frequency dictionary
    sampled_sequences = []
    if save_paths:
        sampled_paths = []
    if save_logits:
        logits_px = []
        logits_pyx = []

    # Define wrapper denoising function that works for a batch
    # denoising_model_func_raw = lambda xt, t: model.forward(sequence_tokens=xt).sequence_logits[..., :model.tokenizers.sequence.vocab_size] # to get rid of the extra logits at index 34-63
    if keywords is not None:
        seq_len = masked_sequences[0].count("<mask>")
        function_annotation = [FunctionAnnotation(label=kw, start=1, end=seq_len) for kw in keywords]
        function_tokens = model.tokenizers.function.tokenize(function_annotation, seqlen=seq_len)
        function_token_ids = model.tokenizers.function.encode(function_tokens)
        denoising_model_func_raw = lambda xt, t: model.forward(
            sequence_tokens=xt,
            function_tokens=torch.tile(function_token_ids.unsqueeze(0), (xt.shape[0], 1)).to(model.device)
        )
    else:
        denoising_model_func_raw = lambda xt, t: model.forward(sequence_tokens=xt)

    def denoising_model_func(xt_BD, t, save_logits=save_logits, return_all=False):
        xt_BD[:, 0] = 0  # Set first position to <cls>
        xt_BD[:, -1] = 2  # Set last position to <eos>
        if save_paths:
            # protein_sequence = model.tokenizers.sequence.decode(torch.tensor(xt.squeeze()[1:-1]).int()) # shave off register tokens
            protein_sequence = model.tokenizers.sequence.decode(xt_BD[0][1:-1].detach().clone().int()) # shave off register tokens
            protein_sequence = protein_sequence.replace(" ", "") # Remove spaces from esm3 tokenizer output
            sampled_paths[-1].append(protein_sequence)
        outputs = denoising_model_func_raw(xt_BD, t)
        logits_BSA = outputs.sequence_logits
        logits_BSA[:, 0, 0] = 0.0  # Set <cls> to 0
        logits_BSA[:, 0, 1:] = -float("inf")  # Mask out rest
        logits_BSA[:, -1, 2] = 0.0  # Set <eos> to 0
        logits_BSA[:, -1, :2] = -float("inf")  # Mask out rest
        logits_BSA[:, -1, 3:] = -float("inf")  # Mask out rest
        logits_BSA[:, 1:-1, 0:4] = -float("inf")  # Mask out special tokens
        logits_BSA[:, 1:-1, 24:] = -float("inf")  # Mask out <mask> and non-standard amino acids; for reference <mask> is 32 and <pad> is 1
        if save_logits:
            logits_px[-1].append(logits_BSA[0].detach().clone().cpu().squeeze()) # Only add the logits for the current sequence
        if return_all:
            return outputs
        return logits_BSA

    def batched_denoising_model_func(x_PD, save_logits=save_logits): # proteins, dimension (sequence length)
        logits = []
        embeds = []
        for i in range(0, x_PD.shape[0], batch_size):
            x_BD = x_PD[i:i+batch_size]
            with torch.no_grad():
                outputs = denoising_model_func(x_BD, 0, save_logits, return_all=True)
            logits.append(outputs.sequence_logits.detach().clone().cpu())
            embeds.append(outputs.embeddings.detach().clone().cpu())
        logits_PDA = torch.cat(logits, dim=0)
        embeds_PDH = torch.cat(embeds, dim=0)
        return logits_PDA, embeds_PDH
    
    def predictor_log_prob(xt_BSA3, t, save_logits=save_logits): # batch, sequence, logits=dim-64 (not alphabet=dim-33)
        if unconditional: # hacky way to do unconditional sampling
            zeros = torch.zeros((num_classes,), requires_grad=True).to(xt_BSA3.device)
            if xt_BSA3.ndim == 3:
                preds_BC = torch.einsum("bsa,c->bc", xt_BSA3, zeros)
            elif xt_BSA3.ndim == 2:
                xt_BE = xt_BSA3 # this is coming from gillespie and is actually the batch of protein embeddings
                preds_BC = torch.einsum("be,c->bc", xt_BE, zeros)
            if save_logits:
                if xt_BSA3.ndim == 3: # don't have real saving for this yet, just store all zeros
                    logits_pyx[-1].append(preds_BC[0].detach().clone().cpu().squeeze())
                elif xt_BSA3.ndim == 2:
                    preds_LBC = classifier.forward_embedded(xt_BE, t=t) # actual logits for the sampling
                    preds_C_actual = preds_LBC[target_class[0]][0].detach().clone().cpu().squeeze()
                    logits_pyx[-1].append(preds_C_actual)
                    if verbose: print(f"Current Class Prob: {torch.exp(preds_C_actual[target_class[1]])}")
            preds_B = preds_BC[:, target_class[1]]
            return preds_B
        elif steps_strategy == STEPS_CONFIG.GILLESPIE:
            xt_BH = xt_BSA3 # input is actually the batch of protein embeddings
            with torch.no_grad():
                preds_LBC = classifier.forward_embedded(xt_BH, t=t)
            for i in range(len(preds_LBC)):
                preds_LBC[i] = F.log_softmax(preds_LBC[i] / guide_temp, dim=-1)
        elif use_tag:
            preds_LBC = classifier.forward_one_hot(xt_BSA3, t=t) 
        else:
            xt_BS = xt_BSA3 # if not using tag, you actually just get the tokenized sequence
            with torch.no_grad():
                preds_LBC = classifier.forward_tokenized(xt_BS.long(), t=t) # and we can conver to long since no need for gradients
        preds_B = preds_LBC[target_class[0]][:, target_class[1]] # second zero because only one sequence per batch
        if verbose: print(f"Current Class Prob: {torch.exp(preds_B)}")
        if save_logits:
            logits_pyx[-1].append(preds_LBC[target_class[0]][0].detach().clone().cpu().squeeze())
        if contrast:
            contrast_pred_B = preds_LBC[target_class[0]][:, 0] # zero is the non-enzyme class
            preds_B = preds_B - contrast_pred_B
        return preds_B

    # Call fm_utils sampling
    for seq in tokenized_seqs:
        if save_paths:
            sampled_paths.append([])
        if save_logits:
            logits_px.append([])
            logits_pyx.append([])
        if isinstance(steps_strategy, str):
            steps_strategy = STEPS_CONFIG[steps_strategy]
        if steps_strategy != STEPS_CONFIG.GILLESPIE:
            if steps_strategy == STEPS_CONFIG.ESM:
                dt = (1 / max(len(seq) // 8, 1))
            elif steps_strategy == STEPS_CONFIG.ALL:
                dt = (1 / len(seq))
            elif steps_strategy == STEPS_CONFIG.FIXED:
                dt = (1 / num_steps)
            elif steps_strategy == STEPS_CONFIG.CUSTOM:
                dt = dt
            else:
                assert dt is not None, "dt must be provided if steps_strategy is None"
            
            
            sampled_seq = flow_matching_sampling(
                num_samples=1,
                denoising_model=denoising_model_func,
                S=64,
                D=len(seq),
                device=model.device,
                dt=dt,
                mask_idx=model.tokenizers.sequence.mask_token_id,
                pad_idx=model.tokenizers.sequence.pad_token_id,
                batch_size=batch_size,
                stochasticity=stochasticity,
                x1_temp=x1_temp,
                predictor_log_prob=predictor_log_prob,
                guide_temp=guide_temp,
                use_tag=use_tag,
                **kwargs,
            )
        else: # Use Gillespie
            mask_idx = model.tokenizers.sequence.mask_token_id
            xt = torch.Tensor(seq).long()
            pbar = tqdm(total=len(seq) - 2, desc=f"Gillespie sampling")
            # break_ct = 0
            while not torch.all(xt[1:-1] != mask_idx):
                # xt, t = flow_matching_sampling_masking_gillespie_step(
                xt = flow_matching_sampling_masking_gillespie_step(
                    xt=xt,
                    # t=t,
                    batched_esm_forward=batched_denoising_model_func,
                    device=model.device,
                    mask_tok=mask_idx,
                    x1_temp=x1_temp,
                    predictor_log_prob=predictor_log_prob,
                    guide_temp=guide_temp,
                    use_tag=use_tag,
                    stochasticity=stochasticity,
                    save_logits=save_logits,
                )
                xt = torch.tensor(xt)
                # pbar.set_description(f"Gillespie sampling t={t.item()}")
                progress = (xt[1:-1] != mask_idx).sum()
                pbar.update(progress.item() - pbar.n)
                # break_ct += 1
                # if break_ct == 10:
                #     break
            sampled_seq = xt.unsqueeze(0) # add batch dimension like the other sampling method requires
        # if torch.any(torch.tensor(sampled_seq) == 32):
        #     raise ValueError("Mask token found in the sampled sequence after FM end!")
        protein_sequence = model.tokenizers.sequence.decode(torch.tensor(sampled_seq[0, 1:-1]).int()) # shave off register tokens
        protein_sequence = protein_sequence.replace(" ", "") # Remove spaces from esm3 tokenizer output
        sampled_sequences.append(protein_sequence)
        if save_paths:
            sampled_paths[-1].append(protein_sequence)
        
    outputs = [sampled_sequences]
    if save_paths:
        outputs.append(sampled_paths)
    if save_logits:
        logits_px = [torch.stack(logits).squeeze() for logits in logits_px]
        logits_pyx = [torch.stack(logits).squeeze() for logits in logits_pyx]
        outputs.append(logits_px)
        outputs.append(logits_pyx)
    if len(outputs) == 1:
        return sampled_sequences
    else:
        return outputs


def esm3_lora_sampling(
    model,
    masked_sequences: List[str],
    save_paths=True,
    save_logits=True,
    **kwargs,
):
    """
    Main entry function for flow-matching sampling of ESM for inverse folding
    Wrapper function for sampling ESM inverse folding with rate matrix

    Returns:
        proteins (List[ESMProtein])
        tokens (List[torch.tensor])
    """
    tokenized_seqs = model.tokenizer(masked_sequences, return_tensors="pt", padding="longest")["input_ids"]
    assert torch.all(tokenized_seqs != model.tokenizer.pad_token_id), "All sequences must be of the same length for LoRA sampling"
    tokenized_seqs = tokenized_seqs.to(model.device)
    n_seq = tokenized_seqs.shape[0]

    sampled_sequences = []
    if save_paths:
        sampled_paths = [[] for _ in range(n_seq)]
    if save_logits:
        logits_px = [[] for _ in range(n_seq)]
        logits_pyx = [[] for _ in range(n_seq)]

    def denoising_model_func(xt_BS):
        xt_BS[:, 0] = 0  # Set first position to <cls>
        xt_BS[:, -1] = 2  # Set last position to <eos>
        if save_paths:
            # protein_sequence = model.tokenizers.sequence.decode(torch.tensor(xt.squeeze()[1:-1]).int()) # shave off register tokens
            protein_sequences = model.tokenizer.batch_decode(xt_BS.detach().clone().int()) # shave off register tokens
            protein_sequences = [seq.replace(" ", "") for seq in protein_sequences] # Remove spaces from esm3 tokenizer output
            for i in range(n_seq):
                sampled_paths[i].append(protein_sequences[i])
        # these are really logp_xtilde_g_x_BSA
        logits_BSA = model.forward_padded_tokenized(xt_BS)
        # logits_BSA = torch.full((xt_BS.shape[0], xt_BS.shape[1], 64), -float("inf"), device=xt_BS.device) # 64 is the logits output, not the alphabet
        # logits_BSA[:, :, 4:24] = logp_x_BSA # shift by 4 to account for special tokens
        logits_BSA[:, 0, 0] = 0.0  # Set <cls> to 0
        logits_BSA[:, 0, 1:] = -float("inf")  # Mask out rest
        logits_BSA[:, -1, 2] = 0.0  # Set <eos> to 0
        # logits_BSA[:, -1, :2] = -float("inf")  # Mask out rest
        # logits_BSA[:, -1, 3:] = -float("inf")  # Mask out rest
        # logits_BSA[:, 1:-1, 0:4] = -float("inf")  # Mask out special tokens
        # logits_BSA[:, 1:-1, 24:] = -float("inf")  # Mask out <mask> and non-standard amino acids; for reference <mask> is 32 and <pad> is 1
        if save_logits:
            for i in range(n_seq):
                logits_px[i].append(logits_BSA[i].detach().clone().cpu().squeeze())
        return logits_BSA

    mask_idx = model.tokenizer.mask_token_id
    xt_BS = tokenized_seqs.long()
    for t in tqdm(range(len(xt_BS[0]) - 2), desc=f"MBG Sampling"):
        logp_x_BSA = denoising_model_func(xt_BS)
        # select a random masked position
        logp_i_g_y_xt_BS = torch.where(xt_BS == mask_idx, torch.zeros_like(xt_BS).float(), torch.tensor(-float("inf")).to(xt_BS.device))
        positions_to_unmask_B = torch.multinomial(torch.exp(logp_i_g_y_xt_BS), 1).squeeze(1)
        positions_to_unmask_B1A = torch.tile(positions_to_unmask_B[:, None, None], (1, 1, logp_x_BSA.shape[2]))
        logp_BA = torch.gather(logp_x_BSA, 1, positions_to_unmask_B1A).squeeze(1)
        sampled_mutations_B = torch.multinomial(torch.exp(logp_BA), 1).squeeze(1)
        xt_BS.scatter_(1, positions_to_unmask_B[:, None], sampled_mutations_B[:, None])
    sampled_seq = xt_BS
    protein_sequences = model.tokenizer.batch_decode(sampled_seq.detach().clone().int()) # shave off register tokens
    protein_sequences = [seq.replace(" ", "") for seq in protein_sequences] # Remove spaces from esm3 tokenizer output
    sampled_sequences.extend(protein_sequences)
    for i in range(n_seq):
        sampled_sequences[i] = sampled_sequences[i].replace("<cls>", "").replace("<eos>", "")
    if save_paths:
        for i in range(n_seq):
            sampled_paths[i].append(protein_sequences[i])
    outputs = [sampled_sequences]
    if save_paths:
        outputs.append(sampled_paths)
    if save_logits:
        logits_px = [torch.stack(logits).squeeze() for logits in logits_px]
        outputs.append(logits_px)
    if len(outputs) == 1:
        return sampled_sequences
    else:
        return outputs


def esm3_class_combined_guide_seq(
    model,
    classifier,
    target_class: Tuple[int, int], # (level of class, class index)
    masked_sequences: List[str],
    dt=None,
    x1_temp=0.7,
    stochasticity=0.0,
    guide_temp=1.0,
    use_tag=True,
    batch_size=4,
    save_paths=True,
    save_logits=True,
    num_classes=None,
    steps_strategy="esm",
    num_steps=None,
    contrast=False,
    verbose=False,
    unconditional=False,
    keywords=None,
    **kwargs,
):
    """
    Main entry function for flow-matching sampling of ESM for inverse folding
    Wrapper function for sampling ESM inverse folding with rate matrix

    Returns:
        proteins (List[ESMProtein])
        tokens (List[torch.tensor])
    """
    if steps_strategy != STEPS_CONFIG.GILLESPIE.name:
        raise NotImplementedError("Combined guide only implemented for Gillespie sampling right now")
    model = cast(ESM3, model)
    if unconditional:
        assert num_classes is not None, "num_classes must be provided if unconditional sampling is used so dummy classifier can be created"
    if steps_strategy == STEPS_CONFIG.FIXED:
        assert num_steps is not None, "num_steps must be provided if steps_strategy is fixed"
    if steps_strategy == STEPS_CONFIG.CUSTOM:
        assert dt is not None, "dt must be provided if steps_strategy is custom"
    # classifier = cast(FullEnsembleClassifier, classifier)
    tokenized_seqs = [model.tokenizers.sequence(seq)["input_ids"] for seq in masked_sequences]
    # TODO: make this batched using the padding frequency dictionary
    sampled_sequences = []
    if save_paths:
        sampled_paths = []
    if save_logits:
        logits_px = []
        logits_pyx = []

    # Define wrapper denoising function that works for a batch
    # denoising_model_func_raw = lambda xt, t: model.forward(sequence_tokens=xt).sequence_logits[..., :model.tokenizers.sequence.vocab_size] # to get rid of the extra logits at index 34-63
    if keywords is not None:
        seq_len = masked_sequences[0].count("<mask>")
        function_annotation = [FunctionAnnotation(label=kw, start=1, end=seq_len) for kw in keywords]
        function_tokens = model.tokenizers.function.tokenize(function_annotation, seqlen=seq_len)
        function_token_ids = model.tokenizers.function.encode(function_tokens)
        denoising_model_func_raw = lambda xt, t: model.forward(
            sequence_tokens=xt,
            function_tokens=torch.tile(function_token_ids.unsqueeze(0), (xt.shape[0], 1)).to(model.device)
        )
    else:
        denoising_model_func_raw = lambda xt, t: model.forward(sequence_tokens=xt)

    def denoising_model_func(xt_BD, t, save_logits=save_logits, return_all=False):
        xt_BD[:, 0] = 0  # Set first position to <cls>
        xt_BD[:, -1] = 2  # Set last position to <eos>
        if save_paths:
            # protein_sequence = model.tokenizers.sequence.decode(torch.tensor(xt.squeeze()[1:-1]).int()) # shave off register tokens
            protein_sequence = model.tokenizers.sequence.decode(xt_BD[0][1:-1].detach().clone().int()) # shave off register tokens
            protein_sequence = protein_sequence.replace(" ", "") # Remove spaces from esm3 tokenizer output
            sampled_paths[-1].append(protein_sequence)
        outputs = denoising_model_func_raw(xt_BD, t)
        logits_BSA = outputs.sequence_logits
        logits_BSA[:, 0, 0] = 0.0  # Set <cls> to 0
        logits_BSA[:, 0, 1:] = -float("inf")  # Mask out rest
        logits_BSA[:, -1, 2] = 0.0  # Set <eos> to 0
        logits_BSA[:, -1, :2] = -float("inf")  # Mask out rest
        logits_BSA[:, -1, 3:] = -float("inf")  # Mask out rest
        logits_BSA[:, 1:-1, 0:4] = -float("inf")  # Mask out special tokens
        logits_BSA[:, 1:-1, 24:] = -float("inf")  # Mask out <mask> and non-standard amino acids; for reference <mask> is 32 and <pad> is 1
        if save_logits:
            logits_px[-1].append(logits_BSA[0].detach().clone().cpu().squeeze()) # Only add the logits for the current sequence
        if return_all:
            return outputs
        return logits_BSA

    def batched_denoising_model_func(x_PD, save_logits=save_logits): # proteins, dimension (sequence length)
        logits = []
        embeds = []
        for i in range(0, x_PD.shape[0], batch_size):
            x_BD = x_PD[i:i+batch_size]
            with torch.no_grad():
                outputs = denoising_model_func(x_BD, 0, save_logits, return_all=True)
            logits.append(outputs.sequence_logits.detach().clone().cpu())
            embeds.append(outputs.embeddings.detach().clone().cpu())
        logits_PDA = torch.cat(logits, dim=0)
        embeds_PDH = torch.cat(embeds, dim=0)
        return logits_PDA, embeds_PDH
    
    def predictor_log_prob(xt_BSA3, t, save_logits=save_logits): # batch, sequence, logits=dim-64 (not alphabet=dim-33)d
        xt_BH = xt_BSA3 # input is actually the batch of protein embeddings
        with torch.no_grad():
            preds_LBC = classifier.forward_embedded(xt_BH, t=t)
        # for i in range(len(preds_LBC)):
        #     preds_LBC[i] = F.log_softmax(preds_LBC[i] / guide_temp, dim=-1)
        preds_B = preds_LBC[target_class[0]][:, target_class[1]] # second zero because only one sequence per batch
        if verbose: print(f"Current Class Prob: {torch.exp(preds_B)}")
        if save_logits:
            logits_pyx[-1].append(preds_LBC[target_class[0]][0].detach().clone().cpu().squeeze())
        if contrast:
            contrast_pred_B = preds_LBC[target_class[0]][:, 0] # zero is the non-enzyme class
            preds_B = preds_B - contrast_pred_B
        return preds_B

    # Call fm_utils sampling
    for seq in tokenized_seqs:
        if save_paths:
            sampled_paths.append([])
        if save_logits:
            logits_px.append([])
            logits_pyx.append([])
        if isinstance(steps_strategy, str):
            steps_strategy = STEPS_CONFIG[steps_strategy]
        if steps_strategy != STEPS_CONFIG.GILLESPIE:
            if steps_strategy == STEPS_CONFIG.ESM:
                dt = (1 / max(len(seq) // 8, 1))
            elif steps_strategy == STEPS_CONFIG.ALL:
                dt = (1 / len(seq))
            elif steps_strategy == STEPS_CONFIG.FIXED:
                dt = (1 / num_steps)
            elif steps_strategy == STEPS_CONFIG.CUSTOM:
                dt = dt
            else:
                assert dt is not None, "dt must be provided if steps_strategy is None"
            
            
            sampled_seq = flow_matching_sampling(
                num_samples=1,
                denoising_model=denoising_model_func,
                S=64,
                D=len(seq),
                device=model.device,
                dt=dt,
                mask_idx=model.tokenizers.sequence.mask_token_id,
                pad_idx=model.tokenizers.sequence.pad_token_id,
                batch_size=batch_size,
                stochasticity=stochasticity,
                x1_temp=x1_temp,
                predictor_log_prob=predictor_log_prob,
                guide_temp=guide_temp,
                use_tag=use_tag,
                **kwargs,
            )
        else: # Use Gillespie
            mask_idx = model.tokenizers.sequence.mask_token_id
            xt = torch.Tensor(seq).long()
            pbar = tqdm(total=len(seq) - 2, desc=f"Gillespie sampling")
            # break_ct = 0
            while not torch.all(xt[1:-1] != mask_idx):
                # xt, t = flow_matching_sampling_masking_gillespie_step(
                xt = flow_matching_sampling_masking_gillespie_step(
                    xt=xt,
                    # t=t,
                    batched_esm_forward=batched_denoising_model_func,
                    device=model.device,
                    mask_tok=mask_idx,
                    x1_temp=x1_temp,
                    predictor_log_prob=predictor_log_prob,
                    guide_temp=guide_temp,
                    use_tag=use_tag,
                    stochasticity=stochasticity,
                    save_logits=save_logits,
                )
                xt = torch.tensor(xt)
                # pbar.set_description(f"Gillespie sampling t={t.item()}")
                progress = (xt[1:-1] != mask_idx).sum()
                pbar.update(progress.item() - pbar.n)
                # break_ct += 1
                # if break_ct == 10:
                #     break
            sampled_seq = xt.unsqueeze(0) # add batch dimension like the other sampling method requires
        # if torch.any(torch.tensor(sampled_seq) == 32):
        #     raise ValueError("Mask token found in the sampled sequence after FM end!")
        protein_sequence = model.tokenizers.sequence.decode(torch.tensor(sampled_seq[0, 1:-1]).int()) # shave off register tokens
        protein_sequence = protein_sequence.replace(" ", "") # Remove spaces from esm3 tokenizer output
        sampled_sequences.append(protein_sequence)
        if save_paths:
            sampled_paths[-1].append(protein_sequence)
        
    outputs = [sampled_sequences]
    if save_paths:
        outputs.append(sampled_paths)
    if save_logits:
        logits_px = [torch.stack(logits).squeeze() for logits in logits_px]
        logits_pyx = [torch.stack(logits).squeeze() for logits in logits_pyx]
        outputs.append(logits_px)
        outputs.append(logits_pyx)
    if len(outputs) == 1:
        return sampled_sequences
    else:
        return outputs

def esm3_single_class_guide_seq(
    model,
    classifier,
    target_class: Tuple[int, int], # (level of class, class index)
    masked_sequences: List[str],
    dt=None,
    x1_temp=0.7,
    stochasticity=0.0,
    guide_temp=1.0,
    use_tag=True,
    batch_size=4,
    save_paths=True,
    save_logits=True,
    num_classes=None,
    steps_strategy="esm",
    num_steps=None,
    contrast=False,
    verbose=False,
    unconditional=False,
    keywords=None,
    **kwargs,
):
    """
    Main entry function for flow-matching sampling of ESM for inverse folding
    Wrapper function for sampling ESM inverse folding with rate matrix

    Returns:
        proteins (List[ESMProtein])
        tokens (List[torch.tensor])
    """
    if steps_strategy != STEPS_CONFIG.GILLESPIE.name:
        raise NotImplementedError("Combined guide only implemented for Gillespie sampling right now")
    model = cast(ESM3, model)
    if unconditional:
        assert num_classes is not None, "num_classes must be provided if unconditional sampling is used so dummy classifier can be created"
    if steps_strategy == STEPS_CONFIG.FIXED:
        assert num_steps is not None, "num_steps must be provided if steps_strategy is fixed"
    if steps_strategy == STEPS_CONFIG.CUSTOM:
        assert dt is not None, "dt must be provided if steps_strategy is custom"
    # classifier = cast(FullEnsembleClassifier, classifier)
    tokenized_seqs = [model.tokenizers.sequence(seq)["input_ids"] for seq in masked_sequences]
    # TODO: make this batched using the padding frequency dictionary
    sampled_sequences = []
    if save_paths:
        sampled_paths = []
    if save_logits:
        logits_px = []
        logits_pyx = []

    # Define wrapper denoising function that works for a batch
    # denoising_model_func_raw = lambda xt, t: model.forward(sequence_tokens=xt).sequence_logits[..., :model.tokenizers.sequence.vocab_size] # to get rid of the extra logits at index 34-63
    if keywords is not None:
        seq_len = masked_sequences[0].count("<mask>")
        function_annotation = [FunctionAnnotation(label=kw, start=1, end=seq_len) for kw in keywords]
        function_tokens = model.tokenizers.function.tokenize(function_annotation, seqlen=seq_len)
        function_token_ids = model.tokenizers.function.encode(function_tokens)
        denoising_model_func_raw = lambda xt, t: model.forward(
            sequence_tokens=xt,
            function_tokens=torch.tile(function_token_ids.unsqueeze(0), (xt.shape[0], 1)).to(model.device)
        )
    else:
        denoising_model_func_raw = lambda xt, t: model.forward(sequence_tokens=xt)

    def denoising_model_func(xt_BD, t, save_logits=save_logits, return_all=False):
        xt_BD[:, 0] = 0  # Set first position to <cls>
        xt_BD[:, -1] = 2  # Set last position to <eos>
        if save_paths:
            # protein_sequence = model.tokenizers.sequence.decode(torch.tensor(xt.squeeze()[1:-1]).int()) # shave off register tokens
            protein_sequence = model.tokenizers.sequence.decode(xt_BD[0][1:-1].detach().clone().int()) # shave off register tokens
            protein_sequence = protein_sequence.replace(" ", "") # Remove spaces from esm3 tokenizer output
            sampled_paths[-1].append(protein_sequence)
        outputs = denoising_model_func_raw(xt_BD, t)
        logits_BSA = outputs.sequence_logits
        logits_BSA[:, 0, 0] = 0.0  # Set <cls> to 0
        logits_BSA[:, 0, 1:] = -float("inf")  # Mask out rest
        logits_BSA[:, -1, 2] = 0.0  # Set <eos> to 0
        logits_BSA[:, -1, :2] = -float("inf")  # Mask out rest
        logits_BSA[:, -1, 3:] = -float("inf")  # Mask out rest
        logits_BSA[:, 1:-1, 0:4] = -float("inf")  # Mask out special tokens
        logits_BSA[:, 1:-1, 24:] = -float("inf")  # Mask out <mask> and non-standard amino acids; for reference <mask> is 32 and <pad> is 1
        if save_logits:
            logits_px[-1].append(logits_BSA[0].detach().clone().cpu().squeeze()) # Only add the logits for the current sequence
        if return_all:
            return outputs
        return logits_BSA

    def batched_denoising_model_func(x_PD, save_logits=save_logits): # proteins, dimension (sequence length)
        logits = []
        embeds = []
        for i in range(0, x_PD.shape[0], batch_size):
            x_BD = x_PD[i:i+batch_size]
            with torch.no_grad():
                outputs = denoising_model_func(x_BD, 0, save_logits, return_all=True)
            logits.append(outputs.sequence_logits.detach().clone().cpu())
            embeds.append(outputs.embeddings.detach().clone().cpu())
        logits_PDA = torch.cat(logits, dim=0)
        embeds_PDH = torch.cat(embeds, dim=0)
        return logits_PDA, embeds_PDH
    
    def predictor_log_prob(xt_BSA3, t, save_logits=save_logits): # batch, sequence, logits=dim-64 (not alphabet=dim-33)d
        xt_BH = xt_BSA3 # input is actually the batch of protein embeddings
        with torch.no_grad():
            preds_BC = classifier.forward_embedded(xt_BH)
        # for i in range(len(preds_LBC)):
        #     preds_LBC[i] = F.log_softmax(preds_LBC[i] / guide_temp, dim=-1)
        preds_B = preds_BC[:, 1]
        if verbose: print(f"Current Class Prob: {torch.exp(preds_B)}")
        if save_logits:
            logits_pyx[-1].append(preds_BC[0].detach().clone().cpu().squeeze())
        if contrast:
            contrast_pred_B = preds_BC[:, 0] # zero is the non-enzyme class
            preds_B = preds_B - contrast_pred_B
        return preds_B

    # Call fm_utils sampling
    for seq in tokenized_seqs:
        if save_paths:
            sampled_paths.append([])
        if save_logits:
            logits_px.append([])
            logits_pyx.append([])
        if isinstance(steps_strategy, str):
            steps_strategy = STEPS_CONFIG[steps_strategy]
        if steps_strategy != STEPS_CONFIG.GILLESPIE:
            if steps_strategy == STEPS_CONFIG.ESM:
                dt = (1 / max(len(seq) // 8, 1))
            elif steps_strategy == STEPS_CONFIG.ALL:
                dt = (1 / len(seq))
            elif steps_strategy == STEPS_CONFIG.FIXED:
                dt = (1 / num_steps)
            elif steps_strategy == STEPS_CONFIG.CUSTOM:
                dt = dt
            else:
                assert dt is not None, "dt must be provided if steps_strategy is None"
            
            
            sampled_seq = flow_matching_sampling(
                num_samples=1,
                denoising_model=denoising_model_func,
                S=64,
                D=len(seq),
                device=model.device,
                dt=dt,
                mask_idx=model.tokenizers.sequence.mask_token_id,
                pad_idx=model.tokenizers.sequence.pad_token_id,
                batch_size=batch_size,
                stochasticity=stochasticity,
                x1_temp=x1_temp,
                predictor_log_prob=predictor_log_prob,
                guide_temp=guide_temp,
                use_tag=use_tag,
                **kwargs,
            )
        else: # Use Gillespie
            mask_idx = model.tokenizers.sequence.mask_token_id
            xt = torch.Tensor(seq).long()
            pbar = tqdm(total=len(seq) - 2, desc=f"Gillespie sampling")
            # break_ct = 0
            while not torch.all(xt[1:-1] != mask_idx):
                # xt, t = flow_matching_sampling_masking_gillespie_step(
                xt = flow_matching_sampling_masking_gillespie_step(
                    xt=xt,
                    # t=t,
                    batched_esm_forward=batched_denoising_model_func,
                    device=model.device,
                    mask_tok=mask_idx,
                    x1_temp=x1_temp,
                    predictor_log_prob=predictor_log_prob,
                    guide_temp=guide_temp,
                    use_tag=use_tag,
                    stochasticity=stochasticity,
                    save_logits=save_logits,
                )
                xt = torch.tensor(xt)
                # pbar.set_description(f"Gillespie sampling t={t.item()}")
                progress = (xt[1:-1] != mask_idx).sum()
                pbar.update(progress.item() - pbar.n)
                # break_ct += 1
                # if break_ct == 10:
                #     break
            sampled_seq = xt.unsqueeze(0) # add batch dimension like the other sampling method requires
        # if torch.any(torch.tensor(sampled_seq) == 32):
        #     raise ValueError("Mask token found in the sampled sequence after FM end!")
        protein_sequence = model.tokenizers.sequence.decode(torch.tensor(sampled_seq[0, 1:-1]).int()) # shave off register tokens
        protein_sequence = protein_sequence.replace(" ", "") # Remove spaces from esm3 tokenizer output
        sampled_sequences.append(protein_sequence)
        if save_paths:
            sampled_paths[-1].append(protein_sequence)
        
    outputs = [sampled_sequences]
    if save_paths:
        outputs.append(sampled_paths)
    if save_logits:
        logits_px = [torch.stack(logits).squeeze() for logits in logits_px]
        logits_pyx = [torch.stack(logits).squeeze() for logits in logits_pyx]
        outputs.append(logits_px)
        outputs.append(logits_pyx)
    if len(outputs) == 1:
        return sampled_sequences
    else:
        return outputs
