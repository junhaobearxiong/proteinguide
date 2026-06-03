import torch
from torch.nn import KLDivLoss
from torch.nn import NLLLoss
from pdg.esm_ec.constants import CHECKPOINT_FOLDER

def multilevel_loss(preds_LBD, labels_LBD, reweight=False, smoothing=True):
    if reweight:
        nll_loss = NLLLoss(reduction="none")
    else:
        nll_loss = NLLLoss(reduction="mean")
    total_loss = 0
    losses = {}
    loss_list = []
    for i, (pred_BD, label_BD) in enumerate(zip(preds_LBD, labels_LBD)):
        valid_indices = label_BD.sum(dim=1) != -1
        fil_pred_BD, fil_label_BD = pred_BD[valid_indices], label_BD[valid_indices]
        if smoothing:
            # Create masks for positions with 1s and 0s
            ones_mask = (fil_label_BD == 1)
            zeros_mask = (fil_label_BD == 0)

            # Count 1s and 0s per row
            ones_count = ones_mask.sum(dim=1, keepdim=True)
            zeros_count = zeros_mask.sum(dim=1, keepdim=True)

            # Apply label smoothing vectorized
            fil_label_BD = torch.zeros_like(fil_label_BD)
            fil_label_BD = torch.where(ones_mask, 0.95 / ones_count.expand_as(fil_label_BD), fil_label_BD)
            fil_label_BD = torch.where(zeros_mask, 0.05 / zeros_count.expand_as(fil_label_BD), fil_label_BD)
            del ones_mask, zeros_mask, ones_count, zeros_count
            torch.cuda.empty_cache()
        loss = nll_loss(fil_pred_BD, torch.argmax(fil_label_BD, dim=1))
        if reweight:
            norm_label_BD = fil_label_BD / torch.sum(fil_label_BD, dim=1, keepdim=True)
            label_inv_ct_D = torch.nan_to_num(torch.sum(norm_label_BD, dim=0), posinf=0)
            # DANGER: these gradient values are REALLY BIG
            loss = loss @ fil_label_BD @ label_inv_ct_D.T / label_inv_ct_D.shape[0]
            if torch.isnan(loss).any():
                raise ValueError("Loss contains NaN values.")
            loss_list.append(loss.item())
        else:
            total_loss += loss
        losses[f"nll_level_{i + 1}"] = loss.item()

    if reweight:
        loss_list = torch.tensor(loss_list)
        total_loss = loss_list.dot(torch.tensor([0.01, 0.05, 0.1, 1.0], requires_grad=True))
    return total_loss, losses

def level_4_loss(preds_LBD, labels_LBD, reweight=False, smoothing=True, mask_frac=None):
    if reweight:
        nll_loss = NLLLoss(reduction="none")
    else:
        nll_loss = NLLLoss()

    if isinstance(preds_LBD, list):
        pred_BD = preds_LBD[-1]
    else:
        assert isinstance(preds_LBD, torch.Tensor), "preds_LBD must be a list or a tensor."
        pred_BD = preds_LBD
    if isinstance(labels_LBD, list):
        label_BD = labels_LBD[-1]
    else:
        assert isinstance(labels_LBD, torch.Tensor), "labels_LBD must be a list or a tensor."
        label_BD = labels_LBD
    valid_indices = [i for i, l in enumerate(label_BD) if -1 not in l]
    fil_pred_BD, fil_label_BD = pred_BD[valid_indices], label_BD[valid_indices]
    if smoothing:
        for i in range(len(fil_label_BD)):
            fil_label_BD[i, fil_label_BD[i] == 1] = 0.95 / torch.sum(fil_label_BD[i] == 1)
            fil_label_BD[i, fil_label_BD[i] == 0] = 0.05 / torch.sum(fil_label_BD[i] == 0)
    assert torch.all(torch.isclose(fil_label_BD.sum(dim=1), torch.tensor(1.0))), "Labels do not sum to 1."

    loss = nll_loss(fil_pred_BD, torch.argmax(fil_label_BD, dim=1))
    if reweight:
        norm_label_BD = fil_label_BD / torch.sum(fil_label_BD, dim=1, keepdim=True)
        label_inv_ct_D = torch.nan_to_num(torch.sum(norm_label_BD, dim=0), posinf=0)
        loss = loss @ fil_label_BD @ label_inv_ct_D.T / label_inv_ct_D.shape[0]
        if torch.isnan(loss).any():
            raise ValueError("Loss contains NaN values.")
    return loss, {
        "nll_level_1": 0.0,
        "nll_level_2": 0.0,
        "nll_level_3": 0.0,
        "nll_level_4": loss.item()
    }
    
def get_best_checkpoint(experiment_hash):
    checkpoint_folder = CHECKPOINT_FOLDER / experiment_hash
    run_checkpoint_folder = CHECKPOINT_FOLDER / f"run_{experiment_hash}"
    if not checkpoint_folder.exists() and not run_checkpoint_folder.exists():
        raise ValueError(f"Checkpoint folder {checkpoint_folder} does not exist.")
    use_best = False
    if not checkpoint_folder.exists():
        use_best = True
        checkpoint_folder = run_checkpoint_folder
    checkpoint_files = list(checkpoint_folder.glob("*.pt"))
    def checkpoint_better_than(a, b):
        a_f1 = float(a.stem.split("_")[-1])
        b_f1 = float(b.stem.split("_")[-1])
        a_epoch = int(a.stem.split("_")[-3])
        b_epoch = int(b.stem.split("_")[-3])
        if a_f1 == b_f1:
            return a_epoch > b_epoch
        else:
            return a_f1 > b_f1
    if not use_best:
        checkpoint = checkpoint_files[0]
        for c in checkpoint_files:
            if checkpoint_better_than(c, checkpoint):
                checkpoint = c
    else:
        checkpoint = checkpoint_folder / "best_model.pt"
        if not checkpoint.exists():
            raise ValueError(f"Checkpoint file {checkpoint} does not exist.")
    return checkpoint

def balanced_accuracies(preds, labels):
    labels_BD = labels.clone()
    y_true_B = labels_BD.argmax(dim=1)
    y_pred_B = preds.argmax(dim=1)
    y_correct_B = (y_true_B == y_pred_B)
    inv_class_ct_D = torch.nan_to_num(1 / labels_BD.sum(dim=0), posinf=0)
    b_acc = y_correct_B.float() @ labels_BD @ inv_class_ct_D.T / len(torch.nonzero(inv_class_ct_D))
    return b_acc.cpu().item()