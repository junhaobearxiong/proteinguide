import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List
from peft import get_peft_model, LoraConfig
from esm.models.esmc import ESMC
from esm.tokenization.sequence_tokenizer import EsmSequenceTokenizer


def compute_kernel(X_eval, X_train=None, deg=1):
    if X_train is None:
        X_train = X_eval
    K_d = (X_eval.clamp(min=0) @ X_train.T.clamp(min=0)).float()
    K_pos = (X_eval.clamp(max=0).abs() @ X_train.T.clamp(max=0).abs()).float()
    K = torch.clone(K_d)
    for d in range(2, deg + 1):
        K_d *= (K_d - 1) / d
        K += K_d
    K += torch.ones_like(K)  # bias term
    K += K_pos  # add the number of positions mutated away from WT in both
    return K

class KernelPredictorWSoftplus(torch.nn.Module):
    def __init__(self, WT, X_train, Y_train, Y_raw_lfc_min, deg=2, lambda_reg=0.1, eps=1e-1):
        super().__init__()
        self.WT = torch.nn.Parameter(WT, requires_grad=False)
        self.X_train = torch.nn.Parameter(X_train, requires_grad=False)
        self.deg = torch.nn.Parameter(torch.tensor(deg), requires_grad=False)
        self.lambda_reg = torch.nn.Parameter(torch.tensor(lambda_reg), requires_grad=False)
        self.Y_raw_lfc_min = torch.nn.Parameter(torch.tensor(Y_raw_lfc_min), requires_grad=False)
        self.eps = torch.nn.Parameter(torch.tensor(eps), requires_grad=False)
        self.Y_train = torch.nn.Parameter(Y_train, requires_grad=False)
        K_train = compute_kernel(self.X_train, deg=self.deg)
        self.alpha = torch.nn.Parameter(
            torch.linalg.solve(K_train + self.lambda_reg * torch.eye(K_train.shape[0]), Y_train),
            requires_grad=False
        )

    def label_to_log_fc(self, Y_pred):
        # print(self.Y_raw_lfc_min)
        # print(self.eps)
        return torch.log(1 + torch.exp(Y_pred)) + (self.Y_raw_lfc_min - self.eps)

    def preprocess_inputs(self, tokenized_seqs):
        X_ohe = F.one_hot(tokenized_seqs, num_classes=EsmSequenceTokenizer().vocab_size).float()
        X_ohe = X_ohe.view(X_ohe.size(0), -1)
        # print(X_ohe.shape, self.WT.shape)
        X_mut = X_ohe - self.WT
        return X_mut
    
    def forward(self, X):
        K_test = compute_kernel(X, self.X_train, deg=self.deg)
        Y_pred = K_test @ self.alpha
        return self.label_to_log_fc(Y_pred)
    
    @classmethod
    def from_checkpoint(cls, checkpoint_path):
        checkpoint = torch.load(checkpoint_path)
        model = cls(
            WT=checkpoint['WT'],
            X_train=checkpoint['X_train'],
            Y_train=checkpoint['Y_train'],
            Y_raw_lfc_min=checkpoint['Y_raw_lfc_min'],
            deg=checkpoint['deg'],
            lambda_reg=checkpoint['lambda_reg'],
            eps=checkpoint['eps']
        )
        return model


class ESMC_LoRA(nn.Module):
    """
    B: batch dimension (number of inputs)
    S: sequence length dimension (number of tokens in each input)
    A: amino acid dimension (number of possible "amino acids", 64 for ESM)
    """
    def __init__(self,
        rank: int = 16, alpha: int = 32,
        dropout: float = 0.05, bias: str = "none",
        modules_to_save: List[str] = [],
        targets: List[str] = [
            "attn.layernorm_qkv.1",
            "attn.out_proj",
            "output_heads.sequence_head.0",
            "output_heads.sequence_head.3"
    ]):
        super().__init__()
        self.model = ESMC.from_pretrained("esmc_300m")
        self.model.to(dtype=torch.float32)
        self.tokenizer = EsmSequenceTokenizer()
        self.lora = LoraConfig(
                r=rank,
                lora_alpha=alpha,
                lora_dropout=dropout,
                bias=bias,
                target_modules=targets,
                modules_to_save=modules_to_save,
            )
        self.model = get_peft_model(self.model, self.lora)

    def merge_and_unload(self):
        self.model = self.model.merge_and_unload()

    def forward_padded_tokenized(self, padded_seqs_BS) -> torch.Tensor:
        device = next(self.model.parameters()).device
        padded_seqs_BS = padded_seqs_BS.to(device)
        logits_BSA = self.model(sequence_tokens=padded_seqs_BS).sequence_logits
        logp_x_g_xt_BSA = F.log_softmax(logits_BSA, dim=-1)
        return logp_x_g_xt_BSA

    @property
    def device(self):
        return next(self.model.parameters()).device

    @staticmethod
    def to_checkpoint(model, optimizer, epoch, step_count, val_metric):
        checkpoint = {
            'model_state_dict': model.state_dict(),
            'rank': model.lora.r,
            'alpha': model.lora.lora_alpha,
            'dropout': model.lora.lora_dropout,
            'bias': model.lora.bias,
            'targets': model.lora.target_modules,
            'modules_to_save': model.lora.modules_to_save,
            'optimizer_state_dict': optimizer.state_dict(),
            'epoch': epoch,
            'step_count': step_count,
            'val_metric': val_metric
        }
        return checkpoint

    @classmethod
    def from_checkpoint(cls, checkpoint_path, device=None):
        """
        Initialize model from a checkpoint that contains both the model config and LoRA weights.
        
        Args:
            checkpoint_path: Path to the checkpoint file
            device: Device to load the model on (defaults to the device in checkpoint or 'cpu')

        """
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        rank = checkpoint.get('rank', 16)
        alpha = checkpoint.get('alpha', 32)
        targets = checkpoint.get('targets', [
            "attn.layernorm_qkv.1",
            "attn.out_proj",
            "output_heads.sequence_head.0",
            "output_heads.sequence_head.3"
        ])
        model = cls(rank=rank, alpha=alpha, targets=targets)
        model.to(device)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        # Return training state for resuming
        training_state = {
            'epoch': checkpoint.get('epoch', 0),
            'step_count': checkpoint.get('step_count', 0),
            'best_loss': checkpoint.get('best_loss', float('inf')),
            'optimizer_state_dict': checkpoint.get('optimizer_state_dict', None)
        }
        
        return model, training_state