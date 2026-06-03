import math
import torch
from torch import device, nn
import torch.nn.functional as F
import numpy as np
from typing import List
from esm.models.esm3 import ESM3
from esm.sdk.api import LogitsConfig
from esm.utils.sampling import _BatchedESMProteinTensor
from peft import get_peft_model, LoraConfig
from CLEAN.esm import pretrained
from CLEAN.model import LayerNormNet
from CLEAN.esm.architectures.esm1 import ProteinBertModel
from pdg.esm_ec.src.utils import create_hierarchy_matrix
from pdg.esm_ec.src.train import get_best_checkpoint
from pdg.esm_ec.constants import CLEAN_MLP, CLEAN_CLUSTER_CENTERS, CHECKPOINT_FOLDER, ModelType
from typing import cast, List

class ESM1b_Embedding(nn.Module):

    ESM_VERSION = "esm1b_t33_650M_UR50S"
    ESM_MAX_LEN = 1022 # since first token is <cls> and even though it's not supposed to, it seems they are including <eos> at some point...

    def __init__(self, include_eos: bool = False):
        super().__init__()
        self.esm1b, self.esm1b_alphabet = pretrained.load_model_and_alphabet(ESM1b_Embedding.ESM_VERSION)
        self.esm1b = cast(ProteinBertModel, self.esm1b)
        self.esm1b_alphabet.append_eos = include_eos # we don't want to add <eos> to the sequences
        self.has_eos = include_eos
        esm1b_batch_converter = self.esm1b_alphabet.get_batch_converter()
        self.esm1b_tokenizer = lambda seq_batch: esm1b_batch_converter([(s, s) for s in seq_batch])[2] # it outputs labels, strs, tokens and expects an input and label string as input

    def forward(self, s):
        if isinstance(s, str):
            s = [s]
        # s is a batch of sequences
        # it returns the embeddings for each sequence in the batch
        self.esm1b.eval()
        with torch.no_grad():
            device = next(self.esm1b.parameters()).device
            esm1b_tokens = self.esm1b_tokenizer(s).to(device)
            esm1b_embeddings = self.esm1b(esm1b_tokens, repr_layers=[33], return_contacts=False)["representations"][33]
        return esm1b_embeddings, (esm1b_tokens != 1) # return mask when not tokenized so the user can isolate the right tokens

    def tokenize(self, s):
        return self.esm1b_tokenizer(s)

    def forward_pretokenized(self, s):
        self.esm1b.eval()
        with torch.no_grad():
            device = next(self.esm1b.parameters()).device
            s = s.to(device)
            esm1b_embeddings = self.esm1b(s, repr_layers=[33], return_contacts=False)["representations"][33]
        return esm1b_embeddings
    
class ESM3_Embedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = ESM3.from_pretrained("esm3-sm-open-v1").cuda()
        self.model.eval()
        self.model.to(dtype=torch.float32)

    def forward(self, seqs: List[str]) -> torch.Tensor:
        device = next(self.model.parameters()).device
        logits_config = LogitsConfig(sequence=True, return_embeddings=True)    
        tokenized_seqs_B = [self.model.tokenizers.sequence.encode(seq) for seq in seqs]
        max_len = max(len(seq) for seq in tokenized_seqs_B)
        padded_seqs_BR = [seq + [1] * (max_len - len(seq)) for seq in tokenized_seqs_B]  # 1 is the padding token for ESM3
        padded_seqs_BR = torch.tensor(padded_seqs_BR).to(device)
        padded_seqs_BR = _BatchedESMProteinTensor(sequence=padded_seqs_BR)
        logits_BRA = self.model.logits(padded_seqs_BR, logits_config)

        embeddings_BE = []
        for tokenized_seq, embedding_RE in zip(tokenized_seqs_B, logits_BRA.embeddings):
            embedding_RE = embedding_RE[:len(tokenized_seq)]
            embeddings_BE.append(embedding_RE.mean(dim=0))
        return torch.stack(embeddings_BE)

    def forward_per_residue(self, seqs) -> torch.Tensor:
        device = next(self.model.parameters()).device
        logits_config = LogitsConfig(sequence=True, return_embeddings=True)    
        tokenized_seqs_B = [self.model.tokenizers.sequence.encode(seq) for seq in seqs]
        max_len = max(len(seq) for seq in tokenized_seqs_B)
        padded_seqs_BR = [seq + [1] * (max_len - len(seq)) for seq in tokenized_seqs_B]  # 1 is the padding token for ESM3
        padded_seqs_BR = torch.tensor(padded_seqs_BR).to(device)
        esm_padded_seqs_BR = _BatchedESMProteinTensor(sequence=padded_seqs_BR)
        logits_BRA = self.model.logits(esm_padded_seqs_BR, logits_config)
        return logits_BRA.embeddings, logits_BRA.logits.sequence, padded_seqs_BR == 1 # return embeddings, logits, and mask where padding tokens are

    def forward_per_residue_tokenized(self, padded_seqs_BR, layer=-1) -> torch.Tensor:
        device = next(self.model.parameters()).device
        padded_seqs_BR = padded_seqs_BR.to(device)
        logits_config = LogitsConfig(sequence=True, return_embeddings=True, return_hidden_states=True, ith_hidden_layer=layer)    
        esm_padded_seqs_BR = _BatchedESMProteinTensor(sequence=padded_seqs_BR)
        logits_BRA = self.model.logits(esm_padded_seqs_BR, logits_config)
        return logits_BRA.embeddings, logits_BRA.logits.sequence

    def forward_tokenized_w_logprobs(self, padded_seqs_BR: torch.Tensor):
        logits_config = LogitsConfig(sequence=True, return_embeddings=True)    
        ESM_padded_seqs_BR = _BatchedESMProteinTensor(sequence=padded_seqs_BR)
        logits = self.model.logits(ESM_padded_seqs_BR, logits_config)
        non_padding_indices_BR = (padded_seqs_BR != self.model.tokenizers.sequence.pad_token_id)
        embeddings_BRE = logits.embeddings
        embeddings_BE = (embeddings_BRE * non_padding_indices_BR[:, :, None]).sum(dim=1) / non_padding_indices_BR.sum(dim=1, keepdim=True)
        logp_xtilde_g_x_BRA = F.log_softmax(logits.logits.sequence, dim=-1)
        return embeddings_BE, logp_xtilde_g_x_BRA

    def forward_tokenized(self, tokenized_seqs: torch.Tensor, device="cpu") -> torch.Tensor:
        logits_config = LogitsConfig(sequence=True, return_embeddings=True)    
        if not isinstance(tokenized_seqs[0], torch.Tensor):
            tokenized_seqs = [torch.tensor(seq, dtype=torch.long, device=device) for seq in tokenized_seqs]
        max_len = max(len(seq) for seq in tokenized_seqs)
        padded_seqs_LR = [torch.concat([seq, torch.ones((max_len - len(seq),), device=seq.device, dtype=torch.long)]) for seq in tokenized_seqs]  # 1 is the padding token for ESM3
        padded_seqs_BR = torch.stack(padded_seqs_LR)
        padded_seqs_BR = _BatchedESMProteinTensor(sequence=padded_seqs_BR)
        logits = self.model.logits(padded_seqs_BR, logits_config)

        embeddings_LRE = []
        for tokenized_seq, embedding_RE in zip(tokenized_seqs, logits.embeddings):
            embedding_RE = embedding_RE[:len(tokenized_seq)]
            embeddings_LRE.append(embedding_RE.mean(dim=0))
        return torch.stack(embeddings_LRE)

class ESM3CLEAN(nn.Module):

    ESM3_EMBEDDING_SIZE = 1536
    ESM1b_EMBEDDING_SIZE = 1280

    def __init__(self, levels_dict):
        super().__init__()
        self.adapter = nn.Sequential(
            nn.Linear(ESM3CLEAN.ESM3_EMBEDDING_SIZE, ESM3CLEAN.ESM3_EMBEDDING_SIZE),
            nn.ReLU(),
            nn.Linear(ESM3CLEAN.ESM3_EMBEDDING_SIZE, ESM3CLEAN.ESM3_EMBEDDING_SIZE),
            nn.ReLU(),
            nn.Linear(ESM3CLEAN.ESM3_EMBEDDING_SIZE, ESM3CLEAN.ESM1b_EMBEDDING_SIZE)
        )
        self.clean = LayerNormNet(512, 128, "cpu", torch.float32)
        checkpoint = torch.load(CLEAN_MLP, map_location="cpu")
        self.clean.load_state_dict(checkpoint)
        level_lens = sorted([len(labels) for labels in levels_dict.values()])
        self.classifiers = nn.ModuleList([
            nn.Linear(128, level_len) for level_len in level_lens
        ])


    def forward(self, x):
        x = self.adapter(x)
        x = self.clean(x)
        outputs = [
            F.log_softmax(classifier(x), dim=1) for classifier in self.classifiers
        ]
        return outputs
    
    def train_parameters(self):
        params = []
        params.extend(list(self.adapter.parameters()))
        for classifier in self.classifiers:
            params.extend(list(classifier.parameters()))
        return params

class DistanceLayer(nn.Module):
    def __init__(self, points):
        super().__init__()
        # Register points as a buffer to ensure it moves with the module
        self.register_buffer("points", points)

    def forward(self, x):
        distances = torch.cdist(x, self.points)
        return distances

class OldClassifier(nn.Module):

    ESM3_EMBEDDING_SIZE = 1536
    ESM1b_EMBEDDING_SIZE = 1280
    CLEAN_EMBEDDING_SIZE = 128
    LAYER_1_DIM = 5242 # number of clusters in the CLEAN cluster centers

    def __init__(self,
        model: ModelType,
        levels_dict: dict,
        init_from_clean: bool = False,
        compile: bool = True,
        use_clusters: bool = False,
        use_dist: bool = False,
        use_hierarchy: bool = False,
        label_mask: List[int] = None
    ):
        super().__init__()

        if model == ModelType.ESM3:
            self.adapter = nn.Sequential(
                nn.Linear(Classifier.ESM3_EMBEDDING_SIZE, Classifier.ESM3_EMBEDDING_SIZE),
                nn.ReLU(),
                nn.Linear(Classifier.ESM3_EMBEDDING_SIZE, Classifier.ESM1b_EMBEDDING_SIZE)
            )
        else:
            self.adapter = None

        self.trunk = LayerNormNet(512, Classifier.CLEAN_EMBEDDING_SIZE, "cpu", torch.float32)

        self.from_clean = init_from_clean
        if self.from_clean:
            checkpoint = torch.load(CLEAN_MLP, map_location="cpu")
            self.trunk.load_state_dict(checkpoint)

        if use_clusters:
            if not use_dist:
                linear_layer = nn.Linear(Classifier.CLEAN_EMBEDDING_SIZE, Classifier.LAYER_1_DIM, bias=False)
                if self.from_clean:
                    layer_weights_tensor_LC = torch.load(CLEAN_CLUSTER_CENTERS) # layer_1 by CLEAN, ie 5242 x 128
                    linear_layer.weight.data = layer_weights_tensor_LC
                self.classifier_layer_1 = linear_layer
            else:
                if not self.from_clean:
                    self.classifier_layer_1 = nn.Linear(Classifier.CLEAN_EMBEDDING_SIZE, Classifier.LAYER_1_DIM, bias=False)
                else:
                    layer_weights_tensor_LC = torch.load(CLEAN_CLUSTER_CENTERS) # layer_1 by CLEAN, ie 5242 x 128
                    self.classifier_layer_1 = DistanceLayer(layer_weights_tensor_LC)
        else:
            self.classifier_layer_1 = nn.Sequential(
                nn.Linear(Classifier.CLEAN_EMBEDDING_SIZE, Classifier.LAYER_1_DIM),
                nn.ReLU()
            )


        level_lens = sorted([len(labels) for labels in levels_dict.values()])
        self.use_hierarchy = use_hierarchy
        self.label_mask = label_mask
        if self.label_mask is not None:
            if self.use_hierarchy is False:
                raise ValueError("use_hierarchy must be True if label_mask is provided.")
            self.label_mask = [i for i in range(level_lens[4-1]) if i not in self.label_mask]
        if self.use_hierarchy:
            self.classifier = nn.Sequential(
                nn.Linear(Classifier.LAYER_1_DIM, 1024),
                nn.ReLU(),
                nn.Linear(1024, 1024),
                nn.ReLU(),
                nn.Linear(1024, level_lens[3])
            )

            self.register_buffer("l4_to_l3", create_hierarchy_matrix(4, 3, levels_dict)) # can be used as self.l4_to_l3
            self.register_buffer("l3_to_l2", create_hierarchy_matrix(3, 2, levels_dict))
            self.register_buffer("l2_to_l1", create_hierarchy_matrix(2, 1, levels_dict))

        else:
            self.classifiers = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(Classifier.LAYER_1_DIM, 1024),
                    nn.ReLU(),
                    nn.Linear(1024, 1024),
                    nn.ReLU(),
                    nn.Linear(1024, level_len)
                ) for level_len in level_lens
            ])

        if compile:
            if self.adapter is not None:
                self.adapter = torch.compile(self.adapter)
            self.trunk = torch.compile(self.trunk)
            self.classifier_layer_1 = torch.compile(self.classifier_layer_1)
            if self.use_hierarchy:
                self.classifier = torch.compile(self.classifier)
            else:
                self.classifiers = nn.ModuleList([torch.compile(c) for c in self.classifiers])


    def forward(self, x):
        if self.adapter is not None:
            x = self.adapter(x)
        x = self.trunk(x)
        x = self.classifier_layer_1(x)
        if self.use_hierarchy:
            l4_logits = self.classifier(x)
            l4_logits[:, self.label_mask] = -float("inf")
            l4 = F.softmax(l4_logits, dim=1)
            l3 = l4 @ self.l4_to_l3
            l2 = l3 @ self.l3_to_l2
            l1 = l2 @ self.l2_to_l1
            outputs = [torch.log(l1 + 1e-10), torch.log(l2 + 1e-10), torch.log(l3 + 1e-10), torch.log(l4 + 1e-10)]
        else:
            outputs = [
                F.log_softmax(classifier(x), dim=1) for classifier in self.classifiers
            ]
        return outputs
    
    def train_parameters(self):
        # if self.from_clean:
        #     params = []
        #     if self.adapter is not None:
        #         params.extend(list(self.adapter.parameters()))
        #     # don't train clean or the clusters
        #     if self.use_hierarchy:
        #         params.extend(self.classifier.parameters())
        #     else:
        #         for classifier in self.classifiers:
        #             params.extend(list(classifier.parameters()))
        #     return params
        # else:
        #     return self.parameters()
        return self.parameters()

class Classifier(nn.Module):
    # idea here is to leave as much of the rest of the pipeline constant and just make this a super simple predictor on top of the ESM embeddings
    # try giving individual sigmoids instead of softmax
    # get rid of all the frozen parameters

    ESM3_EMBEDDING_SIZE = 1536
    ESM1b_EMBEDDING_SIZE = 1280
    CLEAN_EMBEDDING_SIZE = 128
    LAYER_1_DIM = 5242 # number of clusters in the CLEAN cluster centers

    def __init__(self,
        model: ModelType,
        levels_dict: dict,
        init_from_clean: bool = False,
        temp: float = 10.0,
        compile: bool = True,
        use_clusters: bool = False,
        use_dist: bool = False,
        label_mask: List[int] = None,
        init_linreg: bool = False,
        use_adapter: bool = False,
        explicit_time_temp: bool = False
    ):
        super().__init__()
        self.temp = temp
        self.levels_dict = levels_dict
        self.label_mask = label_mask
        if self.label_mask is None:
            self.label_mask = list(levels_dict["level_4"].keys())
        self.n_out = len(levels_dict["level_4"].values())
        self.clean = LayerNormNet(512, Classifier.CLEAN_EMBEDDING_SIZE, "cpu", torch.float32)
        checkpoint = torch.load(CLEAN_MLP, map_location="cpu")
        self.clean.load_state_dict(checkpoint)
        self.clean.requires_grad_(False)
        if use_adapter or model == ModelType.ESM3:
            input_dim = Classifier.ESM3_EMBEDDING_SIZE if model == ModelType.ESM3 else Classifier.ESM1b_EMBEDDING_SIZE
            self.adapter = nn.Sequential(
                nn.Linear(input_dim, Classifier.ESM1b_EMBEDDING_SIZE),
                nn.ReLU(),
                nn.Linear(Classifier.ESM1b_EMBEDDING_SIZE, Classifier.ESM1b_EMBEDDING_SIZE)
            )
        else:
            self.adapter = None
        self.model = nn.Sequential(
            nn.Linear(Classifier.CLEAN_EMBEDDING_SIZE, len(self.label_mask)),
        )

        self.init_linreg = init_linreg
        if self.init_linreg:
            W = np.load(f"{CHECKPOINT_FOLDER}/linear_regression_coefficients.npy")
            b = np.load(f"{CHECKPOINT_FOLDER}/linear_regression_intercept.npy")
            self.model[0].weight.data = torch.tensor(W)
            self.model[0].bias.data = torch.tensor(b)
        self.explicit_time_temp = explicit_time_temp

    def forward(self, x, mask_frac=None):
        outputs = [
            torch.ones((len(x), len(self.levels_dict["level_1"].values())), device=x.device),
            torch.ones((len(x), len(self.levels_dict["level_2"].values())), device=x.device),
            torch.ones((len(x), len(self.levels_dict["level_3"].values())), device=x.device),
            torch.ones((len(x), len(self.levels_dict["level_4"].values())), device=x.device)
        ]
        outputs = [torch.log(o / o.shape[1]) for o in outputs]
        outputs[4-1][:, :] = -50
        if self.adapter is not None:
            x = self.adapter(x)
        level_4_pred = self.model(self.clean(x))
        outputs[4-1][:, self.label_mask] = level_4_pred
        # temps = torch.ones_like(outputs[4-1], device=x.device) * self.temp
        # if mask_frac is not None and self.explicit_time_temp:
        #     temps = temps * (1 - mask_frac[:, None] * 0.9)
        # outputs[4-1] = F.log_softmax(outputs[4-1] * temps, dim=1)
        outputs[4-1] = F.log_softmax(outputs[4-1] * self.temp, dim=1)
        return outputs

    
    def train_parameters(self):
        # params = super().parameters()
        params = []
        if self.adapter is not None:
            params.extend(list(self.adapter.parameters()))
        params.extend(list(self.model.parameters()))
        return params

class HierarchicalAggregation(nn.Module):
    def __init__(self, levels_dict, classifier):
        super().__init__()
        self.levels_dict = levels_dict
        l4_to_l3 = create_hierarchy_matrix(4, 3, self.levels_dict)
        l3_to_l2 = create_hierarchy_matrix(3, 2, self.levels_dict)
        l2_to_l1 = create_hierarchy_matrix(2, 1, self.levels_dict)
        self.register_buffer("l4_to_l3", l4_to_l3) # makes sure the tensors are moved to the right device
        self.register_buffer("l3_to_l2", l3_to_l2)
        self.register_buffer("l2_to_l1", l2_to_l1)
        self.model = classifier
    
    def forward(self, x, **kwargs):
        outputs = self.model(x, **kwargs)
        l4 = torch.exp(outputs[4-1])
        l3 = l4 @ self.l4_to_l3
        l2 = l3 @ self.l3_to_l2
        l1 = l2 @ self.l2_to_l1
        outputs = [torch.log(l1 + 1e-10), torch.log(l2 + 1e-10), torch.log(l3 + 1e-10), torch.log(l4 + 1e-10)]
        return outputs

    def train_parameters(self):
        return self.model.train_parameters()

class ECAggregate(nn.Module):
    def __init__(self, levels_dict):
        super().__init__()
        self.levels_dict = levels_dict
        l4_to_l3 = create_hierarchy_matrix(4, 3, self.levels_dict)
        l3_to_l2 = create_hierarchy_matrix(3, 2, self.levels_dict)
        l2_to_l1 = create_hierarchy_matrix(2, 1, self.levels_dict)
        self.register_buffer("l4_to_l3", l4_to_l3) # makes sure the tensors are moved to the right device
        self.register_buffer("l3_to_l2", l3_to_l2)
        self.register_buffer("l2_to_l1", l2_to_l1)
        self.l4_to_l3.requires_grad_(False)
        self.l3_to_l2.requires_grad_(False)
        self.l2_to_l1.requires_grad_(False)
    
    def forward(self, x, **kwargs):
        l4 = torch.exp(x)
        l3 = l4 @ self.l4_to_l3
        l2 = l3 @ self.l3_to_l2
        l1 = l2 @ self.l2_to_l1
        outputs = [torch.log(l1 + 1e-10), torch.log(l2 + 1e-10), torch.log(l3 + 1e-10), torch.log(l4 + 1e-10)]
        return outputs

class FullClassifier(nn.Module):
    # def __init__(self, classifier_hash, noisy, levels_dict, label_mask, model):
    def __init__(self, classifier_hash, levels_dict, label_mask, model):
        # if not noisy:
        #     raise ValueError("un-noisy classifier not implemented yet")
        super().__init__()
        if model == ModelType.ESM1:
            self.embed_type = "esm1b"
            self.embed = ESM1b_Embedding()
        elif model == ModelType.ESM3:
            self.embed_type = "esm3"
            self.embed = ESM3_Embedding()

        self.classifier = Classifier(
            model=model,
            levels_dict=levels_dict,
            label_mask=label_mask,
        )
        checkpoint = get_best_checkpoint(classifier_hash)
        print(f"Loading classifier from {checkpoint}")
        checkpoint = torch.load(checkpoint, map_location="cpu")
        try:
            self.classifier.load_state_dict(checkpoint)
            self.four_level_output = HierarchicalAggregation(levels_dict, self.classifier)
        except Exception: # some past scripts saved the whole model
            self.four_level_output = HierarchicalAggregation(levels_dict, self.classifier)
            self.four_level_output.load_state_dict(checkpoint)
            
    def forward(self, seqs, t=None): # batch, sequence, alphabet
        esm_embed_BH = self.embed(seqs)
        mask_frac = (1 - t) if t is not None else None
        x_BSA = self.four_level_output(esm_embed_BH, mask_frac=mask_frac)
        return x_BSA

    def forward_tokenized(self, tokenized_seqs, t=None): # batch, sequence, alphabet
        esm_embed_BH = self.embed.forward_tokenized(tokenized_seqs)
        mask_frac = (1 - t) if t is not None else None
        x_BSA = self.four_level_output(esm_embed_BH, mask_frac=mask_frac)
        return x_BSA

    def forward_one_hot(self, x_BSA, t=None): # batch, sequence, alphabet
        if len(x_BSA) > 1:
            raise NotImplementedError("Batch size > 1 not implemented yet")
        if self.embed_type == "esm3":
            raise NotImplementedError("ESM3 one hot not implemented yet")
        # have to use a modified forward pass that is differentiable through the one-hot encoding
        if self.embed_type == "esm1b":
            esm_embed_BSH = self.embed.esm1b.forward_one_hot(x_BSA, repr_layers=[33], return_contacts=False)["representations"][33]
            esm_embed_BH = esm_embed_BSH[:, 1:x_BSA.shape[1] - int(self.embed.has_eos)].mean(dim=1)
        mask_frac = (1 - t) if t is not None else None
        x_BSA = self.four_level_output(esm_embed_BH, mask_frac=mask_frac)
        return x_BSA

    def forward_embedded(self, esm_embed_BH, t=None): # batch, sequence, alphabet
        mask_frac = (1 - t) if t is not None else None
        x_BSA = self.four_level_output(esm_embed_BH, mask_frac=mask_frac)
        return x_BSA


class BinaryClassifier(torch.nn.Module):
    def __init__(self, ec):
        super().__init__()
        self.ec = ec
        self.model = nn.Sequential(
            nn.LayerNorm(Classifier.ESM3_EMBEDDING_SIZE),
            nn.Linear(Classifier.ESM3_EMBEDDING_SIZE, 2 * Classifier.ESM3_EMBEDDING_SIZE),
            nn.GELU(),
            nn.Linear(2 * Classifier.ESM3_EMBEDDING_SIZE, 2 * Classifier.ESM3_EMBEDDING_SIZE),
            nn.GELU(),
            nn.Linear(2 * Classifier.ESM3_EMBEDDING_SIZE, 2),
        )
        self._embed = None

    def forward(self, x_embed_BH):
        model_preds_BC = self.model(x_embed_BH)
        log_probs_BC = nn.LogSoftmax(dim=1)(model_preds_BC)
        return log_probs_BC

    def forward_embedded(self, x_embed_BH):
        return self.forward(x_embed_BH)

    def forward_tokenized(self, tokenized_seqs):
        if self._embed is None:
            self._embed = ESM3_Embedding()
        esm_embed_BH = self._embed.forward_tokenized(tokenized_seqs)
        return self.forward(esm_embed_BH)

    def forward_one_hot(self, x_BSA):
        if self._embed is None:
            self._embed = ESM3_Embedding()
        if len(x_BSA) > 1:
            raise NotImplementedError("Batch size > 1 not implemented yet")
        # have to use a modified forward pass that is differentiable through the one-hot encoding
        esm_embed_BSH = self._embed.model.forward_one_hot(sequence_one_hot=x_BSA).embeddings
        esm_embed_BH = esm_embed_BSH.mean(dim=1) # mean over the sequence length
        return self.forward(esm_embed_BH)
    
    def forward_sequence(self, seq):
        if self._embed is None:
            self._embed = ESM3_Embedding()
        esm_embed_BH = self._embed([seq])
        return self.forward(esm_embed_BH)

    @classmethod
    def from_checkpoint(cls, checkpoint_path, checkpoint_hash):
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        model_checkpoint = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
        checkpoint_to_ec = {
            "8iozrh0r": 1656,
            "39y5yzej": 2275,
            "h3009994": 2380,
            "449r1tsa": 2618,
            "ennze0j3": 3429,
            "j94synpv": 3430,
            "oc6qdvan": 3680,
            "d5tfysds": 4013,
            "ppe8lajm": 4330,
            "zesvg1uk": 4335
        }
        model = cls(ec=checkpoint_to_ec[checkpoint_hash])
        model.model.load_state_dict(model_checkpoint)
        return model, checkpoint


class SingleClassifier(torch.nn.Module):
    def __init__(self, label_mask, levels_dict, time_disc=0.1):
        super().__init__()
        level_4_len = len(levels_dict["level_4"])
        if time_disc <= 0 or time_disc > 1:
            raise ValueError("time_disc must be in (0, 1]")
        self.time_disc = time_disc
        self.model = nn.ModuleList([
            nn.Sequential(
                nn.Linear(Classifier.ESM3_EMBEDDING_SIZE, 2 * Classifier.ESM3_EMBEDDING_SIZE),
                    nn.GELU(),
                    nn.Linear(2 * Classifier.ESM3_EMBEDDING_SIZE, 2 * Classifier.ESM3_EMBEDDING_SIZE),
                    nn.GELU(),
                    nn.Linear(2 * Classifier.ESM3_EMBEDDING_SIZE, 2),
            ) for _ in range(int(1 / self.time_disc) + 1) # since need to include the endpoints for 0 and 1 in time
        ])
        
        self.embed_time = nn.Embedding(len(self.model), len(self.model)) # to convert time to the model to use
        self.embed_time.weight = nn.Parameter(torch.eye(len(self.model)), requires_grad=False)

        output_to_ec = torch.zeros((level_4_len, len(label_mask)))
        for i_out, i_ec in enumerate(label_mask):
            output_to_ec[i_ec, i_out] = 1.0
        output_to_ec = nn.Parameter(output_to_ec, requires_grad=False)
        non_label_mask = nn.Parameter(torch.ones((level_4_len)), requires_grad=False)
        non_label_mask[label_mask] = 0.0
        non_label_mask *= -1e6

        self.output_to_ec = nn.Linear(len(label_mask), level_4_len, bias=True)
        self.output_to_ec.weight = output_to_ec
        self.output_to_ec.bias = non_label_mask

        self.aggregate = ECAggregate(levels_dict)

    def forward(self, x, mask_frac): # E: ensemble, B: batch, C: class
        t = 1 - mask_frac
        t_bins = (t / self.time_disc).int()
        pred_weighting_BE = self.embed_time(t_bins)
        model_preds_EBC = torch.stack([m(x) for m in self.model])
        model_preds_BEC = torch.transpose(model_preds_EBC, 0, 1)
        model_preds_BC = torch.einsum("bec,be->bc", model_preds_BEC, pred_weighting_BE)
        logits_BC = nn.LogSoftmax(dim=1)(model_preds_BC)
        return logits_BC

    def forward_hierarchical(self, x, mask_frac):
        class_logits = self(x, mask_frac)
        ec_logits = self.output_to_ec(class_logits)
        four_level_logits = self.aggregate(ec_logits)
        return four_level_logits

class FullEnsembleClassifier(nn.Module):
    def __init__(self, classifier_hash, levels_dict, label_mask, time_disc):
        super().__init__()
        self.embed = ESM3_Embedding()
        self.classifier = SingleClassifier(label_mask, levels_dict, time_disc)
        checkpoint = get_best_checkpoint(classifier_hash)
        print(f"Loading classifier from {checkpoint}")
        checkpoint = torch.load(checkpoint, map_location="cpu")
        self.classifier.model.load_state_dict(checkpoint)

    def forward(self, seqs, t=None): # batch, sequence, alphabet
        esm_embed_BH = self.embed(seqs)
        mask_frac = (1 - t) if t is not None else None
        x_LBE = self.classifier.forward_hierarchical(esm_embed_BH, mask_frac) # level, batch, ecn
        return x_LBE

    def forward_tokenized(self, tokenized_seqs, t=None): # batch, sequence, alphabet
        esm_embed_BH = self.embed.forward_tokenized(tokenized_seqs)
        mask_frac = (1 - t) if t is not None else None
        x_LBE = self.classifier.forward_hierarchical(esm_embed_BH, mask_frac)
        return x_LBE

    def forward_one_hot(self, x_BSA, t=None): # batch, sequence, alphabet
        if len(x_BSA) > 1:
            # because haven't added taking out tokenized elements below
            raise NotImplementedError("Batch size > 1 not implemented yet")
        # have to use a modified forward pass that is differentiable through the one-hot encoding
        esm_embed_BSH = self.embed.model.forward_one_hot(sequence_one_hot=x_BSA).embeddings
        esm_embed_BH = esm_embed_BSH.mean(dim=1) # mean over the sequence length
        mask_frac = (1 - t) if t is not None else None
        x_BSA = self.classifier.forward_hierarchical(esm_embed_BH, mask_frac=mask_frac)
        return x_BSA

    def forward_embedded(self, esm_embed_BH, t=None): # batch, sequence, alphabet
        mask_frac = (1 - t) if t is not None else None
        x_BSA = self.classifier.forward_hierarchical(esm_embed_BH, mask_frac=mask_frac)
        return x_BSA

class BinnedEnsemble(torch.nn.Module):
        def __init__(self, levels_dict, label_mask=None, time_disc=0.1):
            super().__init__()
            level_4_len = len(levels_dict["level_4"])
            # if time_disc <= 0 or time_disc > 1:
            if time_disc <= 0:
                raise ValueError("time_disc must be in (0, 1]") # since need to include the endpoints for 0 and 1 in time
            if time_disc > 1:
                print("Warning, only one model will be used, time_disc effectively set to 1.0")
                n_models = 1
            else:
                n_models = int(1 / self.time_disc) + 1
            self.time_disc = time_disc
            self.output_dim = len(label_mask) if label_mask is not None else level_4_len
            self.model = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(Classifier.ESM3_EMBEDDING_SIZE, 2 * Classifier.ESM3_EMBEDDING_SIZE),
                    nn.GELU(),
                    nn.Linear(2 * Classifier.ESM3_EMBEDDING_SIZE, 2 * Classifier.ESM3_EMBEDDING_SIZE),
                    nn.GELU(),
                    nn.Linear(2 * Classifier.ESM3_EMBEDDING_SIZE, self.output_dim),
                ) for _ in range(n_models) 
            ])
            
            self.embed_time = nn.Embedding(len(self.model), len(self.model)) # to convert time to the model to use
            self.embed_time.weight = nn.Parameter(torch.eye(len(self.model)), requires_grad=False)

            if label_mask is not None:
                output_to_ec = torch.zeros((level_4_len, self.output_dim))
                for i_out, i_ec in enumerate(label_mask):
                    output_to_ec[i_ec, i_out] = 1.0
                output_to_ec = nn.Parameter(output_to_ec, requires_grad=False)
                non_label_mask = nn.Parameter(torch.ones((level_4_len)), requires_grad=False)
                non_label_mask[label_mask] = 0.0
                non_label_mask *= -1e6

                self.output_to_ec = nn.Linear(len(label_mask), level_4_len, bias=True)
                self.output_to_ec.weight = output_to_ec
                self.output_to_ec.bias = non_label_mask
            else:
                self.output_to_ec = None

            self.aggregate = ECAggregate(levels_dict)

        def forward(self, x, mask_frac): # E: ensemble, B: batch, C: class
            if len(self.model) == 1:
                model_preds_BC = self.model[0](x)
            else:
                t = 1 - mask_frac
                t_bins = (t / self.time_disc).int()
                # pred_weighting_BE = self.embed_time(t_bins)
                # model_preds_EBC = torch.stack([m(x) for m in self.model])
                # model_preds_BEC = torch.transpose(model_preds_EBC, 0, 1)
                # model_preds_BC = torch.einsum("bec,be->bc", model_preds_BEC, pred_weighting_BE)
                model_preds_BC = torch.zeros((x.shape[0], self.output_dim), device=x.device)
                for i in range(len(self.model)):
                    mask_bin = t_bins == i
                    if mask_bin.sum() > 0:
                        model_preds_BC[mask_bin] = self.model[i](x[mask_bin])
            logits_BC = nn.LogSoftmax(dim=1)(model_preds_BC)
            return logits_BC

        def forward_hierarchical(self, x, mask_frac):
            t = 1 - mask_frac if mask_frac is not None else None
            class_logits = self(x, t)
            if self.output_to_ec is None:
                ec_logits = class_logits
            else:
                ec_logits = self.output_to_ec(class_logits)
            four_level_logits = self.aggregate(ec_logits)
            return four_level_logits

        @classmethod
        def from_checkpoint(cls, checkpoint_path):
            ckpt = torch.load(checkpoint_path, map_location="cpu")
            model = cls(
                levels_dict=ckpt['levels_dict'],
                label_mask=None,
                time_disc=2.0
            )
            model.load_state_dict(ckpt['model_state_dict'])
            training_state = ckpt
            return model, training_state

class SingleClassifier(nn.Module):
    def __init__(self, classifier_hash, levels_dict, label_mask, time_disc):
        super().__init__()
        self.embed = ESM3_Embedding()
        self.classifier = BinnedEnsemble(levels_dict, label_mask, time_disc)
        checkpoint = get_best_checkpoint(classifier_hash)
        print(f"Loading classifier from {checkpoint}")
        checkpoint = torch.load(checkpoint, map_location="cpu")
        try:
            self.classifier.model.load_state_dict(checkpoint)
        except Exception:
            self.classifier.load_state_dict(checkpoint['model_state_dict']) 

    def forward(self, seqs, t=None): # batch, sequence, alphabet
        esm_embed_BH = self.embed(seqs)
        mask_frac = (1 - t) if t is not None else None
        x_LBE = self.classifier.forward_hierarchical(esm_embed_BH, mask_frac=mask_frac) # level, batch, ecn
        return x_LBE

    def forward_tokenized(self, tokenized_seqs, t=None): # batch, sequence, alphabet
        esm_embed_BH = self.embed.forward_tokenized(tokenized_seqs)
        mask_frac = (1 - t) if t is not None else None
        x_LBE = self.classifier.forward_hierarchical(esm_embed_BH, mask_frac=mask_frac)
        return x_LBE

    def forward_tokenized_w_logprobs(self, tokenized_padded_seqs_BR, t=None): # batch, sequence, alphabet
        """
        B: batch sequences
        H: esm embedding dimension
        R: sequence positions
        A: alphabet size (including special tokens)
        L: number of levels (4)
        C: number of enzyme classes (ECN)
        """
        esm_embed_BH, logits_xtilde_g_x_BSA = self.embed.forward_tokenized_w_logprobs(tokenized_padded_seqs_BR)
        mask_frac = (1 - t) if t is not None else None
        logp_y_g_x_LBC = self.classifier.forward_hierarchical(esm_embed_BH, mask_frac=mask_frac)
        return logp_y_g_x_LBC, logits_xtilde_g_x_BSA

    def forward_one_hot(self, x_BSA, t=None): # batch, sequence, alphabet
        if len(x_BSA) > 1:
            # because haven't added taking out tokenized elements below
            raise NotImplementedError("Batch size > 1 not implemented yet")
        # have to use a modified forward pass that is differentiable through the one-hot encoding
        esm_embed_BSH = self.embed.model.forward_one_hot(sequence_one_hot=x_BSA).embeddings
        esm_embed_BH = esm_embed_BSH.mean(dim=1) # mean over the sequence length
        mask_frac = (1 - t) if t is not None else None
        x_BSA = self.classifier.forward_hierarchical(esm_embed_BH, mask_frac=mask_frac)
        return x_BSA

    def forward_embedded(self, esm_embed_BH, t=None): # batch, sequence, alphabet
        mask_frac = (1 - t) if t is not None else None
        x_BSA = self.classifier.forward_hierarchical(esm_embed_BH, mask_frac=mask_frac)
        return x_BSA


class CombinedClassifier(nn.Module):
    def __init__(self, classifier_hash, discriminator_hash, levels_dict, label_mask, time_disc, preclassifier_temp, postclassifier_temp):
        super().__init__()
        self.embed = ESM3_Embedding()
        self.classifier = BinnedEnsemble(levels_dict, label_mask, time_disc)
        checkpoint = get_best_checkpoint(classifier_hash)
        print(f"Loading classifier from {checkpoint}")
        checkpoint = torch.load(checkpoint, map_location="cpu")
        self.classifier.model.load_state_dict(checkpoint)
        checkpoint_path = CHECKPOINT_FOLDER / f"run_{discriminator_hash}" / "best_model.pt"
        self.discriminator, ckpt = BinnedEnsemble.from_checkpoint(checkpoint_path)
        self.cls_1_temp = preclassifier_temp
        self.cls_2_temp = postclassifier_temp

    def forward_embedded(self, esm_embed_BH, t=None): # batch, sequence, alphabet
        mask_frac = (1 - t) if t is not None else None
        log_p_y_esm_BC = self.discriminator(esm_embed_BH, mask_frac)
        log_p_y_enz_g_xtilde_LBC = self.classifier.forward_hierarchical(esm_embed_BH, mask_frac=mask_frac)
        log_p_y_esm_BC = F.log_softmax(log_p_y_esm_BC / self.cls_1_temp, dim=1)
        log_p_y_enz_g_xtilde_LBC = [F.log_softmax(log_p_BC / self.cls_2_temp, dim=1) for log_p_BC in log_p_y_enz_g_xtilde_LBC]
        log_p_y_enz_spt_g_xtilde_LBC = []
        for i in range(len(log_p_y_enz_g_xtilde_LBC)):
            log_p_y_enz_spt_g_xtilde_LBC.append(log_p_y_enz_g_xtilde_LBC[i] + log_p_y_esm_BC[:, 0][:, None])
        return log_p_y_enz_spt_g_xtilde_LBC


class BatchedLinearLayer(nn.Module):
    """
    Indices:
    B: batch dimension
    N: number of models
    I: input dimension
    O: output dimension
    """
    def __init__(self, dim_input, dim_output, n_models):
        super().__init__()
        self.W_NIO = nn.Parameter(torch.randn(n_models, dim_input, dim_output) / math.sqrt(dim_input))
        self.b_NO = nn.Parameter(torch.zeros(n_models, dim_output))

    def forward(self, x_BNI):
        return torch.einsum("bni,nio->bno", x_BNI, self.W_NIO) + self.b_NO[None, :, :]


class BatchedProjectionLayer(nn.Module):
    """
    Indices:
    B: batch dimension
    N: number of models
    I: input dimension
    O: output dimension
    """
    def __init__(self, dim_input, dim_output, n_models):
        super().__init__()
        self.W_NIO = nn.Parameter(torch.randn(n_models, dim_input, dim_output) / math.sqrt(dim_input))

    def forward(self, x_BNI):
        return torch.einsum("bni,nio->bno", x_BNI, self.W_NIO)


class BatchedMultiMLP(nn.Module):
    """
    Indices:
    B: batch dimension
    N: number of models
    I: input dimension (Embedding dimension)
    H: hidden dimension
    O: output dimension
    """
    def __init__(self, dim_input: int, dims_hidden: List[int], dim_output: int, n_models: int):
        super().__init__()
        self.input_layer = nn.Sequential(
            BatchedLinearLayer(dim_input, dims_hidden[0], n_models),
            nn.GELU(),
            # nn.LayerNorm(dims_hidden[0])
        )
        self.hidden_layers = nn.ModuleList()
        for i in range(len(dims_hidden) - 1):
            setattr(self, f"hidden{i + 1}", nn.Sequential(
                BatchedLinearLayer(dims_hidden[i], dims_hidden[i + 1], n_models),
                nn.GELU(),
                # nn.LayerNorm(dims_hidden[i + 1])
            ))
            self.hidden_layers.append(getattr(self, f"hidden{i + 1}"))
        self.output_layer = BatchedLinearLayer(dims_hidden[-1], dim_output, n_models)
        self.n_models = n_models
        self.dim_input = dim_input
        self.dim_output = dim_output
        self.dims_hidden = dims_hidden

    def forward(self, z_BRI):
        # first layer is special, because we need to broadcast the input to all models
        seq_len = z_BRI.shape[1]
        x_BRNI = torch.tile(z_BRI[:, None, :, :], (1, self.n_models, 1, 1))
        x_BxRNI = x_BRNI.reshape(x_BRNI.shape[0] * seq_len, self.n_models, self.dim_input)
        x_BxRNH = self.input_layer(x_BxRNI)
        for i in range(len(self.hidden_layers)):
            x_BxRNH = self.hidden_layers[i](x_BxRNH)
        x_BxRNO = self.output_layer(x_BxRNH)
        logp_y_BxRNO = F.log_softmax(x_BxRNO, dim=-1)
        logp_y_BRNO = logp_y_BxRNO.reshape(x_BRNI.shape[0], seq_len, self.n_models, self.dim_output)
        return logp_y_BRNO


class MultiKeyQueryMLP(nn.Module):
    """
    Indices:
    B: batch dimension
    R: sequence dimension
    N: number of models
    I: input dimension
    O: output dimension
    E: embedding dimension
    """
    def __init__(self, dim_input: int, dims_hidden: List[int], dim_output: int, dim_embedding: int, n_models: int):
        super().__init__()
        self.W_k = nn.Sequential(
            nn.LayerNorm(dim_embedding),
            BatchedProjectionLayer(dim_embedding, dim_input, n_models)
        )
        self.W_q = nn.Sequential(
            nn.LayerNorm(dim_embedding),
            BatchedProjectionLayer(dim_embedding, dim_input, n_models)
        )
        dims_hidden = [2 * dim_input] + dims_hidden
        self.hidden_layers = nn.ModuleList()
        for i in range(1, len(dims_hidden) - 1):
            setattr(self, f"hidden{i + 1}", nn.Sequential(
                nn.Linear(dims_hidden[i - 1], dims_hidden[i]),
                nn.GELU(),
            ))
            self.hidden_layers.append(getattr(self, f"hidden{i + 1}"))
        self.hidden_layers.append(getattr(self, f"hidden{len(dims_hidden) - 1}"))
        self.output_layer = nn.Sequential(
            nn.Linear(dims_hidden[-1], dim_output),
            nn.LogSoftmax(dim=-1)
        )
        self.dim_embedding = dim_embedding
        self.dims_hidden = dims_hidden
        self.dim_output = dim_output
        self.dim_input = dim_input
        self.n_models = n_models

    def forward(self, z_BRE):
        batch_size, seq_len, _ = z_BRE.shape
        x_BRE = z_BRE
        # cls_BE = z_BRE[:, 0, :] # assume the first token is the CLS token
        mean_BE = z_BRE.mean(dim=1) # instead of cls use the mean embedding
        mean_BRE = torch.tile(mean_BE, (1, seq_len, 1))
        x_BxRE = x_BRE.reshape(batch_size * seq_len, self.dim_embedding)
        mean_BxRE = mean_BRE.reshape(batch_size * seq_len, self.dim_embedding)
        # first layer is special, we need to broadcast the same input to all N mutation projections
        x_BxRNE = x_BxRE.unsqueeze(1).expand(batch_size * seq_len, self.n_models, self.dim_embedding)
        mean_BxRNE = mean_BxRE.unsqueeze(1).expand(batch_size * seq_len, self.n_models, self.dim_embedding)
        q_BxRNI = self.W_q(x_BxRNE)
        k_BxRNI = self.W_k(mean_BxRNE)
        z_BxRN2xI = torch.cat([k_BxRNI, q_BxRNI], dim=-1)
        z_BxRxN2xI = z_BxRN2xI.reshape(batch_size * seq_len * self.n_models, 2 * self.dim_input) # flatten these so they can be input to a regular, shared MLP
        z_BxRxNH = z_BxRxN2xI
        for i in range(len(self.hidden_layers)):
            z_BxRxNH = self.hidden_layers[i](z_BxRxNH)
        logp_y_BxRxNO = self.output_layer(z_BxRxNH)
        logp_y_BRNO = logp_y_BxRxNO.reshape(batch_size, seq_len, self.n_models, self.dim_output)
        return logp_y_BRNO


class BroadcastedSimpleClassifier(nn.Module):
    """
    Indices:
    B: batch dimension
    R: sequence dimension
    N: number of models
    I: input dimension
    O: output dimension
    E: embedding dimension
    """
    def __init__(self, dim_input: int, dims_hidden: List[int], dim_output: int, n_models: int):
        super().__init__()
        self.input_layer = nn.Sequential(
            nn.Linear(dim_input, dims_hidden[0]),
            nn.GELU(),
        )
        self.hidden_layers = nn.ModuleList()
        for i in range(1, len(dims_hidden) - 1):
            setattr(self, f"hidden{i + 1}", nn.Sequential(
                nn.Linear(dims_hidden[i - 1], dims_hidden[i]),
                nn.GELU(),
            ))
            self.hidden_layers.append(getattr(self, f"hidden{i + 1}"))
        self.output_layer = nn.Sequential(
            nn.Linear(dims_hidden[-1], dim_output),
            nn.LogSoftmax(dim=-1)
        )
        self.dims_hidden = dims_hidden
        self.dim_output = dim_output
        self.dim_input = dim_input
        self.n_models = n_models

    def forward(self, z_BRE):
        batch_size, seq_len, _ = z_BRE.shape
        x_BE = torch.mean(z_BRE, dim=1) # average token embedding for the sequence
        x_BH = self.input_layer(x_BE)
        for i in range(len(self.hidden_layers)):
            x_BH = self.hidden_layers[i](x_BH)
        logp_y_BO = self.output_layer(x_BH)
        logp_y_BRNO = torch.tile(logp_y_BO[:, None, None, :], (1, seq_len, self.n_models, 1))
        return logp_y_BRNO



class ESM3_LoRA(nn.Module):
    def __init__(self, ec: str, rank: int = 16, alpha: int = 32, dropout: float = 0.05,
        bias: str = "none", modules_to_save: List[str] = [],
        targets: List[str] = [
            "attn.layernorm_qkv.1",
            "attn.out_proj",
            "output_heads.sequence_head.0",
            "output_heads.sequence_head.3"
    ]):
        super().__init__()
        self.model = ESM3.from_pretrained("esm3-sm-open-v1").cuda()
        self.model.to(dtype=torch.float32)
        self.tokenizer = self.model.tokenizers.sequence
        lora = LoraConfig(
                r=rank,
                lora_alpha=alpha,
                lora_dropout=dropout,
                bias=bias,
                target_modules=targets,
                modules_to_save=modules_to_save,
            )
        self.model = get_peft_model(self.model, lora)
        self.ec = ec

    def forward_padded_tokenized(self, padded_seqs_BR) -> torch.Tensor:
        device = next(self.model.parameters()).device
        padded_seqs_BR = padded_seqs_BR.to(device)
        # logits_config = LogitsConfig(sequence=True, return_embeddings=False, return_hidden_states=False)
        # esm_padded_seqs_BR = _BatchedESMProteinTensor(sequence=padded_seqs_BR)
        # logits_BRA = self.model.logits(esm_padded_seqs_BR, logits_config).logits.sequence
        logits_BRA = self.model(sequence_tokens=padded_seqs_BR).sequence_logits
        logp_x_g_xt_BRA = F.log_softmax(logits_BRA, dim=-1)
        return logp_x_g_xt_BRA

    @property
    def device(self):
        return next(self.model.parameters()).device
    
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
        ec = checkpoint.get('enzyme_class', 'unknown_ec')
        rank = checkpoint.get('rank', 16)
        alpha = checkpoint.get('alpha', 32)
        targets = checkpoint.get('targets', [
            "attn.layernorm_qkv.1",
            "attn.out_proj",
            "output_heads.sequence_head.0",
            "output_heads.sequence_head.3"
        ])
        model = cls(ec=ec, rank=rank, alpha=alpha, targets=targets)
        model.to(device)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        
        # Return training state for resuming
        training_state = {
            'epoch': checkpoint.get('epoch', 0),
            'step_count': checkpoint.get('step_count', 0),
            'best_loss': checkpoint.get('best_loss', float('inf')),
            'optimizer_state_dict': checkpoint.get('optimizer_state_dict', None)
        }
        
        return model, training_state