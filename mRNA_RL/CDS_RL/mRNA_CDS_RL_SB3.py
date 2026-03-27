"""
SB3 + PPO training for mRNA design with a language-model actor.
- Uses a custom Gymnasium env that emits token-id sequences as observations.
- Custom Actor-Critic policy integrates an external LM (Evo) to produce action logits
  over 64 codons, masking invalid codons per the next amino acid.
- Critic is a light MLP on the raw token ids (float-cast) for simplicity.
- Includes weighted reward combining MFE and CAI (LinearDesign-style).

Requirements (suggested versions):
  pip install stable-baselines3==2.3.0 gymnasium==0.29.1
  pip install viennarna  # for RNA.fold
  # and your Evo package providing Evo, score_sequences

Run:
  python sb3_ppo_mrna.py
"""
from __future__ import annotations
import math
import random 
from typing import Dict, List, Tuple, Optional

import numpy as np
import gymnasium as gym
from gymnasium import spaces

import torch
import torch.nn as nn
import torch.nn.functional as F

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback,EvalCallback
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.distributions import CategoricalDistribution
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.ppo import MlpPolicy  
from stable_baselines3.common.utils import obs_as_tensor
from collections import defaultdict
import RNA  # ViennaRNA
import os
import wandb
from stable_baselines3.common.evaluation import evaluate_policy
from wandb.integration.sb3 import WandbCallback
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
import multiprocessing
from functools import partial
from typing import Callable, Dict, List, Optional, Tuple, Type, Union
from stable_baselines3.common.torch_layers import FlattenExtractor
from stable_baselines3.common.utils import LinearSchedule, FloatSchedule
from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.common.monitor import Monitor
import glob
os.environ["HF_HOME"] = "/root/autodl-tmp/huggingface_cache/"
import copy



CODON_SPACE: Dict[str, str] = {
    'AAA': 'K', 'AAC': 'N', 'AAG': 'K', 'AAT': 'N',
    'ACA': 'T', 'ACC': 'T', 'ACG': 'T', 'ACT': 'T',
    'AGA': 'R', 'AGC': 'S', 'AGG': 'R', 'AGT': 'S',
    'ATA': 'I', 'ATC': 'I', 'ATG': 'M', 'ATT': 'I',
    'CAA': 'Q', 'CAC': 'H', 'CAG': 'Q', 'CAT': 'H',
    'CCA': 'P', 'CCC': 'P', 'CCG': 'P', 'CCT': 'P',
    'CGA': 'R', 'CGC': 'R', 'CGG': 'R', 'CGT': 'R',
    'CTA': 'L', 'CTC': 'L', 'CTG': 'L', 'CTT': 'L',
    'GAA': 'E', 'GAC': 'D', 'GAG': 'E', 'GAT': 'D',
    'GCA': 'A', 'GCC': 'A', 'GCG': 'A', 'GCT': 'A',
    'GGA': 'G', 'GGC': 'G', 'GGG': 'G', 'GGT': 'G',
    'GTA': 'V', 'GTC': 'V', 'GTG': 'V', 'GTT': 'V',
    'TAA': '*', 'TAC': 'Y', 'TAG': '*', 'TAT': 'Y',
    'TCA': 'S', 'TCC': 'S', 'TCG': 'S', 'TCT': 'S',
    'TGA': '*', 'TGC': 'C', 'TGG': 'W', 'TGT': 'C',
    'TTA': 'L', 'TTC': 'F', 'TTG': 'L', 'TTT': 'F'
}

AA_TO_CODON: Dict[str, List[str]] = {}
for c, a in CODON_SPACE.items():
    AA_TO_CODON.setdefault(a, []).append(c)

BASES = ['A', 'T', 'C', 'G']
CODONS = [''.join(p) for p in __import__('itertools').product(BASES, repeat=3)]


def build_codon_vocab(tokenizer):
    """根据 tokenizer 构建 codon 词表映射（自动按 token_id 排序）"""
    tokens = [f"C_{codon}" for codon in CODONS]
    token_ids = tokenizer.convert_tokens_to_ids(tokens)

    # 根据 token_id 排序
    sorted_pairs = sorted(zip(token_ids, tokens), key=lambda x: x[0])
    token_ids, tokens = zip(*sorted_pairs)

    # 构建映射表
    codon_token_ids = list(token_ids)
    codon_tokens = list(tokens)
    id2codon = {tid: tok.replace("C_", "") for tid, tok in zip(codon_token_ids, codon_tokens)}
    codon2id = {tok.replace("C_", ""): tid for tid, tok in zip(codon_token_ids, codon_tokens)}

    return codon_token_ids, codon_tokens, id2codon, codon2id



HUMAN_CODON_FREQ: Dict[str, float] = {
    "GCC": 0.3720630002581978, "GCT": 0.27442120664428954, "GCA": 0.2334538256304329, "GCG": 0.12006196746707978,
    "TGC": 0.5973460291734197, "TGT": 0.4026539708265802, "GAC": 0.5321888412017167, "GAT": 0.4678111587982833,
    "GAG": 0.5637437232657616, "GAA": 0.43625627673423845, "TTC": 0.5575527426160337, "TTT": 0.44244725738396623,
    "GGC": 0.32247660579631143, "GGA": 0.28595439265921685, "GGG": 0.23285182156809303, "GGT": 0.15871717997637866,
    "CAC": 0.5575461454940283, "CAT": 0.44245385450597174, "ATC": 0.46415209589982437, "ATT": 0.35664656028098035,
    "ATA": 0.17920134381919522, "AAG": 0.5716218828532766, "AAA": 0.42837811714672336, "CTG": 0.38356329457130806,
    "CTC": 0.20187383262035308, "CTT": 0.13613906127613423, "TTG": 0.13113815749834307, "CTA": 0.07465204555040067,
    "TTA": 0.07263360848346087, "ATG": 1.0, "AAC": 0.543927774002524, "AAT": 0.456072225997476,
    "CCC": 0.30426991603522424, "CCA": 0.2897296743805038, "CCT": 0.28179397911120213, "CCG": 0.12420643047306984,
    "CAG": 0.7205791532285734, "CAA": 0.2794208467714266, "AGA": 0.25300672524667417, "AGG": 0.24441608168474793,
    "CGG": 0.17205831819743753, "CGC": 0.15806784153944334, "CGA": 0.10107505768003534, "CGT": 0.07137597565166168,
    "AGC": 0.23701087838934892, "TCC": 0.222763435622666, "TCT": 0.18339016074037992, "TCA": 0.15002435460301997,
    "AGT": 0.14340802078259457, "TCG": 0.06340314986199058, "ACC": 0.36089385474860336, "ACA": 0.27783985102420855,
    "ACT": 0.24630664183736808, "ACG": 0.11495965238981999, "GTG": 0.4527961834084283, "GTC": 0.24272462231645905,
    "GTT": 0.18192419825072886, "GTA": 0.12255499602438379, "TGG": 1.0, "TAC": 0.5541053630754628, "TAT": 0.44589463692453724
}


class CodonAdaptationIndex:
    """Compute CAI using Sharp & Li (1987): w(c) = f(c) / max_{syn}(f).
    Returns geometric mean of w over codons (excluding stops).
    """
    def __init__(self, codon_freqs: Dict[str, float], codon_space: Dict[str, str], pseudocount: float = 0.0):
        self.codon_space = codon_space
        self.codon_freqs = {k.upper(): float(v) for k, v in codon_freqs.items()}
        self.w_table = self._build_relative_adaptiveness(pseudocount)

    def _build_relative_adaptiveness(self, pseudocount: float) -> Dict[str, float]:
        aa_max: Dict[str, float] = {}
        for codon, aa in self.codon_space.items():
            if aa == "*":
                continue
            f = self.codon_freqs.get(codon, 0.0) + pseudocount
            aa_max[aa] = max(aa_max.get(aa, 0.0), f)
        w: Dict[str, float] = {}
        for codon, aa in self.codon_space.items():
            if aa == "*":
                continue
            denom = aa_max.get(aa, 0.0)
            f = self.codon_freqs.get(codon, 0.0) + pseudocount
            w[codon] = f / denom if denom > 0 else 0.0
        return w

    def calculate(self, sequence: str) -> Optional[float]:
        seq = sequence.upper()
        log_sum, L = 0.0, 0
        for i in range(0, len(seq) - 2, 3):
            codon = seq[i:i+3]
            aa = CODON_SPACE.get(codon)
            if aa is None or aa == "*":
                continue
            w = self.w_table.get(codon, 0.0)
            if w <= 0.0:
                continue
            log_sum += math.log(w)
            L += 1
        if L == 0:
            return None
        return round(math.exp(log_sum / L), 4)


def compute_mfe(sequence: str) -> Tuple[str, float]:
    rna = sequence.upper().replace("T", "U")
    ss, mfe = RNA.fold(rna)
    return ss, float(round(mfe, 4))


def weighted_reward(mfe: float, cai: float,  lambda_cai: float = 0.5, k: float = 0.1) -> float:
    """
    Sigmoid-based scalarization:
    - mfe: mapped to [0,1] via sigmoid
    - cai: handled as before
    """
    # MFE -> sigmoid [0,1], 越低越好
    mfe_scaled = 1 / (1 + math.exp(k * mfe ))

    # CAI 部分
    if cai is None or cai <= 0:
        log_cai = -10.0
    else:
        log_cai = math.log(cai)

    # 最终 reward
    reward = mfe_scaled + lambda_cai  * log_cai
    return reward


def generate_balanced_seq(L: int) -> str:
    bases = ["A", "C", "G", "U"]
    base_counts = {b: L // 4 for b in bases}
    remainder = L % 4
    for b in random.sample(bases, remainder):
        base_counts[b] += 1
    seq_list = []
    for b in bases:
        seq_list.extend([b] * base_counts[b])
    random.shuffle(seq_list)
    return "".join(seq_list)






class MRNADesignEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, model, tokenizer, protein: str, prompt: str = "human|cds|ATG", device: str = "cuda",
                 lambda_cai: float = 0.5,rnd_model: RNDNetwork=None, rnd_optimizer=None, \
                     curiosity_scale: float = 0.05,max_len=None):
        super().__init__() 
        self.score_model = copy.deepcopy(model)
        self.tokenizer = tokenizer
        self.protein = protein  # amino-acid sequence string
        self.prompt_ids = tokenizer.convert_tokens_to_ids(prompt.split())
        self.device = device
        self.score_model.half().to(self.device)
        # sequence length in tokens: prompt_len + 3*len(protein)
        if max_len:
            self.max_len=max_len
        else:
            self.max_len = len(self.protein) + len(self.prompt_ids)-1
        
        # self.max_len = 1024
        self.mRNA_offset = len(self.prompt_ids)
        self.cai = CodonAdaptationIndex(HUMAN_CODON_FREQ, CODON_SPACE)
        # self.mfe_ref = estimate_mfe_ref_table([len(self.protein)*3], n_samples=10)
        
        self.action_space = spaces.Discrete(len(CODONS))  # choose one of 64 codons each step
        self.observation_space = spaces.Box(low=0, high=self.tokenizer.vocab_size - 1,
                                            shape=(self.max_len,), dtype=np.int64)
        self._current_tokens: List[int] = []

        self.lambda_cai = lambda_cai
        # RND共享
        self.rnd_model = rnd_model
        self.rnd_optimizer = rnd_optimizer
        self.curiosity_scale = curiosity_scale
        self.rnd_model.to(self.device)
    
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        self._current_tokens = list(self.prompt_ids)
        self.prev_mfe = 0
        self.prev_cai = 0
        self.prev_nature_score = 0
        obs = self._get_obs()
        info = {}
        return obs, info

    def _get_obs(self):
        obs = np.full((self.max_len,), fill_value=self.tokenizer.pad_token_id, dtype=np.int64)
        t = np.array(self._current_tokens, dtype=np.int64)
        obs[: len(t)] = t
        return obs

    def set_lambda(self, lambda_value: float):
        self.lambda_cai = float(lambda_value)
    
    def score_naturalness(self):
        
        def sequence_likelihood_score(logits, target_ids, eps=1e-8):

            seq_len = target_ids.size(0)
            probs = F.softmax(logits, dim=-1)  # [seq_len, vocab_size]
            target_probs = probs[torch.arange(seq_len), target_ids]  # [seq_len]
            log_likelihood = torch.sum(torch.log(target_probs + eps))  # 防止 log(0)
            naturalness = torch.exp(log_likelihood / seq_len)  # 平均每个 token 的 log-likelihood
            return naturalness.item()
        


        with torch.no_grad():
            input_tensor=torch.tensor(self._current_tokens).to(self.device)
            logits=self.score_model(input_tensor.unsqueeze(dim=0)).logits[0]
            naturalness_score=sequence_likelihood_score(logits[len(self.prompt_ids)-2:-1],input_tensor[len(self.prompt_ids)-1:])
            return naturalness_score
        
        
    def step(self, action: int):
        # append chosen codon as text
        codon = self.tokenizer.convert_ids_to_tokens(int(action)+17) 
        self._current_tokens.extend([self.tokenizer.convert_tokens_to_ids(codon)])
        
        # compute reward on full text
        text = self.tokenizer.convert_ids_to_tokens(self._current_tokens)
        # slice to CDS starting at "ATG" (prompt ends with ATG)
        cds = text[self.mRNA_offset - 1:]
        
        cds_total_len=(len(cds)*3)# -1 for the start codon ATG
        cds_seq=remove_prefix_cds(cds)
        
        nature_score=self.score_naturalness()
        if self.prev_nature_score is None:
            delta_nature = 0.0
        else:
            delta_nature = nature_score - self.prev_nature_score
        self.prev_nature_score = nature_score


        ss, mfe = compute_mfe(cds_seq)        

        if self.prev_mfe is None:
            delta_mfe = 0.0  
        else:
            delta_mfe = mfe-self.prev_mfe 
        self.prev_mfe = mfe  
        
        # --- RND curiosity reward ---
        obs_tensor = torch.tensor(self._get_obs(), dtype=torch.float32).unsqueeze(0).to(self.device)
        curiosity_reward = self.rnd_model.compute_rnd_intrinsic_reward(obs_tensor)
        
        # 更新predictor网络
        self.rnd_optimizer.zero_grad()
        curiosity_reward.backward()
        self.rnd_optimizer.step()


        cai = self.cai.calculate(cds_seq)
        if self.prev_cai is None:
            delta_cai = 0.0
        else:
            delta_cai = cai - self.prev_cai
        self.prev_cai = cai

        # nor_cai=self.lambda_cai*math.log(cai)

        base_reward = (delta_nature+delta_cai)*100-delta_mfe+self.curiosity_scale*curiosity_reward.item()

        done = len(self._current_tokens) >= self.max_len
        
        

        t = len(self._current_tokens) - len(self.prompt_ids) 
        T = self.max_len - len(self.prompt_ids)                
        progress = t / T
        
        gamma = 0
        weight = (progress ** gamma)
        reward = base_reward * weight
        

        info = {"mfe": mfe, "delta_mfe":delta_mfe, "cai": cai,"delta_cai":delta_cai, "cai_lambda":self.lambda_cai,"nature_score":nature_score,\
            "delta_nature_score":delta_nature,"curiosity_reward":curiosity_reward.item(), "ss": ss, "cds": cds_seq,"per_ep_reward": reward,"per_ep_len": len(cds)}
        return self._get_obs(), float(reward), bool(done), False, info


def make_mrna_env(protein, prompt, lambda_cai=0.5, device="cuda",seed=None,rnd_net=None,rnd_optimizer=None):
    def _init():
        env = MRNADesignEnv(
            model=LM_MODEL,
            tokenizer=TOKENIZER,
            protein=protein,
            prompt=prompt,
            device=device,  
            lambda_cai=lambda_cai,
            rnd_model=rnd_net,
            rnd_optimizer=rnd_optimizer
            
        )
        if seed is not None:
            env.reset(seed)
        return Monitor(env)
    return _init



from torch import Tensor
from typing import Tuple

# Define the RND Network class
class RNDNetwork(nn.Module):
    """
    **Overview**:
        The definition of Random Network Distillation (RND) Network. RND is a form of reward model that generates
        intrinsic rewards to encourage exploration behaviors of the agent. The main principle is to calculate the
        discrepancy between a predictor network's prediction and a randomly initialized and fixed target network's
        output as intrinsic rewards. For more details, please refer to the paper: <link https://arxiv.org/abs/1810.12894 link>.
    """

    # Initialize the RND Network class
    def __init__(self, obs_dim: int, hidden_dim: int=2048) -> None:
        super(RNDNetwork, self).__init__()

        # Define the target and predictor networks as simple 2-layer fully connected networks
        # The target network's weights are fixed, while the predictor network's weights will be updated during training
        self.target_network = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        self.predictor_network = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

    # delimiter
    # Define the forward pass of the RND Network
    def forward(self, obs: Tensor) -> Tuple[Tensor, Tensor]:
        """
        **Overview**:
            The forward function of the RND network.
            It returns the target features and the predicted features.
        Arguments:
            - obs (:obj:`Tensor`): The input observation tensor.
        Returns:
            - target_feature (:obj:`Tensor`): The target feature tensor.
            - pred_feature (:obj:`Tensor`): The predicted feature tensor.
        """
        # The target network's forward pass is done with no gradients computed
        with torch.no_grad():
            target_feature = self.target_network(obs)
        # The predictor network's forward pass
        pred_feature = self.predictor_network(obs)
        return target_feature, pred_feature

    # delimiter
    # Define the intrinsic reward computation for the RND Network
    def compute_rnd_intrinsic_reward(self, obs: Tensor) -> Tensor:
        """
        **Overview**:
            Given the input observation tensor, the RND model will compute the target and predicted features,
            and return the squared difference between them as the intrinsic reward.
        Arguments:
            - obs (:obj:`Tensor`): The input observation tensor.
        Returns:
            - rnd_reward (:obj:`Tensor`): The RND intrinsic reward tensor.
        """
        # The intrinsic reward is the squared difference between the target and predicted features
        target_feature, pred_feature = self.forward(obs)
        rnd_reward = (target_feature - pred_feature).pow(2).mean(dim=1)
        return rnd_reward




class CriticFlexible(nn.Module):
    def __init__(
        self,
        backbone=None,                # 可选：预训练模型（例如 StripedHyena, Llama 等）
        vocab_size=None,              # 当不用预训练模型时必须提供
        embed_dim=256,
        hidden_dim=256,
        use_pretrained_backbone=True, # ✅ 是否使用预训练特征提取器
        use_last_token=True,
        pad_token_id=0,
        num_layers=4                  # 非预训练时使用的 Transformer 层数
    ):
        super().__init__()
        self.use_pretrained_backbone = use_pretrained_backbone
        self.use_last_token = use_last_token

        if use_pretrained_backbone:
            assert backbone is not None, "use_pretrained_backbone=True 时必须提供 backbone"
            self.backbone = backbone
            embed_dim = backbone.config.embed_dim
            self.pad_token_id = backbone.config.pad_token_id
        else:
            assert vocab_size is not None, "use_pretrained_backbone=False 时必须提供 vocab_size"
            self.pad_token_id = pad_token_id
            # 自建一个 embedding + Transformer 编码器
            self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_token_id)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=embed_dim, nhead=4, dim_feedforward=hidden_dim, batch_first=True
            )
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 通用 MLP（输出 value）
        self.mlp = nn.Sequential(
            nn.ReLU(),
            nn.Linear(embed_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        ).to(torch.float32)


        for name, param in self.named_parameters():
            print(f"{name} training: {param.requires_grad}")
            
    def forward(self, x):
        """
        x: (B, L)  token ids
        """
        attention_mask = (x != self.pad_token_id).long()

        if self.use_pretrained_backbone:
           
            outputs = self.backbone(
                x.long(),
                attention_mask=attention_mask,
                output_hidden_states=True
            )
            hidden = outputs.hidden_states[-1]  # (B, L, embed_dim)
        else:
            # --- 使用自建 encoder 提取特征 ---
            embedded = self.embedding(x.long())
            hidden = self.encoder(embedded, src_key_padding_mask=~attention_mask.bool())

        # --- 特征汇聚 ---
        if self.use_last_token:
            seq_lengths = attention_mask.sum(dim=1)
            last_token_indices = seq_lengths - 1
            idx = last_token_indices.view(-1, 1, 1).expand(-1, 1, hidden.size(-1))
            features = hidden.gather(1, idx).squeeze(1)
        else:
            mask = attention_mask.unsqueeze(-1)
            features = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)

        # --- 输出 value ---
        value = self.mlp(features)
        return value.float()








class LMActorCriticPolicy(ActorCriticPolicy):
    """Actor: external LM produces masked logits over 64 codons.
    Critic: simple MLP on raw token ids (float-cast).
    tokenizer must provide: pad_id, tokenize(str)->List[int], detokenize_batch(List[int] or Tensor)->List[str]
    model must be consumable by score_sequences(seq_list, model, tokenizer) -> List[float] (higher is better).
    """

    def __init__(self, *args, lm_model=None, tokenizer=None, protein: str = "",
                 prompt: str = "human|cds|ATG", hidden_dim: int = 1024, cai_lambda=0.5, **kwargs):
        policy_kwargs = kwargs.pop("policy_kwargs", {})
        policy_kwargs.setdefault("features_extractor_class", FlattenExtractor)
        policy_kwargs.setdefault("net_arch", [])  # we won't use default pi/vf MLPs
        super().__init__(*args, **kwargs)

        self.lm_model = lm_model
        self.tokenizer = tokenizer
        self.protein = protein
        self.prompt_ids = tokenizer.convert_tokens_to_ids(prompt.split())
        self.hidden_dim = hidden_dim

        obs_dim = int(np.prod(self.observation_space.shape))
        self.critic_mlp = CriticFlexible(backbone=self.lm_model,use_pretrained_backbone=True)
        # distribution helper (categorical over 64 codons)
        self.dist = CategoricalDistribution(self.action_space.n)

        self.codon_token_ids, self.CODON_TOKENS, ID2CODON, CODON2ID = build_codon_vocab(tokenizer)
        
        
        
        self.lambda_cai = torch.nn.Parameter(torch.tensor(cai_lambda, dtype=torch.float32))
                

        self.optimizer = self.optimizer_class(self.parameters(), **self.optimizer_kwargs)

        self.to(self.device)


    def _build(self, lr_schedule) -> None:
        pass

    
    def _lm_action_logits(self, obs_ids: torch.Tensor) -> torch.Tensor:
        """
        Build action logits for each env in batch using the external LM and codon masking.
        obs_ids: (B, L) int64 tensor of token ids.
        Returns: (B, max_num_codons) logits tensor.
        """
        device = obs_ids.device
        B, L = obs_ids.shape

        mask = (obs_ids != self.tokenizer.pad_token_id)
        lengths = mask.sum(dim=1)
        max_len = lengths.max().item()
        lm_input = obs_ids[:, :max_len]

        # ----------- 2. LM logits -----------
        logits = self.lm_model(lm_input).logits   # (B, pad_len, vocab_size)

        # ----------- 3. 计算每个样本 AA 的位置 -----------
        target_token_id = self.tokenizer.convert_tokens_to_ids("<generate_CDS>")
        target_pos = (lm_input == target_token_id).int().argmax(dim=1)
        AA_idx_in_protein = (lengths - target_pos).abs()-1
        AA_idx = (lengths - 1).squeeze(0) 

        batch_idx = torch.arange(logits.size(0), device=logits.device)
        lm_logits = logits[batch_idx, AA_idx, :]

        # ----------- 5. 每个样本对应的 valid codon -----------

        valid_idx_list = []
        for i in range(B):
            b_AA_idx=int(AA_idx_in_protein[i])
            target_aa = self.protein[b_AA_idx] if 0 < b_AA_idx < len(self.protein) else None
            valid_codons = AA_TO_CODON.get(target_aa, CODONS)
            idx = [self.tokenizer.convert_tokens_to_ids(f"C_{c}") for c in valid_codons]
            valid_idx_list.append(idx)

        device = lm_logits.device
        mask = torch.zeros_like(lm_logits, dtype=torch.bool, device=device)
        for i, idx in enumerate(valid_idx_list):
            mask[i].scatter_(0, torch.tensor(idx, device=lm_logits.device), True) 
        lm_logits = torch.where(mask, lm_logits, torch.full_like(lm_logits, float(-1e8)))
        
        lm_logits=lm_logits[:,torch.tensor(self.codon_token_ids)]
        
        
        return lm_logits  # (B, max_num_codons)
    
    

    
    
    def _lm_action_logits_test(self, obs_ids) -> torch.Tensor:
        """Build action logits for each env in batch using the external LM and codon masking.
        obs_ids: (B, L) int64 tensor of token ids.
        Returns: (B, 64) logits tensor.
        """        
        B, L = obs_ids.shape
        device = obs_ids.device

        pad_mask = (obs_ids == self.tokenizer.pad_token_id)
        first_pad_idx = torch.argmax(pad_mask.int(), dim=1)


        logits=self.lm_model(obs_ids).logits
        batch_idx = torch.arange(logits.size(0), device=logits.device)
        logits = logits[batch_idx, first_pad_idx-1, :][...,torch.arange(17,81).long()]

        return logits
    
    # ---- Override policy forward passes ----
    def forward(self, obs, deterministic: bool = False):
        obs = obs.to(self.device)
        # actor logits via LM
        action_logits = self._lm_action_logits(obs.long())
        distribution = self.dist.proba_distribution(action_logits=action_logits)
        # critic value
        flat_obs = obs.float().view(obs.size(0), -1)
        values = self.critic_mlp(flat_obs)

        actions = distribution.get_actions(deterministic=deterministic)
        log_prob = distribution.log_prob(actions)
        return actions, values, log_prob

    def _get_action_dist_from_latent(self, latent_pi: torch.Tensor):
        # We bypass latent_pi; distribution is produced in forward()
        # This method is still called by some SB3 internals; return a dummy
        return self.dist

    def _predict(self, observation: torch.Tensor, deterministic: bool = False) :
        """
        Get the action according to the policy for a given observation.

        :param observation:
        :param deterministic: Whether to use stochastic or deterministic actions
        """
        action_logits = self._lm_action_logits(observation.long())
        distribution = self.dist.proba_distribution(action_logits=action_logits)
        return distribution.get_actions(deterministic=deterministic)


    
    def evaluate_actions(self, obs: torch.Tensor, actions: torch.Tensor):
        obs = obs.to(self.device)
        action_logits = self._lm_action_logits(obs.long())
        distribution = self.dist.proba_distribution(action_logits=action_logits)
        log_prob = distribution.log_prob(actions)
        entropy = distribution.entropy()
        flat_obs = obs.float().view(obs.size(0), -1)
        values = self.critic_mlp(flat_obs)
        return values, log_prob, entropy

    def predict_values(self, obs: torch.Tensor) :
        """
        Get the estimated values according to the current policy given the observations.

        :param obs: Observation
        :return: the estimated values.
        """
        values = self.critic_mlp(obs)
        return values




class EpisodeMetricCallback(BaseCallback):
    def __init__(self, eval_env=None, eval_freq=100, n_eval_episodes=5, verbose: int = 0, full_episode_table="./full_ep_table.csv"):
        """
        :param eval_env: 用于评估的环境（通常是独立于训练的环境）
        :param eval_freq: 每隔多少个 step 执行一次评估
        :param n_eval_episodes: 每次评估多少个 episode
        :param verbose: 日志等级
        """
        super().__init__(verbose)
        self.eval_env = eval_env
        self.eval_freq = eval_freq
        self.n_eval_episodes = n_eval_episodes
        self.last_eval_step = 0  
        self.full_episode_table_path = full_episode_table
        with open(self.full_episode_table_path, "w") as f:
            f.write("env_id,sequence,ss,cai,mfe,naturalness,reward,length\n")
        self.full_ep_bs = 10
        self.episode_buffer = []

    
    def _on_step(self) -> bool:
        """Callback executed at each training step."""

        infos = self.locals.get("infos", [])

        if infos:
            stats = defaultdict(list)

            for env_id, info in enumerate(infos):
                if "episode" in info:
                    ep_info = info["episode"]
                    # 记录 SB3 logger
                    self.logger.record("full_episode/return", ep_info.get("r"))
                    self.logger.record("full_episode/length", ep_info.get("l"))

                    line = (
                        f"{env_id},{info.get('cds','')},"
                        f"{info.get('ss','')},{info.get('cai',0.0)},{info.get('mfe',0.0)},{info.get('nature_score',0.0)},"
                        f"{ep_info.get('r',0.0)},{ep_info.get('l',0)}\n"
                    )
                    self.episode_buffer.append(line)

                for key in ["mfe", "delta_mfe", "cai","delta_cai", "per_ep_reward", "per_ep_len","nature_score","delta_nature_score","curiosity_reward"]:
                    if key in info and info[key] is not None:
                        # self.logger.record(f"mRNA/{key}", info[key])
                        stats[key].append(info[key])

            log_dict = {}
            for key, values in stats.items():
                values = np.array(values)
                log_dict[f"{key}_mean"] = float(np.mean(values))
                log_dict[f"{key}_std"]  = float(np.std(values))
                
            for key, value in log_dict.items():
                self.logger.record(f"mRNA/{key}", value)
                
            if len(self.episode_buffer) >= self.full_ep_bs:
                with open(self.full_episode_table_path, "a") as f:
                    f.writelines(self.episode_buffer)
                self.episode_buffer.clear()
                wandb.save(self.full_episode_table_path, policy="now")
        
        return True

    def _on_rollout_start(self) -> None:
        lambda_value = self.model.policy.lambda_cai.item()
        # 同步到所有子环境
        self.training_env.env_method("set_lambda", lambda_value)
        return True


class LimitedCheckpointCallback(CheckpointCallback):
    def __init__(self, save_freq, save_path, name_prefix="model", max_to_keep=10, verbose=1):
        super().__init__(save_freq=save_freq, save_path=save_path, name_prefix=name_prefix, verbose=verbose)
        self.max_to_keep = max_to_keep

    def _on_step(self) -> bool:
        result = super()._on_step()

        if self.save_path is not None:
            model_files = sorted(
                glob.glob(os.path.join(self.save_path, f"{self.name_prefix}_*.zip")),
                key=os.path.getmtime
            )
            if len(model_files) > self.max_to_keep:
                for old_model in model_files[:-self.max_to_keep]:
                    try:
                        os.remove(old_model)
                        if self.verbose:
                            print(f"🧹 Removed old checkpoint: {old_model}")
                    except Exception as e:
                        print(f"⚠️ Error deleting {old_model}: {e}")
        return result

if __name__ == "__main__":
    import sys
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))
    from mRNA_LM.modeling_transformer.modeling_mrna_lm import mRNA_LMForCausalLM
    from transformers import PreTrainedTokenizerFast
    from utils.utils import prefix_amino_acid,prefix_utr,prefix_cds,remove_prefix_amino_acid,remove_prefix_utr,remove_prefix_cds
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.vec_env import SubprocVecEnv,DummyVecEnv

    
    
    
    checkpoint_save_path="/root/autodl-tmp/mRNA_RLGen/ckpt/mRNA_LM"
    save_base_dir="./RL_MO_RND"
    log_path=os.path.join(save_base_dir, "sb3_log_lm")
    model_save_path=os.path.join(save_base_dir, "model_checkpoints")



    train_n_envs=1
    lr=3e-5

    TOKENIZER = PreTrainedTokenizerFast.from_pretrained(checkpoint_save_path)
    LM_MODEL = mRNA_LMForCausalLM.from_pretrained(checkpoint_save_path)

    # LM_MODEL.apply(lambda module: 
    # module.reset_parameters() if hasattr(module, "reset_parameters") else None
    # )

    
    for name, param in LM_MODEL.named_parameters():
        
        param.requires_grad = True

    cai_lambda=0
    protein = "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTFSYGVQCFSRYPDHMKQHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKNGIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITHGMDELYK*"
    A_protein=" ".join(prefix_amino_acid(protein))
    prompt=f"<species> S_HUMAN </species> | <protein> {A_protein[:-1]} </protein> | <generate_CDS> C_ATG"
    
    ep_len = len(protein) + len(prompt.split())-1
    
    RND_net=RNDNetwork(obs_dim=ep_len)
    rnd_optimizer = torch.optim.Adam(RND_net.predictor_network.parameters(), lr=1e-4)
    # train_env = MRNADesignEnv(model=LM_MODEL, tokenizer=TOKENIZER,max_len=ep_len,\
    #     protein=protein, prompt=prompt, lambda_cai=cai_lambda,rnd_model=RND_net,rnd_optimizer=rnd_optimizer)
    
    

    
    train_env_fns = [make_mrna_env(protein, prompt,cai_lambda,seed=i,rnd_net=RND_net,rnd_optimizer=rnd_optimizer) for i in range(train_n_envs)]
    train_vec_env = SubprocVecEnv(train_env_fns)


    eval_env_fns = [make_mrna_env(protein, prompt, cai_lambda, seed=i,rnd_net=RND_net,rnd_optimizer=rnd_optimizer) for i in range(1)]
    eval_vec_env = SubprocVecEnv(eval_env_fns)

    
    
    wandb.init(project="mRNA_RL", name="ppo_run_custom",  save_code=True,sync_tensorboard=True)


    latest_checkpoint = None
    if os.path.exists(model_save_path):
        ckpts = sorted([f for f in os.listdir(model_save_path) if f.endswith(".zip")])
        if ckpts:
            latest_checkpoint = os.path.join(model_save_path, ckpts[-1])
            print(f"🟢 Found checkpoint: {latest_checkpoint}")
        else:
            print("⚪ No checkpoint found, training from scratch.")
    else:
        os.makedirs(model_save_path, exist_ok=True)

    if latest_checkpoint:
        model = PPO.load(latest_checkpoint, env=train_vec_env, device="auto")
        print(f"✅ Resumed from checkpoint: {latest_checkpoint}")
        
    else:
        model = PPO(
            LMActorCriticPolicy,
            train_vec_env,
            learning_rate=lr,
            n_steps=50,
            target_kl=0.2,
            batch_size=16,
            n_epochs=4,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.02,
            policy_kwargs=dict(
                lm_model=LM_MODEL,
                tokenizer=TOKENIZER,
                protein=protein,
                prompt=prompt,
                hidden_dim=LM_MODEL.config.embed_dim,
                cai_lambda=cai_lambda,
            ),
            verbose=2,
            device="auto",
            tensorboard_log=log_path,
        )
        print("🆕 Initialized new PPO model")

    episode_callback = EpisodeMetricCallback(verbose=2)
    wandb_callback = WandbCallback(
        gradient_save_freq=100,
        verbose=2,
    )
    checkpoint_callback = LimitedCheckpointCallback(
        save_freq=1000,     
        save_path=model_save_path,
        name_prefix="ppo_mrna",
        max_to_keep=10,        
    )
    eval_callback = EvalCallback(
        eval_vec_env,
        best_model_save_path="./eval_best_model",  
        log_path="./eval_logs",              
        eval_freq=1000,                        
        n_eval_episodes=1,                       
        deterministic=True,                       
        render=False                               
    )
    
    callback = CallbackList([wandb_callback, episode_callback, checkpoint_callback,eval_callback])
    model.learn(total_timesteps=1_000_000, callback=callback)

    # Test a rollout
    obs, info = eval_vec_env.reset()
    done = False
    total_r = 0.0
    while not done:
        action, _ = model.predict(obs, deterministic=False)
        obs, reward, terminated, truncated, info = eval_vec_env.step(action)
        done = terminated or truncated
        total_r += reward
    print("Test episodic return:", total_r)
