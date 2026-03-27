# src/tokenizer.py
import os
from tokenizers import Tokenizer, decoders
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.processors import ByteLevel as ByteLevelProcessor
from tokenizers.models import BPE
from tokenizers.normalizers import NFKC
from transformers import PreTrainedTokenizerFast

# ---------------------------
# 1. 定义词表
# ---------------------------
# CDS: 所有64个三联密码子
bases = ["A", "C", "G", "T"]
codons = ["C_"+a+b+c for a in bases for b in bases for c in bases]  # 64
# UTR: 单碱基
utr_bases = ["U_A", "U_C", "U_T", "U_G"]

amino_acid_tokens = [
    "A_A",  # Alanine
    "A_R",  # Arginine
    "A_N",  # Asparagine
    "A_D",  # Aspartic acid
    "A_C",  # Cysteine
    "A_Q",  # Glutamine
    "A_E",  # Glutamic acid
    "A_G",  # Glycine
    "A_H",  # Histidine
    "A_I",  # Isoleucine
    "A_L",  # Leucine
    "A_K",  # Lysine
    "A_M",  # Methionine
    "A_F",  # Phenylalanine
    "A_P",  # Proline
    "A_S",  # Serine
    "A_T",  # Threonine
    "A_W",  # Tryptophan
    "A_Y",  # Tyrosine
    "A_V",  # Valine
    "A_X"   # Unknown
]

species_tokens = [
    "S_HUMAN",
    "S_MOUSE",
    "S_RAT",
    "S_CHICKEN",
    "S_ZEBRAFISH",
    "S_FLY",
    "S_WORM",
    "S_YEAST",
    "S_ECOLI",
    "S_COW",
    "S_PIG",
    "S_DOG",
    "S_CAT",
    "S_RABBIT",
    "S_HORSE",
    "S_FROG",
    "S_MONKEY",
    "S_CHIMPANZEE",
    "S_TIGER",
    "S_LIZARD"
]

special_tokens = ["<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>", "<|sep|>", "<|mask|>","<species>","</species>","<protein>","</protein>","<generate_CDS>","</generate_CDS>", \
    "<extend_5prime>","</extend_5prime>","<extend_3prime>","</extend_3prime>","|"]

# 合并所有 tokens 并去重
tokens = special_tokens + codons + utr_bases + amino_acid_tokens+species_tokens
tokens = list(dict.fromkeys(tokens))

# 构建连续 vocab
vocab = {tok: idx for idx, tok in enumerate(tokens)}

# ---------------------------
# 2. 初始化 BPE tokenizer
# ---------------------------
tokenizer = Tokenizer(BPE(vocab=vocab, merges=[]))
tokenizer.normalizer = NFKC()
tokenizer.pre_tokenizer = ByteLevel()
tokenizer.decoder = decoders.ByteLevel()
tokenizer.post_processor = ByteLevelProcessor(add_prefix_space=True, trim_offsets=True)

# ---------------------------
# 3. HuggingFace 兼容
# ---------------------------
hf_tokenizer = PreTrainedTokenizerFast(
    tokenizer_object=tokenizer,
    bos_token="<|bos|>",
    eos_token="<|eos|>",
    pad_token="<|pad|>",
    unk_token="<|unk|>",   # 未知 token
    sep_token="<|sep|>",   # 分隔符 token
    mask_token="<|mask|>", # MLM 掩码 token
)

# ---------------------------
# 4. 保存 tokenizer
# ---------------------------
save_path = "tokenizer_configs2"
os.makedirs(save_path, exist_ok=True)
hf_tokenizer.save_pretrained(save_path)

print(f"Tokenizer saved to {save_path}")
print(f"总 tokens 数: {len(tokens)}")
print(f"特殊 tokens: {hf_tokenizer.all_special_tokens}")
