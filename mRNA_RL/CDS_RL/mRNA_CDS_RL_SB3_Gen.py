from tqdm import tqdm
import sys
from stable_baselines3 import PPO

sys.path.append("/root/autodl-tmp/full_mRNA_pretrain/src/")

from mRNA_LM.modeling_transformer.configuration_mrna_lm import mRNA_LMConfig
from mRNA_LM.modeling_transformer.modeling_mrna_lm import mRNA_LMModel, mRNA_LMForCausalLM, mRNA_LMForSequenceClassification
import torch
from transformers import LogitsProcessorList, LogitsProcessor, PreTrainedTokenizerFast
from utills import prefix_amino_acid, remove_prefix_cds
from Bio.Data import CodonTable
from collections import defaultdict


# =============================================================
#                  AA → Codons 映射构建
# =============================================================
def build_AA_to_codons(tokenizer, table_name="Standard"):
    table = CodonTable.unambiguous_dna_by_name[table_name]

    forward = table.forward_table
    stop_codons = table.stop_codons

    aa_to_codons = defaultdict(list)
    for codon, aa in forward.items():
        aa_to_codons[aa].append(codon)

    AA_to_tokenids = {}
    for aa, codons in aa_to_codons.items():
        ids = [
            tokenizer.convert_tokens_to_ids("C_" + codon)
            for codon in codons
        ]
        AA_to_tokenids[aa] = [x for x in ids if x is not None]

    stop_ids = [
        tokenizer.convert_tokens_to_ids("C_" + codon)
        for codon in stop_codons
    ]
    AA_to_tokenids["*"] = [x for x in stop_ids if x is not None]

    return AA_to_tokenids


# =============================================================
#                   CDS 约束 processor
# =============================================================
class CDSConstraintProcessor(LogitsProcessor):
    def __init__(self, aa_seq, tokenizer):
        self.aa_seq = aa_seq
        self.AA_to_codons = build_AA_to_codons(tokenizer)
        self.tokenizer = tokenizer

    def __call__(self, input_ids, scores):
        batch, vocab = scores.shape

        # prompt 的 token 长度
        current_pos = input_ids.shape[1] - len(self.aa_seq) - 7

        # normal AA coding region
        if current_pos < len(self.aa_seq):
            aa = self.aa_seq[current_pos]
            allowed = self.AA_to_codons[aa]
            mask = torch.full_like(scores, float('-inf'))
            mask[:, allowed] = 0
            scores = scores + mask

        # force EOS on last AA
        if current_pos == len(self.aa_seq):
            eos_id = self.tokenizer.eos_token_id
            mask = torch.full_like(scores, float('-inf'))
            mask[:, eos_id] = 0
            scores = mask

        return scores


# =============================================================
#                  MAIN BATCH GENERATION
# =============================================================

# === RL 模型 ===
rl_path = "/root/autodl-tmp/full_mRNA_pretrain/src/mRNA_RL/RL_MO_RND/model_checkpoints/ppo_mrna_996000_steps.zip"
model = PPO.load(rl_path, device="cuda")

lm_model = model.policy.lm_model
tokenizer = model.policy.tokenizer

# === Protein 输入 ===
protein = "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTFSYGVQCFSRYPDHMKQHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKNGIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITHGMDELYK*"

A_protein = " ".join(prefix_amino_acid(protein[:-1]))
prompt_text = f"<species> S_HUMAN </species> | <protein> {A_protein} </protein> | <generate_CDS>"

prompt_ids = torch.tensor(
    tokenizer.convert_tokens_to_ids(prompt_text.split())
).unsqueeze(0).to("cuda")

cds_processor = CDSConstraintProcessor(protein, tokenizer)
logits_processors = LogitsProcessorList([cds_processor])

# -------------------------
# generation parameters
# -------------------------
total_generate = 2000
batch_size = 8
num_batches = (total_generate + batch_size - 1) // batch_size

out_path = "SB3_RL_PPO_CDS_gen.csv"

# =============================================================
#                  生成 + 保存
# =============================================================
with open(out_path, "a+", encoding="utf-8") as fout:
    fout.write("sequence\n")
    with torch.no_grad():
        for _ in tqdm(range(num_batches), desc="RL Batch generating"):

            gen_ids = lm_model.generate(
                input_ids=prompt_ids,
                max_length=1000,
                do_sample=True,
                temperature=1.0,
                top_k=10,
                top_p=1.0,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                logits_processor=logits_processors,
                num_return_sequences=batch_size,
            )

            # decode & save
            for seq in gen_ids:
                toks = tokenizer.convert_ids_to_tokens(seq)[prompt_ids.shape[1]:]
                cds = remove_prefix_cds(toks[:-1])
                fout.write(cds + "\n")
