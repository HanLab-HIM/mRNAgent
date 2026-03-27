from tqdm import tqdm
import sys


sys.path.append("/root/autodl-tmp/full_mRNA_pretrain/src/")

from mRNA_LM.modeling_transformer.configuration_mrna_lm import mRNA_LMConfig
from mRNA_LM.modeling_transformer.modeling_mrna_lm import mRNA_LMModel, mRNA_LMForCausalLM, mRNA_LMForSequenceClassification
import torch
from transformers import LogitsProcessorList, LogitsProcessor, PreTrainedTokenizerFast
from utills import prefix_amino_acid, remove_prefix_cds,remove_prefix_utr
from collections import defaultdict
import random



class UTRConstraintProcessor(LogitsProcessor):
    def __init__(self,  tokenizer,allow_extend_5prime=True, allow_extend_3prime=True):
        self.tokenizer = tokenizer
        self.allow_extend_5prime = allow_extend_5prime
        self.allow_extend_3prime = allow_extend_3prime

    def __call__(self, input_ids, scores):
        allowed_tokens = ["U_A", "U_C", "U_T", "U_G", "<|eos|>"]

        if self.allow_extend_5prime:
            allowed_tokens.append("</extend_5prime>")

        if self.allow_extend_3prime:
            allowed_tokens.append("</extend_3prime>")
        
        allowed_ids = self.tokenizer.convert_tokens_to_ids(allowed_tokens)
        mask = torch.full_like(scores, float('-inf'))
        mask[:, allowed_ids] = 0

        return scores + mask


import json
# === RL 模型 ===
model_path = "/root/autodl-tmp/full_mRNA_pretrain/src/mRNA_RL/UTR_PPO_output/UTR5_len80_UTR3_len120/checkpoint-11490"
reward_model_path="/root/autodl-tmp/full_mRNA_pretrain/src/reward_model/checkpoint-383000"

lm_model = mRNA_LMForCausalLM.from_pretrained(model_path)
tokenizer = PreTrainedTokenizerFast.from_pretrained(model_path)
reward_model = mRNA_LMForSequenceClassification.from_pretrained(reward_model_path)
CDs_prompt_path="/root/autodl-tmp/full_mRNA_pretrain/data/UTR_PPO_GFP_prompt/utr_prompts.jsonl"

# # === Protein 输入 ===
# protein = "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTFSYGVQCFSRYPDHMKQHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKNGIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITHGMDELYK*"

# A_protein = " ".join(prefix_amino_acid(protein[:-1]))
# prompt_text = f"<species> S_HUMAN </species> | <protein> {A_protein} </protein> | <generate_CDS>"

prompts = []
with open(CDs_prompt_path, "r", encoding="utf-8") as f:
    for line in f:
        prompts.append(json.loads(line)["prompt"])
        
utr_processor = UTRConstraintProcessor(tokenizer)
logits_processors = LogitsProcessorList([utr_processor])


total_generate = 100
batch_size = 8 # same prompt per batch
num_batches = (total_generate + batch_size - 1) // batch_size

out_path = "UTR_PPO_RL_gen.csv"


lm_model.to("cuda")
reward_model.to("cuda")
lm_model.eval()
reward_model.eval()
with open(out_path, "a+", encoding="utf-8") as fout:
    fout.write("UTR5,UTR3,CDS,predicted_reward\n")
    with torch.no_grad():
        for _ in tqdm(range(num_batches), desc="RL Batch generating"):
            for prompt in random.sample(prompts, k=num_batches):
                prompt_ids = torch.tensor(tokenizer.convert_tokens_to_ids(prompt.split())).unsqueeze(0).to("cuda")
                if "<extend_3prime>" in prompt.split():
                    idx = prompt.split().index("<extend_3prime>")
                    logits_processors[0].allow_extend_3prime = True
                    logits_processors[0].allow_extend_5prime = False
                else:   
                    idx =prompt.split().index("<extend_5prime>")
                    logits_processors[0].allow_extend_3prime = False
                    logits_processors[0].allow_extend_5prime = True
                    

                gen_ids = lm_model.generate(
                    input_ids=prompt_ids,
                    max_new_tokens=256,
                    do_sample=True,
                    temperature=1.2,
                    top_k=10,
                    top_p=1.0,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    logits_processor=logits_processors,
                    num_return_sequences=batch_size,
                )

                # decode & save
                for seq in gen_ids:
                    
                    reward=reward_model(seq.to("cuda").unsqueeze(0),\
                        attention_mask=(seq!=tokenizer.pad_token_id).long().unsqueeze(0)).logits.item()
                    
                    toks = tokenizer.convert_ids_to_tokens(seq)[prompt_ids.shape[1]:]
                    toks =[tok for tok in toks if tok not in ["<|pad|>"]]
                    if "<extend_3prime>" in prompt.split():
                        CDs_seq = prompt.split()[idx+1:]
                        CDs_seq=remove_prefix_cds(CDs_seq)
                        utr = remove_prefix_utr(toks[:-1])
                        fout.write(f"{None},{utr},{CDs_seq},{reward}\n")

                    else:
                        Kozak_token=[]
                        
                        for K_idx,token in enumerate(prompt.split()):
                            if token.startswith("U_"):
                                if Kozak_token==[] :
                                    sep_idx=K_idx
                                    CDs_seq = prompt.split()[idx+1:K_idx]
                                Kozak_token.append(token)
                        toks=Kozak_token + toks        
                        CDs_seq=remove_prefix_cds(CDs_seq)[::-1]
                        utr = remove_prefix_utr(toks[:-1][::-1])
                        fout.write(f"{utr},{None},{CDs_seq},{reward}\n")


