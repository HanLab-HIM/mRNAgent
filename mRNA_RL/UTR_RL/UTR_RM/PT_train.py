# from_scratch_mRNA_train.py

import os
import argparse
import torch
from datasets import load_dataset, load_from_disk
from transformers import (
    PreTrainedTokenizerFast,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)
from config import FL_mRNAGen_Config
from modeling_FLmRNAGen import FLmRNAGenForCausalLM  
from transformers import logging

logging.set_verbosity_info()   # 设置全局日志等级
logging.enable_default_handler()
logging.enable_explicit_format()

def tokenize_with_sliding_window(examples, tokenizer, max_length=4096, stride=2048, pad_token_id=None):
    """
    拼接文本 -> 转 token id -> 滑窗切分 -> 保留 attention_mask
    最后一段不足 max_length 时进行 pad
    """
    eos_id = tokenizer.eos_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.pad_token_id

    if isinstance(examples["text"], str):
        texts = [examples["text"]]
    else:
        texts = examples["text"]

    # 拼接所有文本，加 eos
    all_ids = []
    for text in texts:
        tokens = text.split()
        ids = tokenizer.convert_tokens_to_ids(tokens)
        ids.append(eos_id)
        all_ids.extend(ids)

    # 滑窗切分
    input_ids, attention_masks = [], []
    for i in range(0, len(all_ids), stride):
        chunk = all_ids[i:i + max_length]

        if len(chunk) < max_length:  # pad
            pad_len = max_length - len(chunk)
            chunk = chunk + [pad_token_id] * pad_len
            attn_mask = [1] * (max_length - pad_len) + [0] * pad_len
        else:
            attn_mask = [1] * max_length

        input_ids.append(chunk)
        attention_masks.append(attn_mask)

        if i + max_length >= len(all_ids):
            break

    return {"input_ids": input_ids, "attention_mask": attention_masks}

class CustomTrainer(Trainer):
    def __init__(self, *args, tokenizer=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.tokenizer = tokenizer

    def save_model(self, output_dir=None, _internal_call=False):
        super().save_model(output_dir, _internal_call)
        if self.tokenizer is not None:
            self.tokenizer.save_pretrained(output_dir)

def main(args):
    # ========== 1. 加载 tokenizer & config ==========
    tokenizer = PreTrainedTokenizerFast.from_pretrained(args.tokenizer_path)
    vocab_size=len(tokenizer)
    from mRNA_LM.modeling_transformer.configuration_mrna_lm import mRNA_LMConfig
    from mRNA_LM.modeling_transformer.modeling_mrna_lm import mRNA_LMForCausalLM
    config=mRNA_LMConfig(vocab_size_emb=vocab_size,vocab_size_lm_head=vocab_size,bos_token_id=tokenizer.bos_token_id,eos_token_id=tokenizer.eos_token_id)
    model=mRNA_LMForCausalLM(config=config)

    # config = FL_mRNAGen_Config.from_pretrained(args.tokenizer_path)
    # model = FLmRNAGenForCausalLM(config).to("cuda")

    # ========== 2. 加载/预处理数据 ==========
    if os.path.exists(args.cache_path):
        print("Loading tokenized dataset from disk...")
        tokenized_datasets = load_from_disk(args.cache_path)
    else:
        print("Tokenizing dataset...")
        dataset = load_dataset("text", data_files=args.data_file)

        tokenized_datasets = dataset.map(
            lambda examples: tokenize_with_sliding_window(
                examples,
                tokenizer,
                max_length=args.max_length,
                stride=args.stride,
                pad_token_id=tokenizer.pad_token_id,
            ),
            batched=True,
            remove_columns=["text"],
        )

        tokenized_datasets = tokenized_datasets["train"].train_test_split(
            test_size=args.val_ratio, seed=args.seed
        )
        tokenized_datasets.save_to_disk(args.cache_path)

    # ========== 3. Data Collator ==========
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    # ========== 4. Training Arguments ==========
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum_steps,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        eval_strategy="steps",
        save_total_limit=args.save_total_limit,
        bf16=torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8,
        dataloader_num_workers=args.num_workers,
        gradient_checkpointing=args.grad_ckpt,
        save_safetensors=not args.disable_safetensors,
        report_to="wandb",
        logging_first_step=True,
        lr_scheduler_type="cosine",
    )

    # ========== 5. Trainer ==========
    trainer = CustomTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["test"],
        data_collator=data_collator,
        tokenizer=tokenizer
    )

    # ========== 6. 训练 ==========
    trainer.train()

    # ========== 7. 保存 ==========
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # 数据参数
    parser.add_argument("--data_file", type=str, default="/root/autodl-tmp/full_mRNA_pretrain/data/human_mRNA_dataset_for_pretrain_add_shuffled.txt")
    parser.add_argument("--cache_path", type=str, default="/root/autodl-tmp/full_mRNA_pretrain/data/tokenized_dataset")
    parser.add_argument("--tokenizer_path", type=str, default="tokenizer_configs")
    parser.add_argument("--output_dir", type=str, default="./from_scratch_mRNA")
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)

    # 模型输入参数
    parser.add_argument("--max_length", type=int, default=8192)
    parser.add_argument("--stride", type=int, default=4096)

    # 训练参数
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum_steps", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--logging_steps", type=int, default=200)
    parser.add_argument("--save_steps", type=int, default=200)
    parser.add_argument("--save_total_limit", type=int, default=20)
    parser.add_argument("--num_workers", type=int, default=16)
    parser.add_argument("--grad_ckpt", action="store_true")
    parser.add_argument("--disable_safetensors", action="store_true")


    args = parser.parse_args()
    main(args)
