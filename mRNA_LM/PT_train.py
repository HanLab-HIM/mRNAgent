# PT_train.py

import os

import hydra
import torch
from datasets import load_dataset, load_from_disk
from omegaconf import DictConfig
from transformers import (
    DataCollatorForLanguageModeling,
    PreTrainedTokenizerFast,
    Trainer,
    TrainingArguments,
    logging,
)

logging.set_verbosity_info()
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

    all_ids = []
    for text in texts:
        tokens = text.split()
        ids = tokenizer.convert_tokens_to_ids(tokens)
        ids.append(eos_id)
        all_ids.extend(ids)

    input_ids, attention_masks = [], []
    for i in range(0, len(all_ids), stride):
        chunk = all_ids[i:i + max_length]

        if len(chunk) < max_length:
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


@hydra.main(config_path="conf/train", config_name="default", version_base=None)
def main(cfg: DictConfig) -> None:
    # ========== 1. 加载 tokenizer & config ==========
    tokenizer = PreTrainedTokenizerFast.from_pretrained(cfg.data.tokenizer_path)
    vocab_size = len(tokenizer)

    from mRNA_LM.modeling_transformer.configuration_mrna_lm import mRNA_LMConfig
    from mRNA_LM.modeling_transformer.modeling_mrna_lm import mRNA_LMForCausalLM

    config = mRNA_LMConfig(
        vocab_size_emb=vocab_size,
        vocab_size_lm_head=vocab_size,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    model = mRNA_LMForCausalLM(config=config)

    # ========== 2. 加载/预处理数据 ==========
    if os.path.exists(cfg.data.cache_path):
        print("Loading tokenized dataset from disk...")
        tokenized_datasets = load_from_disk(cfg.data.cache_path)
    else:
        print("Tokenizing dataset...")
        dataset = load_dataset("text", data_files=cfg.data.data_file)

        tokenized_datasets = dataset.map(
            lambda examples: tokenize_with_sliding_window(
                examples,
                tokenizer,
                max_length=cfg.data.max_length,
                stride=cfg.data.stride,
                pad_token_id=tokenizer.pad_token_id,
            ),
            batched=True,
            remove_columns=["text"],
        )

        tokenized_datasets = tokenized_datasets["train"].train_test_split(
            test_size=cfg.data.val_ratio, seed=cfg.data.seed
        )
        tokenized_datasets.save_to_disk(cfg.data.cache_path)

    # ========== 3. Data Collator ==========
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    # ========== 4. Training Arguments ==========
    training_args = TrainingArguments(
        output_dir=cfg.model.output_dir,
        per_device_train_batch_size=cfg.train.batch_size,
        gradient_accumulation_steps=cfg.train.grad_accum_steps,
        num_train_epochs=cfg.train.epochs,
        learning_rate=cfg.train.lr,
        logging_steps=cfg.train.logging_steps,
        save_steps=cfg.train.save_steps,
        eval_strategy="steps",
        save_total_limit=cfg.train.save_total_limit,
        bf16=torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8,
        dataloader_num_workers=cfg.train.num_workers,
        gradient_checkpointing=cfg.train.grad_ckpt,
        save_safetensors=not cfg.train.disable_safetensors,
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
        tokenizer=tokenizer,
    )

    # ========== 6. 训练 ==========
    trainer.train()

    # ========== 7. 保存 ==========
    trainer.save_model(cfg.model.output_dir)
    tokenizer.save_pretrained(cfg.model.output_dir)


if __name__ == "__main__":
    main()
