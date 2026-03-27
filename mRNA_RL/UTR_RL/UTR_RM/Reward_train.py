import os
import sys
import argparse

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import r2_score, mean_absolute_error
from datasets import load_dataset
from transformers import (
    PreTrainedTokenizerFast,
    Trainer,
    TrainingArguments,
    logging,
)

# Add project root to path so we can import mRNA_LM modeling modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../.."))
from mRNA_LM.modeling_transformer.modeling_mrna_lm import mRNA_LMForSequenceClassification
from mRNA_LM.modeling_transformer.configuration_mrna_lm import mRNA_LMConfig

logging.set_verbosity_info()
logging.enable_default_handler()
logging.enable_explicit_format()


def preprocess_function(examples, tokenizer: PreTrainedTokenizerFast):
    labels = examples["label"]
    processed_input = [
        tokenizer.convert_tokens_to_ids(seq.split())
        for seq in examples["input"]
    ]
    return {"input_ids": processed_input, "labels": labels}


def compute_metrics(eval_pred):
    preds, labels = eval_pred
    preds = np.asarray(preds).squeeze()
    labels = np.asarray(labels).squeeze()

    metrics = {}
    try:
        metrics["pearson"] = pearsonr(preds, labels)[0]
    except Exception:
        metrics["pearson"] = 0.0
    try:
        metrics["spearman"] = spearmanr(preds, labels)[0]
    except Exception:
        metrics["spearman"] = 0.0
    metrics["r2"] = r2_score(labels, preds)
    metrics["mae"] = mean_absolute_error(labels, preds)
    return metrics


class RegressionTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits.squeeze(-1)
        loss = F.mse_loss(logits, labels.to(logits.dtype))
        return (loss, outputs) if return_outputs else loss


def build_model_and_tokenizer(pretrained_model_path: str):
    tokenizer = PreTrainedTokenizerFast.from_pretrained(pretrained_model_path)
    model = mRNA_LMForSequenceClassification.from_pretrained(pretrained_model_path)
    return model, tokenizer


def build_dataset(data_file: str, tokenizer: PreTrainedTokenizerFast, val_ratio: float):
    dataset = load_dataset("json", data_files=data_file, split="train")
    dataset = dataset.train_test_split(test_size=val_ratio, seed=42)
    tokenized = dataset.map(
        lambda batch: preprocess_function(batch, tokenizer),
        batched=True,
        remove_columns=dataset["train"].column_names,
    )
    return tokenized


def main(args):
    model, tokenizer = build_model_and_tokenizer(args.pretrained_model_path)
    tokenized = build_dataset(args.data_file, tokenizer, args.val_ratio)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum_steps,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        eval_steps=args.eval_steps,
        eval_strategy="steps",
        bf16=torch.cuda.is_available(),
        report_to="wandb",
        logging_first_step=True,
        save_total_limit=5,
    )

    trainer = RegressionTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["test"],
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )

    trainer.train(resume_from_checkpoint=args.continue_train if args.continue_train else None)
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train mRNA UTR Reward Model")

    # Data & model paths
    parser.add_argument("--data_file", type=str,
                        default="/root/autodl-tmp/full_mRNA_pretrain/data/Ribo_data_/utr_translation_level_data_dedup.jsonl")
    parser.add_argument("--pretrained_model_path", type=str,
                        default="/root/autodl-tmp/full_mRNA_pretrain/src/from_scratch_mRNA_3st_50M_progen_arc")
    parser.add_argument("--output_dir", type=str, default="./reward_model/dedup")
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--continue_train", action="store_true")

    # Training hyperparams
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum_steps", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--logging_steps", type=int, default=200)
    parser.add_argument("--save_steps", type=int, default=200)
    parser.add_argument("--eval_steps", type=int, default=200)

    args = parser.parse_args()
    main(args)
