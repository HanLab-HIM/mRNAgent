import os
import sys
import argparse
import json

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import r2_score, mean_absolute_error
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import PreTrainedTokenizerFast
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../.."))
from mRNA_LM.modeling_transformer.modeling_mrna_lm import mRNA_LMForSequenceClassification


def preprocess_function(examples, tokenizer):
    processed_input = [
        tokenizer.convert_tokens_to_ids(seq.split())
        for seq in examples["input"]
    ]
    return {"input_ids": processed_input, "labels": examples["label"]}


def collate_fn(batch, tokenizer):
    input_ids = [torch.tensor(item["input_ids"], dtype=torch.long) for item in batch]
    labels = torch.tensor([item["labels"] for item in batch], dtype=torch.float)
    padded = torch.nn.utils.rnn.pad_sequence(
        input_ids, batch_first=True, padding_value=tokenizer.pad_token_id or 0
    )
    attention_mask = (padded != (tokenizer.pad_token_id or 0)).long()
    return {"input_ids": padded, "attention_mask": attention_mask, "labels": labels}


def evaluate(model, dataloader, device):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            labels = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            preds = outputs.logits.squeeze(-1)
            all_preds.append(preds.cpu().float().numpy())
            all_labels.append(labels.cpu().float().numpy())

    preds = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)
    return preds, labels


def compute_metrics(preds, labels):
    pearson_r, pearson_p = pearsonr(preds, labels)
    spearman_r, spearman_p = spearmanr(preds, labels)
    r2 = r2_score(labels, preds)
    mae = mean_absolute_error(labels, preds)
    mse = np.mean((preds - labels) ** 2)
    rmse = np.sqrt(mse)
    return {
        "pearson_r": float(pearson_r),
        "pearson_p": float(pearson_p),
        "spearman_r": float(spearman_r),
        "spearman_p": float(spearman_p),
        "r2": float(r2),
        "mae": float(mae),
        "mse": float(mse),
        "rmse": float(rmse),
        "n_samples": int(len(labels)),
    }


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print(f"Loading model from {args.model_path}")
    tokenizer = PreTrainedTokenizerFast.from_pretrained(args.model_path)
    model = mRNA_LMForSequenceClassification.from_pretrained(args.model_path)
    model.to(device)

    print(f"Loading data from {args.data_file}")
    dataset = load_dataset("json", data_files=args.data_file, split="train")
    dataset = dataset.train_test_split(test_size=args.val_ratio, seed=42)
    val_dataset = dataset["test"]
    print(f"Val set size: {len(val_dataset)}")

    tokenized = val_dataset.map(
        lambda batch: preprocess_function(batch, tokenizer),
        batched=True,
        remove_columns=val_dataset.column_names,
    )
    tokenized.set_format(type="python")

    dataloader = DataLoader(
        tokenized,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_fn(b, tokenizer),
    )

    preds, labels = evaluate(model, dataloader, device)
    metrics = compute_metrics(preds, labels)

    print("\n=== Val Set Metrics ===")
    for k, v in metrics.items():
        if k == "n_samples":
            print(f"  {k}: {v}")
        else:
            print(f"  {k}: {v:.6f}")

    if args.output_file:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)
        with open(args.output_file, "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"\nMetrics saved to {args.output_file}")

    if args.save_predictions:
        pred_path = args.output_file.replace(".json", "_predictions.npz") if args.output_file else "predictions.npz"
        np.savez(pred_path, predictions=preds, labels=labels)
        print(f"Predictions saved to {pred_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate UTR Reward Model on val set")
    parser.add_argument("--model_path", type=str,
                        default="/root/autodl-tmp/mRNA_RLGen/ckpt/RLed_mRNA_LM/UTR_Reward_model")
    parser.add_argument("--data_file", type=str,
                        default="/root/autodl-tmp/mRNA_RLGen/data/UTR_RM_data/utr_translation_level_data_dedup.jsonl")
    parser.add_argument("--val_ratio", type=float, default=0.1,
                        help="Must match the ratio used during training (default 0.1)")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--output_file", type=str,
                        default="/root/autodl-tmp/mRNA_RLGen/mRNA_RL/UTR_RL/UTR_RM/eval_results.json")
    parser.add_argument("--save_predictions", action="store_true",
                        help="Also save raw predictions and labels as .npz")
    args = parser.parse_args()
    main(args)
