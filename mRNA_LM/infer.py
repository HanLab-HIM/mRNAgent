"""Extract a mean-pooled protein representation from a local mRNA-LM checkpoint."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("ckpt/mRNA_LM"))
    parser.add_argument("--protein", required=True, help="Single-letter amino acid sequence")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    protein = args.protein.strip().upper().removesuffix("*")
    if not protein or set(protein) - set("ACDEFGHIKLMNPQRSTVWYX"):
        parser.error("expected a protein sequence (20 standard residues or X)")
    if not args.checkpoint.is_dir():
        parser.error(f"checkpoint directory does not exist: {args.checkpoint}")

    import torch
    from transformers import PreTrainedTokenizerFast
    from .modeling_transformer.configuration_mrna_lm import mRNA_LMConfig
    from .modeling_transformer.modeling_mrna_lm import mRNA_LMModel

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable on this host")
    config = mRNA_LMConfig.from_pretrained(args.checkpoint, local_files_only=True)
    tokens = ["<protein>", *(f"A_{aa}" for aa in protein), "</protein>"]
    if len(tokens) > config.n_positions:
        parser.error(f"maximum protein length for this checkpoint is {config.n_positions - 2}")
    tokenizer = PreTrainedTokenizerFast.from_pretrained(args.checkpoint, local_files_only=True)
    ids = tokenizer.convert_tokens_to_ids(tokens)
    if tokenizer.unk_token_id in ids or None in ids:
        parser.error("checkpoint tokenizer lacks required protein tokens")
    model, info = mRNA_LMModel.from_pretrained(
        args.checkpoint, config=config, local_files_only=True, use_safetensors=True,
        output_loading_info=True,
    )
    if info["missing_keys"] or info["mismatched_keys"]:
        parser.error("checkpoint is missing compatible backbone weights")
    model.to(args.device).eval()
    with torch.inference_mode():
        inputs = torch.tensor([ids], device=args.device)
        hidden = model(inputs, use_cache=False, return_dict=True).last_hidden_state
        vector = hidden[0, 1:-1].float().mean(dim=0).cpu().tolist()
    print(json.dumps({"length": len(protein), "embedding": vector}, allow_nan=False))


if __name__ == "__main__":
    main()
