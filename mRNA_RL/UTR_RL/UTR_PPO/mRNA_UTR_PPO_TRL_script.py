import subprocess

cmd = [
    "python", "-i", "mRNA_UTR_PPO_TRL.py",
    "--dataset_name", "/root/autodl-tmp/full_mRNA_pretrain/data/UTR_PPO_GFP_prompt/utr_prompts.jsonl",
    "--learning_rate", "1e-6",
    "--output_dir", "UTR_PPO_output/UTR5_len40_UTR3_len80",
    "--per_device_train_batch_size", "2",
    "--gradient_accumulation_steps", "1",
    "--total_episodes", "100000",
    "--model_name_or_path", "/root/autodl-tmp/full_mRNA_pretrain/src/from_scratch_mRNA_3st_50M_progen_arc",
    "--reward_model_path", "/root/autodl-tmp/full_mRNA_pretrain/src/reward_model/checkpoint-383000",
    "--missing_eos_penalty", "1.0",
    "--response_length", "256",
    "--report_to", "wandb",
    "--save_steps", "10",
    "--num_sample_generations","10",
    "--temperature", "1.1",
    "--save_total_limit", "10",
    "--kl_coef", "0.02",
    # "--stop_token", "eos"，
]

subprocess.run(cmd, check=True)
