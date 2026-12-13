"""Week 2: QLoRA SFT. Usage: python scripts/train_qlora.py configs/run1_r16.yaml
Loss is computed on assistant tokens only (completion-only), logged to MLflow or W&B."""
import json, sys, yaml
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from triage.prompts import messages

def load(p): return [json.loads(l) for l in open(p)]

def main(cfg_path):
    cfg = {**yaml.safe_load(open("configs/base.yaml")), **yaml.safe_load(open(cfg_path))}
    import torch
    from datasets import Dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer
    tok = AutoTokenizer.from_pretrained(cfg["base_model"]); tok.pad_token = tok.pad_token or tok.eos_token
    def to_conv(r): return {"messages": messages(r["input"]) + [{"role": "assistant", "content": json.dumps(r["output"])}]}
    train = Dataset.from_list([to_conv(r) for r in load(cfg["train_file"])])
    val = Dataset.from_list([to_conv(r) for r in load(cfg["val_file"])])
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(cfg["base_model"], quantization_config=bnb, device_map="auto", torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora = LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"], target_modules=cfg["target_modules"], task_type="CAUSAL_LM")
    out = f"outputs/{cfg['run_name']}"
    args = SFTConfig(output_dir=out, run_name=cfg["run_name"], num_train_epochs=cfg["epochs"], learning_rate=cfg["learning_rate"],
                     per_device_train_batch_size=cfg["per_device_batch_size"], gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
                     warmup_ratio=cfg["warmup_ratio"], lr_scheduler_type=cfg["lr_scheduler"], bf16=True, logging_steps=10,
                     eval_strategy="steps", eval_steps=50, save_steps=50, save_total_limit=2, load_best_model_at_end=True,
                     max_length=cfg["max_seq_len"], assistant_only_loss=True, report_to=[cfg["tracking"]], seed=cfg["seed"])
    tr = SFTTrainer(model=model, args=args, train_dataset=train, eval_dataset=val, peft_config=lora, processing_class=tok)
    tr.train(); tr.save_model(f"{out}/adapter"); tok.save_pretrained(f"{out}/adapter")
    print("saved", f"{out}/adapter")

if __name__ == "__main__":
    main(sys.argv[1])
