"""Week 4: merge best LoRA adapter into bf16 base, then AWQ-quantise (4-bit) for vLLM.
python scripts/merge_and_quantize.py outputs/run2_r64_lr1e-4_all/adapter
GGUF alternative: python llama.cpp/convert_hf_to_gguf.py outputs/merged --outtype q4_k_m"""
import sys, json, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

def main(adapter, base="Qwen/Qwen2.5-7B-Instruct"):
    tok = AutoTokenizer.from_pretrained(base)
    m = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16, device_map="auto")
    m = PeftModel.from_pretrained(m, adapter).merge_and_unload()
    m.save_pretrained("outputs/merged", safe_serialization=True); tok.save_pretrained("outputs/merged")
    from awq import AutoAWQForCausalLM
    calib = [json.loads(l)["input"] for l in open("data/train.jsonl")][:128]
    q = AutoAWQForCausalLM.from_pretrained("outputs/merged")
    q.quantize(tok, quant_config={"zero_point": True, "q_group_size": 128, "w_bit": 4, "version": "GEMM"}, calib_data=calib)
    q.save_quantized("outputs/claimtriage-7b-awq"); tok.save_pretrained("outputs/claimtriage-7b-awq")

if __name__ == "__main__":
    main(sys.argv[1])
