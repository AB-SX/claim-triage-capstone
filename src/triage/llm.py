"""Thin generation backends: OpenAI-compatible (vLLM server) or local transformers (+ optional LoRA adapter)."""
from __future__ import annotations
import os, time


class OpenAIBackend:
    def __init__(self, model, base_url=None):
        from openai import OpenAI
        self.c = OpenAI(base_url=base_url or os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1"), api_key=os.getenv("VLLM_API_KEY", "EMPTY"))
        self.model = model
    def chat(self, messages, max_tokens=384, temperature=0.0, guided_json=None):
        extra = {"guided_json": guided_json} if guided_json else {}
        t = time.perf_counter()
        r = self.c.chat.completions.create(model=self.model, messages=messages, max_tokens=max_tokens, temperature=temperature, extra_body=extra)
        dt = time.perf_counter() - t
        return r.choices[0].message.content, {"latency_s": dt, "completion_tokens": r.usage.completion_tokens, "tps": r.usage.completion_tokens / dt}


class HFBackend:
    def __init__(self, model, adapter=None, load_4bit=True):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16) if load_4bit else None
        self.tok = AutoTokenizer.from_pretrained(model)
        self.m = AutoModelForCausalLM.from_pretrained(model, quantization_config=q, device_map="auto", torch_dtype=torch.bfloat16)
        if adapter:
            from peft import PeftModel
            self.m = PeftModel.from_pretrained(self.m, adapter)
        self.m.eval(); self.torch = torch
    def chat(self, messages, max_tokens=384, temperature=0.0, guided_json=None):
        ids = self.tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(self.m.device)
        t = time.perf_counter()
        with self.torch.no_grad():
            out = self.m.generate(ids, max_new_tokens=max_tokens, do_sample=False, pad_token_id=self.tok.eos_token_id)
        dt = time.perf_counter() - t; n = out.shape[1] - ids.shape[1]
        return self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True), {"latency_s": dt, "completion_tokens": n, "tps": n / dt}
