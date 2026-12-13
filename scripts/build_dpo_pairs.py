"""Stretch (Week 2-3): build 250 DPO preference pairs from the SFT model's own mistakes on train data.
chosen = gold JSON; rejected = model output that is schema-invalid or wrong on any key field."""
import json, sys, random
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from triage.schema import parse, FIELDS
from triage.prompts import messages
from triage.llm import HFBackend

def main(adapter, base="Qwen/Qwen2.5-7B-Instruct", n=250):
    rows = [json.loads(l) for l in open("data/train.jsonl")]; random.Random(1).shuffle(rows)
    llm = HFBackend(base, adapter); pairs = []
    for r in rows:
        out, _ = llm.chat(messages(r["input"]), temperature=0.8)
        p = parse(out)
        if p is None or any(getattr(p, f) != r["output"][f] for f in FIELDS):
            pairs.append({"prompt": messages(r["input"]), "chosen": json.dumps(r["output"]), "rejected": out})
        if len(pairs) >= n: break
    Path("data/dpo_pairs.jsonl").write_text("\n".join(map(json.dumps, pairs)))

if __name__ == "__main__":
    main(sys.argv[1])
