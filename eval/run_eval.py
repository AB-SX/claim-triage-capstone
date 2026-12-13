"""Week 1/3 evaluation harness on the frozen 200-example held-out test set.
Conditions: zero_shot | few_shot | base_rag | ft | ft_rag | majority (CPU sanity) | rules_oracle (CPU sanity)
Examples:
  python eval/run_eval.py --condition zero_shot --backend openai --model Qwen/Qwen2.5-7B-Instruct
  python eval/run_eval.py --condition ft_rag --backend hf --adapter outputs/run2_r64_lr1e-4_all/adapter
Writes results/<condition>.json (metrics) and results/<condition>_preds.jsonl."""
import argparse, json, statistics, sys
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from triage.metrics import score
from triage.prompts import messages
from triage.schema import Triage, FIELDS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True); ap.add_argument("--backend", default="openai")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct"); ap.add_argument("--adapter")
    ap.add_argument("--limit", type=int); ap.add_argument("--guided", action="store_true", help="vLLM JSON-schema constrained decoding")
    a = ap.parse_args()
    test = [json.loads(l) for l in open(ROOT / "data/test.jsonl")][: a.limit]
    train = [json.loads(l) for l in open(ROOT / "data/train.jsonl")]
    golds = [r["output"] for r in test]; outs, stats = [], []
    if a.condition == "majority":
        maj = {f: Counter(r["output"][f] for r in train).most_common(1)[0][0] for f in FIELDS}
        outs = [json.dumps({**maj, "required_documents": ["claim form"], "rationale": "Majority-class baseline output."}) for _ in test]
    elif a.condition == "rules_oracle":
        from triage.rules import triage
        outs = [json.dumps(triage(r["meta"])) for r in test]
    else:
        from triage.llm import OpenAIBackend, HFBackend
        llm = OpenAIBackend(a.model) if a.backend == "openai" else HFBackend(a.model, a.adapter)
        rag = None
        if a.condition.endswith("rag"):
            from triage.rag import Retriever, multi_search
            rag = Retriever(str(ROOT / "corpus/corpus.jsonl"))
        shots = None
        if a.condition == "few_shot":  # 1 per route for coverage of the label space
            seen, shots = set(), []
            for r in train:
                if r["output"]["route_to"] not in seen: seen.add(r["output"]["route_to"]); shots.append(r)
        for r in test:
            ctx = [c["text"] for c in multi_search(rag, r["input"])] if rag else None
            o, s = llm.chat(messages(r["input"], ctx, shots), guided_json=Triage.model_json_schema() if a.guided else None)
            outs.append(o); stats.append(s)
    m = score(outs, golds)
    if stats:
        lat = sorted(s["latency_s"] for s in stats)
        m.update(latency_p50_s=round(statistics.median(lat), 3), latency_p95_s=round(lat[int(.95 * len(lat)) - 1], 3),
                 tokens_per_s=round(statistics.mean(s["tps"] for s in stats), 1))
    res = ROOT / "results"; res.mkdir(exist_ok=True)
    (res / f"{a.condition}.json").write_text(json.dumps(m, indent=2))
    with open(res / f"{a.condition}_preds.jsonl", "w") as f:
        for r, o in zip(test, outs): f.write(json.dumps({"id": r["id"], "output": o}) + "\n")
    print(json.dumps(m, indent=2))

if __name__ == "__main__":
    main()
