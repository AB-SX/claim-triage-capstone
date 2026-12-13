"""Measures retrieval recall@k separately from generation. Gold clauses for each test claim are the
clause ids cited in its gold rationale plus the claim-type document checklist."""
import json, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from triage.rag import Retriever, query_for, multi_search

def main(k_values=(1, 4, 8, 10), dense=False):
    test = [json.loads(l) for l in open(ROOT / "data/test.jsonl")]
    r = Retriever(str(ROOT / "corpus/corpus.jsonl"), use_dense=dense, use_rerank=dense)
    out = {}
    for k in k_values:
        hits = tot = mh = 0
        for t in test:
            gold = set(re.findall(r"[A-Z]+-[A-Z0-9]+", t["output"]["rationale"])) | {f"{t['output']['claim_type'].upper()}-DOCS"}
            got = {c["id"].split("#")[0] for c in r.search(query_for(t["input"]), k=k, pool=max(20, k))}
            gm = {c["id"].split("#")[0] for c in multi_search(r, t["input"], k_per=max(1, -(-k // 6)), k=k)}
            mh += len(gold & gm)
            hits += len(gold & got); tot += len(gold)
        out[f"single_query_recall@{k}"] = round(hits / tot, 4)
        out[f"multi_query_recall@{k}"] = round(mh / tot, 4)
    mode = "hybrid_rerank" if dense else "bm25_only"
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / f"results/retrieval_{mode}.json").write_text(json.dumps(out, indent=2)); print(mode, out)

if __name__ == "__main__":
    main(dense="--dense" in sys.argv)
