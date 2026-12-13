import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from triage.schema import parse, extract_json
from triage.metrics import score, rouge_l
from triage.rules import triage
from triage.rag import Retriever, multi_search

def rows(n): return [json.loads(l) for l in open(ROOT / f"data/{n}.jsonl")]

def test_split_sizes_and_no_leak():
    tr, va, te = rows("train"), rows("val"), rows("test")
    assert len(tr) + len(va) + len(te) == 1800 and len(te) == 200
    assert not ({r["input"] for r in te} & {r["input"] for r in tr + va})

def test_gold_labels_valid_and_reproducible():
    for r in rows("test"):
        assert parse(json.dumps(r["output"])) is not None
        assert triage(r["meta"]) == r["output"]

def test_parse_handles_fenced_and_garbage():
    g = rows("test")[0]["output"]
    assert parse("Sure!\n```json\n" + json.dumps(g) + "\n```") is not None
    assert parse("not json") is None and extract_json("a {b} c") == "{b}"

def test_metrics_perfect_and_rouge():
    te = rows("test"); m = score([json.dumps(r["output"]) for r in te], [r["output"] for r in te])
    assert m["all_fields_exact_match"] == 1.0 and m["schema_validity"] == 1.0
    assert rouge_l("a b c", "a b c") == 1.0

def test_rules_edge_cases():
    base = dict(claim_type="motor", cause="x", excluded_cause=False, amount_inr=10000, injury="none", days_since_policy_start=500,
                late_report_days=1, prior_claims_12m=0, inconsistent_story=False, policy_lapsed=False, vulnerable_customer=False, third_party=False)
    assert triage(base)["route_to"] == "fast_track"
    assert triage({**base, "days_since_policy_start": 5, "inconsistent_story": True})["route_to"] == "special_investigations_unit"
    assert triage({**base, "policy_lapsed": True})["coverage"] == "excluded"
    assert triage({**base, "vulnerable_customer": True})["priority"] == "P3"

def test_retrieval_finds_core_clauses():
    r = Retriever(str(ROOT / "corpus/corpus.jsonl"), use_dense=False, use_rerank=False)
    ids = {c["id"] for c in multi_search(r, rows("test")[0]["input"])}
    assert {"SEV-01", "ROUTE-01"} <= ids
