from __future__ import annotations
from collections import Counter
from .schema import FIELDS, parse


def _lcs(a, b):
    dp = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b):
            cur = dp[j + 1]
            dp[j + 1] = prev + 1 if x == y else max(dp[j + 1], dp[j])
            prev = cur
    return dp[-1]


def rouge_l(pred: str, ref: str) -> float:
    p, r = pred.lower().split(), ref.lower().split()
    if not p or not r:
        return 0.0
    l = _lcs(p, r)
    if l == 0:
        return 0.0
    prec, rec = l / len(p), l / len(r)
    return 2 * prec * rec / (prec + rec)


def macro_f1(y_true, y_pred):
    labels = set(y_true)
    f1s = []
    for lab in labels:
        tp = sum(t == lab and p == lab for t, p in zip(y_true, y_pred))
        fp = sum(t != lab and p == lab for t, p in zip(y_true, y_pred))
        fn = sum(t == lab and p != lab for t, p in zip(y_true, y_pred))
        f1s.append(0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return sum(f1s) / len(f1s) if f1s else 0.0


def doc_f1(pred, ref):
    p, r = Counter(x.lower() for x in pred), Counter(x.lower() for x in ref)
    tp = sum((p & r).values())
    if tp == 0:
        return 0.0
    return 2 * tp / (sum(p.values()) + sum(r.values()))


def score(raw_outputs: list[str], golds: list[dict]) -> dict:
    parsed = [parse(o) for o in raw_outputs]
    n = len(golds)
    out = {"n": n, "schema_validity": sum(p is not None for p in parsed) / n}
    preds = [p.model_dump() if p else {} for p in parsed]
    for f in FIELDS:
        yt = [g[f] for g in golds]
        yp = [p.get(f, "__invalid__") for p in preds]
        out[f"{f}_acc"] = sum(a == b for a, b in zip(yt, yp)) / n
        out[f"{f}_macro_f1"] = macro_f1(yt, yp)
    out["all_fields_exact_match"] = sum(all(p.get(f) == g[f] for f in FIELDS) for p, g in zip(preds, golds)) / n
    out["required_docs_f1"] = sum(doc_f1(p.get("required_documents", []), g["required_documents"]) for p, g in zip(preds, golds)) / n
    out["rationale_rougeL"] = sum(rouge_l(p.get("rationale", ""), g["rationale"]) for p, g in zip(preds, golds)) / n
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in out.items()}
