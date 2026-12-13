"""RAG layer. Documented decisions (see docs/report.md §5):
- Chunking: one clause/doc per chunk (docs are short, clause-level atomic); docs >120 words split
  into 120-word windows with 30-word overlap.
- Retrieval: hybrid = BM25 (keyword: clause ids, cause phrases) + dense (BAAI/bge-small-en-v1.5),
  fused with Reciprocal Rank Fusion (k=60).
- Reranking: cross-encoder BAAI/bge-reranker-base over top-20 -> top-4.
Dense/rerank degrade gracefully to BM25-only if sentence-transformers is not installed (CPU CI)."""
from __future__ import annotations
import json, math, re
from collections import Counter
from pathlib import Path

TOK = re.compile(r"[a-z0-9\-]+")
def tok(s): return TOK.findall(s.lower())


def chunk(doc: dict, size=120, overlap=30):
    w = doc["text"].split()
    if len(w) <= size:
        return [{"id": doc["id"], "text": f"{doc['id']}: {doc['title']}. {doc['text']}"}]
    return [{"id": f"{doc['id']}#{i}", "text": f"{doc['id']}: {' '.join(w[i:i+size])}"} for i in range(0, len(w), size - overlap)]


class BM25:
    def __init__(self, texts, k1=1.5, b=0.75):
        self.docs = [tok(t) for t in texts]; self.k1, self.b = k1, b
        self.avg = sum(map(len, self.docs)) / len(self.docs)
        df = Counter(w for d in self.docs for w in set(d)); n = len(self.docs)
        self.idf = {w: math.log(1 + (n - f + .5) / (f + .5)) for w, f in df.items()}
        self.tf = [Counter(d) for d in self.docs]
    def scores(self, q):
        qs = tok(q); out = []
        for d, tf in zip(self.docs, self.tf):
            s = 0.0
            for w in qs:
                if w in tf:
                    s += self.idf[w] * tf[w] * (self.k1 + 1) / (tf[w] + self.k1 * (1 - self.b + self.b * len(d) / self.avg))
            out.append(s)
        return out


class Retriever:
    def __init__(self, corpus_path="corpus/corpus.jsonl", dense_model="BAAI/bge-small-en-v1.5",
                 reranker="BAAI/bge-reranker-base", use_dense=True, use_rerank=True):
        docs = [json.loads(l) for l in Path(corpus_path).read_text().splitlines() if l.strip()]
        self.chunks = [c for d in docs for c in chunk(d)]
        texts = [c["text"] for c in self.chunks]
        self.bm25 = BM25(texts); self.dense = self.rerank = None
        try:
            if use_dense:
                from sentence_transformers import SentenceTransformer
                self.dense = SentenceTransformer(dense_model); self.emb = self.dense.encode(texts, normalize_embeddings=True)
            if use_rerank:
                from sentence_transformers import CrossEncoder
                self.rerank = CrossEncoder(reranker)
        except Exception:
            pass

    def search(self, q, k=4, pool=20):
        bm = self.bm25.scores(q)
        ranks = [sorted(range(len(bm)), key=lambda i: -bm[i])[:pool]]
        if self.dense is not None:
            qe = self.dense.encode([q], normalize_embeddings=True)[0]
            ds = self.emb @ qe
            ranks.append(sorted(range(len(ds)), key=lambda i: -ds[i])[:pool])
        rrf = Counter()
        for r in ranks:
            for pos, i in enumerate(r): rrf[i] += 1 / (60 + pos + 1)
        cand = [i for i, _ in rrf.most_common(pool)]
        if self.rerank is not None:
            s = self.rerank.predict([(q, self.chunks[i]["text"]) for i in cand])
            cand = [i for _, i in sorted(zip(s, cand), key=lambda x: -x[0])]
        return [self.chunks[i] for i in cand[:k]]


TYPES = ["motor", "health", "property", "travel", "life"]


def query_for(fnol: str) -> str:
    return fnol


def sub_queries(fnol: str) -> list[str]:
    low = fnol.lower(); t = next((x for x in TYPES if f"{x} claim" in low), "")
    cause = fnol.split(":", 1)[1].split(".", 1)[0] if ":" in fnol else fnol[:120]
    return [f"{t} exclusions excluded causes {cause}", f"loss covered policy in force waiting period lapsed reported within 30 days",
            "severity critical high medium low injury amount", "fraud indicator score inconsistent prior claims inception",
            "routing order special_investigations_unit medical_review senior_adjuster fast_track", f"{t} document checklist collect"]


def multi_search(r: "Retriever", fnol: str, k_per=2, k=8):
    """Decomposed retrieval: one short sub-query per triage decision (coverage, exclusions, severity, fraud,
    routing, documents). The raw FNOL as a single query was dominated by distractor SOP/FAQ docs."""
    lists = [r.search(q, k=k_per) for q in sub_queries(fnol)]
    seen, out = set(), []
    for i in range(k_per):
        for l in lists:
            if i < len(l) and l[i]["id"] not in seen:
                seen.add(l[i]["id"]); out.append(l[i])
    return out[:k]
