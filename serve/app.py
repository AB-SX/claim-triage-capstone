"""FastAPI front door for the vLLM-served fine-tuned model (+ RAG). Adds: schema validation with one
repair retry, input length cap, simple per-IP rate limit, refusal passthrough, and HITL flag."""
from __future__ import annotations
import json, os, sys, time
from collections import defaultdict, deque
from pathlib import Path
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from triage.prompts import messages
from triage.schema import Triage, parse

app = FastAPI(title="ClaimTriage API", version="1.0")
MODEL = os.getenv("MODEL", "claimtriage")
USE_RAG = os.getenv("USE_RAG", "1") == "1"
_llm = _rag = None
_hits: dict[str, deque] = defaultdict(deque)
RATE = int(os.getenv("RATE_PER_MIN", 60))


def llm():
    global _llm
    if _llm is None:
        from triage.llm import OpenAIBackend
        _llm = OpenAIBackend(MODEL)
    return _llm


def rag():
    global _rag
    if _rag is None and USE_RAG:
        from triage.rag import Retriever
        _rag = Retriever(str(ROOT / "corpus/corpus.jsonl"))
    return _rag


class Req(BaseModel):
    fnol: str = Field(min_length=5, max_length=6000)


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL, "rag": USE_RAG}


@app.post("/triage")
def do_triage(req: Req, request: Request):
    ip = request.client.host if request.client else "x"; now = time.time(); q = _hits[ip]
    while q and now - q[0] > 60: q.popleft()
    if len(q) >= RATE: raise HTTPException(429, "rate limit")
    q.append(now)
    from triage.rag import multi_search
    ctx = [c["text"] for c in multi_search(rag(), req.fnol)] if rag() else None
    msgs = messages(req.fnol, ctx)
    out, stats = llm().chat(msgs, guided_json=Triage.model_json_schema() if os.getenv("GUIDED", "0") == "1" else None)
    t = parse(out)
    if t is None and "{" in out:  # one repair attempt
        out, stats = llm().chat(msgs + [{"role": "assistant", "content": out}, {"role": "user", "content": "Invalid. Return only valid JSON matching the schema."}])
        t = parse(out)
    if t is None:
        return {"status": "refused_or_invalid", "message": out[:1000], "human_review_required": True, **stats}
    return {"status": "ok", "triage": t.model_dump(), "human_review_required": True,
            "sources": [c.split(":")[0] for c in (ctx or [])], **stats}
