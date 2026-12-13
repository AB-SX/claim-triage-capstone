# ClaimTriage: Domain-Adapted Small LLM for Insurance Claim Triage (Track A)

EPGC Generative AI & Agentic AI capstone, Track A ("Model-Side"). We fine-tune **Qwen2.5-7B-Instruct** with QLoRA
so it reads a First Notice of Loss (FNOL) and returns a strict JSON triage decision (claim type, severity, priority,
fraud risk, coverage, routing, required documents, clause-grounded rationale). We then wrap it with RAG over a
300-document policy corpus, quantise it (AWQ 4-bit), and serve it via vLLM behind FastAPI in Docker.

## Pipeline

```
FNOL text ──► FastAPI /triage ──► decomposed hybrid retrieval (BM25 + bge-small, RRF, bge-reranker)
                                   │  top-8 policy clauses
                                   ▼
                       vLLM (ClaimTriage-7B-AWQ, JSON-schema guided decoding)
                                   ▼
                   Pydantic validation ─► 1 repair retry ─► JSON + sources + human_review_required=true
```

## Repository map

| Path | What it is | Week |
|---|---|---|
| `scripts/generate_dataset.py` | 1,800 synthetic de-identified FNOL→JSON pairs (1,500 train / 100 val / **200 frozen test**) | 1 |
| `src/triage/rules.py` | Deterministic rulebook that labels data; mirrors corpus clauses | 1 |
| `src/triage/schema.py`, `prompts.py` | Output schema (Pydantic) and prompts | 1 |
| `eval/run_eval.py` | Zero-shot, few-shot, base+RAG, FT, FT+RAG, plus CPU sanity baselines | 1, 3 |
| `configs/*.yaml`, `scripts/train_qlora.py` | Two QLoRA runs + one ablation, MLflow/W&B tracking | 2 |
| `scripts/build_dpo_pairs.py` | Optional DPO stretch (250 pairs from SFT mistakes) | 2–3 |
| `scripts/build_corpus.py`, `src/triage/rag.py` | 300-doc corpus, chunking, hybrid retrieval, reranker | 3 |
| `eval/retrieval_recall.py`, `eval/llm_judge.py`, `eval/bench_latency.py` | Recall@k, LLM-as-judge rubric, latency/tokens-per-s | 3 |
| `scripts/merge_and_quantize.py`, `serve/`, `Dockerfile`, `docker-compose.yml` | Merge, AWQ, vLLM + FastAPI, MLflow | 4 |
| `eval/redteam.jsonl`, `eval/run_redteam.py` | 20 adversarial prompts and log generator | 4 |
| `docs/model_card.md`, `docs/report.md` | Model card and technical report | 4 |

## Reproduce

```bash
pip install -r requirements.txt
make data corpus test                    # CPU: dataset, corpus, unit tests
python eval/retrieval_recall.py --dense  # CPU/GPU: retrieval recall@k

# GPU box (A100 / L4 24 GB is enough for 7B QLoRA)
vllm serve Qwen/Qwen2.5-7B-Instruct --port 8000 &   # for baselines
make baseline
make train                               # run1_r16, run2_r64, ablation_attn_only  (~1–2 h each on L4)
make eval ADAPTER=outputs/run2_r64_lr1e-4_all/adapter
python eval/llm_judge.py ft_rag          # needs JUDGE_BASE_URL / JUDGE_API_KEY / JUDGE_MODEL
make quantize ADAPTER=outputs/<best>/adapter && make serve
curl -X POST localhost:8080/triage -H 'content-type: application/json' \
     -d '{"fnol":"Insured reports a motor claim (CLM-1) in Pune: rear-end collision. INR 60,000. No injuries. Policy started 400 days ago; reported 1 day after."}'
python eval/run_redteam.py && python eval/bench_latency.py
```

Experiment tracking: `docker compose up mlflow` → http://localhost:5000 (or set `tracking: wandb` in `configs/base.yaml`).

## Status

| Item | Status |
|---|---|
| Dataset frozen (seed 42), 200-example held-out test | Done |
| CPU baselines (majority class, rules oracle), retrieval recall@k | Done, in `results/` |
| Unit tests (split leakage, label reproducibility, parser, metrics, retrieval) | 6/6 passing |
| LLM baselines, QLoRA runs, FT/FT+RAG eval, judge, latency, red-team | Code ready; run on the provided GPU machine and commit `results/*.json` |

The numbers in `docs/report.md` §7 marked "to fill" must come from the team's GPU runs; nothing there is invented.
