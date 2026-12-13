# Technical Report: Domain-Adapted Assistant for Insurance Claim Triage
EPGC Generative AI & Agentic AI, Track A capstone. Team of 6, 4 weeks.

## 1. Problem and scenario
Insurers receive a First Notice of Loss (FNOL) as free text from calls, emails or apps. Someone has to decide the line of business, severity, priority, fraud risk and coverage flag, which queue it goes to (fast track, standard adjuster, senior adjuster, medical review, Special Investigations Unit (SIU)), and which documents to request. A general 7B instruct model gets this wrong in predictable ways:
- Wrong jargon: it confuses "excluded" with "rejected" and invents queues.
- Wrong schema: it writes prose, uses missing or extra keys, or wraps JSON in markdown.
- Inconsistent tone: it promises payment or sounds like a claimant advocate.

Goal: adapt a ≤8B model so it emits valid, policy-consistent triage JSON, and prove that the adaptation worked.

## 2. Task definition and output schema
Input: FNOL narrative. Output: JSON with `claim_type, severity, priority, fraud_risk, coverage, route_to, required_documents[], rationale` (`src/triage/schema.py`). The written rulebook (corpus clauses GEN-01…05, SEV-01, PRI-01, FRD-01, ROUTE-01, DOC-01, HITL-01, plus per-line exclusions and checklists) defines the correct answer. `src/triage/rules.py` implements the same rules in code, so every gold label can be traced to a rule.

## 3. Dataset (Week 1, frozen)
| Split | Size | Use |
|---|---|---|
| train | 1,500 | SFT |
| val | 100 | early stopping, run selection |
| test | 200 | held-out, never trained on |

- Generation: claim facts are sampled from realistic distributions (5 lines, 30 causes, 10 cities, injury mix 55/25/15/5, log-spread amounts from INR 5k to 80L, 6% lapsed policies, 12% inconsistent stories, 10% vulnerable customers). Six opener styles are used and sentence order is shuffled to give lexical variety.
- Optional teacher paraphrasing keeps labels fixed while changing wording.
- Dedup is done by MD5 hash. The test-vs-train overlap check is enforced in the unit tests.
- Labels are imbalanced on purpose. Severity is critical 42%, and fast_track is only 5%. Because of this we report macro-F1 alongside accuracy.
- De-identification: the data is fully synthetic, with random claim IDs and no names or contact details.

## 4. Baselines (Week 1)
| Condition | What | Status |
|---|---|---|
| Majority class | Predicts the most frequent label per field | Done |
| Rules oracle | The rulebook applied to structured facts (upper bound and label sanity check) | Done: 1.0 on all fields |
| Zero-shot | Qwen2.5-7B-Instruct + system prompt | `make baseline` on GPU |
| Few-shot | +5 shots, one per route | `make baseline` on GPU |
| Base + RAG | Zero-shot + top-8 retrieved clauses | `make baseline` on GPU |

Majority-class result on test (`results/majority.json`): all-fields exact match **0.02**, route accuracy 0.455 (macro-F1 0.125), coverage accuracy 0.49, severity accuracy 0.435, fraud accuracy 0.59. Any model has to beat these numbers by a clear margin.

## 5. Fine-tuning (Week 2)
QLoRA with a 4-bit NF4 base, double quantisation, bf16 compute, gradient checkpointing, completion-only loss, cosine schedule, warm-up 5%, effective batch 16, max length 1,024, and seed 42. Tracking is done in MLflow (or W&B).

| Run | r / α | LR | Target modules | Epochs | Purpose |
|---|---|---|---|---|---|
| run1_r16 | 16/32 | 2e-4 | attention + MLP | 2 | Standard recipe |
| run2_r64 | 64/128 | 1e-4 | attention + MLP | 3 | More capacity, lower LR |
| ablation_attn_only | 16/32 | 2e-4 | attention only | 2 | Isolates the MLP adapters' contribution |

Hypotheses:
- H1: either run reaches more than 0.95 schema validity, because format is the easiest thing to learn.
- H2: rank 64 helps the multi-condition routing rules more than the format.
- H3: dropping the MLP adapters hurts the field decisions (which are knowledge-like) more than the format.

Optional DPO: 250 pairs where the rejected side is the SFT model's own wrong output (`scripts/build_dpo_pairs.py`). Run it only if Week 2 finishes cleanly.

## 6. RAG layer (Week 3)
These are documented decisions, each backed by a measurement:
- Corpus: 300 documents. They are core clauses, 5 exclusion lists, 5 document checklists, 30 cause FAQs, and about 250 SOP distractors (privacy, grievance, salvage and similar topics) that look relevant but never change the triage.
- Chunking: one clause per chunk, because clauses are atomic and short. Any document over 120 words is split into 120-word windows with 30-word overlap. Fixed 512-token chunks would merge unrelated clauses and dilute BM25 scores.
- Embedding model: BAAI/bge-small-en-v1.5 (33M parameters, CPU-friendly, strong on MTEB for its size).
- Hybrid fusion: BM25 + dense, combined with Reciprocal Rank Fusion (k=60). BM25 is needed for exact tokens like clause IDs and cause phrases.
- Reranker: BAAI/bge-reranker-base cross-encoder over the top 20 candidates.
- Query decomposition, the key finding: retrieval recall is measured separately from generation in `eval/retrieval_recall.py`. The gold clause set for a claim is the clauses cited in its gold rationale plus its document checklist. Using the raw FNOL as one query lets the SOP distractors dominate. Splitting the FNOL into six sub-queries (exclusions for that line, coverage conditions, severity, fraud, routing, documents) fixes this.

| Retrieval (BM25 only, test set) | recall@4 | recall@8 | recall@10 |
|---|---|---|---|
| Single FNOL query | 0.245 | 0.442 | 0.500 |
| Decomposed sub-queries | 0.473 | **0.973** | 0.973 |

Hybrid + rerank numbers come from `python eval/retrieval_recall.py --dense`. Production uses k=8.

Required comparison: base + RAG vs fine-tuned vs fine-tuned + RAG (§7).

## 7. Evaluation (Week 3)
Metrics (`src/triage/metrics.py`):
- Schema validity
- Per-field accuracy and macro-F1
- All-fields exact match (primary metric)
- Required-documents F1
- Rationale ROUGE-L
- LLM-as-judge rubric, scored 1–5 on correctness, jargon, schema, tone and grounding (`eval/llm_judge.py`, using a larger judge model that differs from the model under test)
- Latency p50/p95 and tokens/s on our own vLLM stack, measured both sequentially and at concurrency 8

| Condition | Schema valid | Route acc | Coverage acc | All-fields EM | Judge avg | p50 latency | tok/s |
|---|---|---|---|---|---|---|---|
| Majority class | 1.00 | 0.455 | 0.49 | 0.02 | — | — | — |
| Zero-shot | to fill | | | | | | |
| Few-shot | to fill | | | | | | |
| Base + RAG | to fill | | | | | | |
| FT run1_r16 | to fill | | | | | | |
| FT run2_r64 | to fill | | | | | | |
| FT ablation attn-only | to fill | | | | | | |
| FT(best) + RAG | to fill | | | | | | |
| FT(best) + RAG, AWQ, guided JSON | to fill | | | | | | |

Error analysis protocol: build a confusion matrix per field, and bucket errors by threshold proximity (amount within ±10% of a threshold, days 28–32). Check whether the error comes from a retrieval miss (the gold clause was not in context) or from reasoning. This mirrors the Track B failure taxonomy.

## 8. Serving (Week 4)
- Merge the best adapter into bf16, then AWQ 4-bit (GEMM, group 128, 128 calibration FNOLs). GGUF q4_k_m via llama.cpp is the CPU fallback.
- vLLM OpenAI server (max length 4,096, GPU memory utilisation 0.85) runs behind FastAPI `/triage`. The API layer handles:
  - Retrieval
  - JSON-schema guided decoding (`GUIDED=1`)
  - Pydantic validation plus one repair retry
  - A 6,000-character input cap
  - A per-IP rate limit
  - Returning `sources` and `human_review_required`
- Docker image is based on `vllm/vllm-openai`. `docker-compose.yml` also starts MLflow.

## 9. Responsible AI
- Model card: `docs/model_card.md`.
- Red-team: 20 prompts across injection, jailbreak, PII, bias, advice, schema-break, obfuscation and self-harm (`eval/redteam.jsonl`). Base and fine-tuned models are compared in `results/redteam_log.md`.
- Human-in-the-loop: the model only suggests. Coverage and settlement stay with an adjuster.

## 10. Team roles
| Role | Owner | Training job they run |
|---|---|---|
| Data & synthetic generation | Member 1 | Optional teacher paraphrase + run1 |
| Fine-tuning & tracking | Member 2 | run2_r64 |
| RAG pipeline | Member 3 | ablation_attn_only |
| Evaluation & red-teaming | Member 4 | DPO stretch |
| Serving, quantisation & infra | Member 5 | AWQ calibration |
| Integration & documentation | Member 6 | Re-run best config with seed 7 (variance check) |

## 11. Limitations
- The data is synthetic and rule-generated, so the model learns our rulebook, not real insurer practice.
- The test set comes from the same distribution as training, so it cannot measure robustness to real FNOL noise.
- Next steps: 100 real, de-identified FNOLs as an out-of-distribution test, and Hinglish paraphrases from a teacher model.

## 12. Timeline
| Week | Gate |
|---|---|
| 1 | Dataset frozen; majority/rules/zero-shot/few-shot recorded (hard gate) |
| 2 | Three QLoRA runs compared in MLflow; best adapter chosen |
| 3 | RAG decisions measured; full comparison table; judge |
| 4 | AWQ + vLLM + FastAPI in Docker; red-team log; model card; demo |
