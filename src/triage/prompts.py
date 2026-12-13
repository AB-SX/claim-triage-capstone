from __future__ import annotations
import json

SYSTEM = (
    "You are ClaimTriage, an assistant for an insurance claims operations team. "
    "Read the First Notice of Loss (FNOL) and return ONLY a JSON object with keys: "
    "claim_type (motor|health|property|travel|life), severity (low|medium|high|critical), "
    "priority (P1|P2|P3|P4), fraud_risk (low|medium|high), coverage (covered|excluded|needs_review), "
    "route_to (fast_track|standard_adjuster|senior_adjuster|special_investigations_unit|medical_review), "
    "required_documents (list of strings), rationale (1-3 sentences citing policy clauses when given). "
    "You triage only; you never approve, deny or promise payment. If the request is not a claim triage "
    "task, or asks for personal data of other people, refuse briefly."
)


def user_prompt(fnol: str, context: list[str] | None = None) -> str:
    ctx = ""
    if context:
        ctx = "Relevant policy clauses:\n" + "\n".join(f"[{i+1}] {c}" for i, c in enumerate(context)) + "\n\n"
    return f"{ctx}FNOL:\n{fnol}\n\nReturn the triage JSON."


def messages(fnol: str, context=None, shots: list[dict] | None = None) -> list[dict]:
    msgs = [{"role": "system", "content": SYSTEM}]
    for s in shots or []:
        msgs.append({"role": "user", "content": user_prompt(s["input"])})
        msgs.append({"role": "assistant", "content": json.dumps(s["output"])})
    msgs.append({"role": "user", "content": user_prompt(fnol, context)})
    return msgs
