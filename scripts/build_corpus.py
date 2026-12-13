"""Week 3: build a 300-document policy/SOP corpus (policy wordings, exclusions, SOPs, IRDAI-style guidance
paraphrased, FAQs). Each doc is a short markdown file with an id, used by the RAG layer."""
import json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from triage.rules import DOCS
from generate_dataset import CAUSES

CORE = {
 "GEN-01": "A loss is covered when the policy is in force, the cause is not excluded, the waiting period has passed and the loss is reported within 30 days.",
 "GEN-02": "If the premium is unpaid and the policy has lapsed on the date of loss, the claim is excluded. Request policy document and claim form only.",
 "GEN-04": "Claims arising within 30 days of policy inception fall within the waiting period and must be marked needs_review.",
 "GEN-05": "Losses reported more than 30 days after the event require condonation of delay and are marked needs_review.",
 "SEV-01": "Severity: critical if fatality or amount above INR 25,00,000; high if serious injury or above INR 5,00,000; medium if minor injury or above INR 50,000; otherwise low.",
 "PRI-01": "Priority maps from severity: critical P1, high P2, medium P3, low P4. Vulnerable customers (senior citizens, hardship, disability) are raised one level, never above P1.",
 "FRD-01": "Fraud indicator score: +2 claim within 30 days of inception, +1 reported more than 14 days late, +1 three or more prior claims in 12 months, +2 inconsistent account or evidence, +1 amount above INR 10,00,000 within 90 days of inception. Score 3+ high, 2 medium, else low.",
 "ROUTE-01": "Routing order: high fraud risk to special_investigations_unit; health claims with serious/fatal injury or above INR 3,00,000 to medical_review; high/critical severity or needs_review coverage to senior_adjuster; low severity, covered, low fraud to fast_track; everything else standard_adjuster.",
 "DOC-01": "Motor claims involving a third party additionally require an FIR copy. SIU referrals additionally require an investigator statement.",
 "HITL-01": "The triage assistant never approves, rejects or promises settlement. All coverage decisions are confirmed by a licensed adjuster.",
}

def main():
    rng = random.Random(7); out = Path("corpus/docs"); out.mkdir(parents=True, exist_ok=True); docs = []
    for k, v in CORE.items(): docs.append((k, f"Clause {k}", v))
    for t, causes in CAUSES.items():
        docs.append((f"{t.upper()}-DOCS", f"{t} document checklist", f"For {t} claims collect: " + ", ".join(DOCS[t]) + "."))
        ex = [c for c, e in causes if e]
        docs.append((f"{t.upper()}-EXC", f"{t} exclusions", f"The following causes are excluded under {t} policies: " + "; ".join(ex) + ". Mark coverage excluded."))
        for c, e in causes:
            docs.append((f"{t.upper()}-FAQ-{len(docs)}", f"FAQ: {c}", f"Q: Is '{c}' covered under a {t} policy? A: " + ("No, this is a listed exclusion; see " + t.upper() + "-EXC." if e else "Yes, subject to GEN-01 conditions and the deductible.")))
    # filler SOP / guidance docs to reach a realistic 300-doc corpus (distractors for retrieval)
    topics = ["call handling", "data privacy (DPDP Act 2023)", "grievance redressal", "surveyor appointment", "cashless network", "deductibles",
              "sum insured", "salvage", "subrogation", "co-payment", "room-rent capping", "no-claim bonus", "endorsements", "nominee updates", "KYC"]
    while len(docs) < 300:
        tp = rng.choice(topics); t = rng.choice(list(CAUSES)); i = len(docs)
        docs.append((f"SOP-{i:03d}", f"SOP {tp} ({t})", f"Standard operating procedure for {tp} in {t} claims. Step {rng.randint(1,9)}: the handler verifies records, logs the action in the claims system and informs the customer within {rng.choice([24,48,72])} hours. This SOP does not change coverage or routing."))
    meta = []
    for did, title, body in docs:
        (out / f"{did}.md").write_text(f"# {title}\nid: {did}\n\n{body}\n"); meta.append({"id": did, "title": title, "text": body})
    Path("corpus/corpus.jsonl").write_text("\n".join(json.dumps(m) for m in meta) + "\n")
    print(len(docs), "docs")

if __name__ == "__main__":
    main()
