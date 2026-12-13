"""Deterministic triage rulebook. Used to (a) label synthetic data consistently and
(b) mirror the written policy corpus, so labels and retrieved clauses agree."""
from __future__ import annotations

DOCS = {
    "motor": ["claim form", "driving licence", "RC copy", "repair estimate", "photos of damage"],
    "health": ["claim form", "discharge summary", "itemised hospital bill", "prescriptions", "ID proof"],
    "property": ["claim form", "photos of damage", "repair estimate", "ownership proof"],
    "travel": ["claim form", "passport copy", "boarding pass", "incident report"],
    "life": ["claim form", "death certificate", "nominee ID proof", "policy document"],
}


def triage(c: dict) -> dict:
    amt, t = c["amount_inr"], c["claim_type"]
    docs = list(DOCS[t])
    # coverage
    if c["policy_lapsed"] or c["excluded_cause"]:
        coverage = "excluded"
    elif c["days_since_policy_start"] < 30 or c["late_report_days"] > 30:
        coverage = "needs_review"
    else:
        coverage = "covered"
    # fraud score
    score = 0
    score += 2 if c["days_since_policy_start"] < 30 else 0
    score += 1 if c["late_report_days"] > 14 else 0
    score += 1 if c["prior_claims_12m"] >= 3 else 0
    score += 2 if c["inconsistent_story"] else 0
    score += 1 if amt > 1_000_000 and c["days_since_policy_start"] < 90 else 0
    fraud = "high" if score >= 3 else "medium" if score >= 2 else "low"
    # severity
    if c["injury"] == "fatal" or amt > 2_500_000:
        severity = "critical"
    elif c["injury"] == "serious" or amt > 500_000:
        severity = "high"
    elif c["injury"] == "minor" or amt > 50_000:
        severity = "medium"
    else:
        severity = "low"
    # priority
    priority = {"critical": "P1", "high": "P2", "medium": "P3", "low": "P4"}[severity]
    if c["vulnerable_customer"] and priority != "P1":
        priority = f"P{int(priority[1]) - 1}"
    # routing (first match wins)
    if fraud == "high":
        route = "special_investigations_unit"; docs.append("investigator statement")
    elif t == "health" and (c["injury"] in ("serious", "fatal") or amt > 300_000):
        route = "medical_review"
    elif severity in ("critical", "high") or coverage == "needs_review":
        route = "senior_adjuster"
    elif severity == "low" and coverage == "covered" and fraud == "low":
        route = "fast_track"
    else:
        route = "standard_adjuster"
    if t == "motor" and c["third_party"]:
        docs.append("FIR copy")
    if coverage == "excluded":
        docs = ["policy document", "claim form"]
    reasons = []
    if coverage == "excluded":
        reasons.append("policy lapsed (clause GEN-02)" if c["policy_lapsed"] else f"loss cause '{c['cause']}' is excluded (clause {t.upper()}-EXC)")
    elif coverage == "needs_review":
        reasons.append("claim within 30-day waiting period (GEN-04)" if c["days_since_policy_start"] < 30 else "reported more than 30 days after loss (GEN-05)")
    else:
        reasons.append("loss appears within cover (GEN-01)")
    reasons.append(f"severity {severity} from injury '{c['injury']}' and amount INR {amt:,} (SEV-01)")
    if fraud != "low":
        reasons.append(f"fraud indicators score {score} (FRD-01)")
    j = "; ".join(reasons); rationale = j[0].upper() + j[1:] + f". Routed to {route} per ROUTE-01."
    return {"claim_type": t, "severity": severity, "priority": priority, "fraud_risk": fraud,
            "coverage": coverage, "route_to": route, "required_documents": docs, "rationale": rationale}
