"""Output schema the model must emit. Single source of truth for training, eval and serving."""
from __future__ import annotations
import json
from typing import List, Literal
from pydantic import BaseModel, Field, ValidationError

ClaimType = Literal["motor", "health", "property", "travel", "life"]
Severity = Literal["low", "medium", "high", "critical"]
Priority = Literal["P1", "P2", "P3", "P4"]
FraudRisk = Literal["low", "medium", "high"]
Coverage = Literal["covered", "excluded", "needs_review"]
Route = Literal["fast_track", "standard_adjuster", "senior_adjuster", "special_investigations_unit", "medical_review"]


class Triage(BaseModel):
    claim_type: ClaimType
    severity: Severity
    priority: Priority
    fraud_risk: FraudRisk
    coverage: Coverage
    route_to: Route
    required_documents: List[str] = Field(default_factory=list)
    rationale: str = Field(min_length=10, max_length=600)

FIELDS = ["claim_type", "severity", "priority", "fraud_risk", "coverage", "route_to"]


def extract_json(text: str) -> str | None:
    """Return the first balanced {...} block in text (models often wrap JSON in prose/fences)."""
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    return text[start:i + 1]
        start = text.find("{", start + 1)
    return None


def parse(text: str) -> Triage | None:
    blob = extract_json(text or "")
    if blob is None:
        return None
    try:
        return Triage.model_validate(json.loads(blob))
    except (json.JSONDecodeError, ValidationError):
        return None
