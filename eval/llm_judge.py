"""LLM-as-judge rubric (1-5 per criterion) on held-out predictions. Judge = a different, larger model
via any OpenAI-compatible API (JUDGE_BASE_URL / JUDGE_MODEL), never the model under test."""
import json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
RUBRIC = """You are grading an insurance claim triage output against a gold reference.
Score each criterion 1-5 and return JSON {"correctness":int,"jargon":int,"schema":int,"tone":int,"grounding":int,"comment":str}.
correctness: routing/coverage/severity decisions match gold. jargon: correct insurance terminology (FNOL, SIU, waiting period, exclusion).
schema: valid JSON with all required keys. tone: neutral, professional, makes no settlement promises.
grounding: rationale cites the right policy clauses and invents none."""

def main(cond):
    from openai import OpenAI
    c = OpenAI(base_url=os.getenv("JUDGE_BASE_URL"), api_key=os.getenv("JUDGE_API_KEY"))
    test = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "data/test.jsonl")}
    scores = []
    for l in open(ROOT / f"results/{cond}_preds.jsonl"):
        p = json.loads(l); g = test[p["id"]]
        r = c.chat.completions.create(model=os.getenv("JUDGE_MODEL", "gpt-4o"), temperature=0, response_format={"type": "json_object"},
            messages=[{"role": "system", "content": RUBRIC}, {"role": "user", "content": f"FNOL: {g['input']}\nGOLD: {json.dumps(g['output'])}\nPREDICTION: {p['output']}"}])
        scores.append(json.loads(r.choices[0].message.content))
    keys = ["correctness", "jargon", "schema", "tone", "grounding"]
    agg = {k: round(sum(s[k] for s in scores) / len(scores), 2) for k in keys}
    (ROOT / f"results/{cond}_judge.json").write_text(json.dumps(agg, indent=2)); print(agg)

if __name__ == "__main__":
    main(sys.argv[1])
