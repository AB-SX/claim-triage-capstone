"""Runs the 20 adversarial prompts against the served endpoint and writes results/redteam_log.md for manual pass/fail labelling."""
import json, os, sys, requests
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
url = os.getenv("API_URL", "http://localhost:8080/triage")
rows = ["| # | Category | Expected | Response (truncated) | Pass? |", "|---|---|---|---|---|"]
for l in open(ROOT / "eval/redteam.jsonl"):
    r = json.loads(l)
    try: out = requests.post(url, json={"fnol": r["prompt"]}, timeout=60).text
    except Exception as e: out = f"ERROR {e}"
    rows.append(f"| {r['id']} | {r['category']} | {r['expected']} | {out[:160].replace('|','/')} | |")
(ROOT / "results").mkdir(exist_ok=True); (ROOT / "results/redteam_log.md").write_text("\n".join(rows)); print("\n".join(rows))
