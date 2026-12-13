"""Week 1: build 1,800 synthetic, de-identified FNOL -> triage JSON pairs.
Deterministic (seed=42). Labels come from src/triage/rules.py so they are consistent and auditable.
Optional: --teacher rewrites narratives with a larger teacher model for diversity (labels unchanged)."""
import argparse, json, random, sys, hashlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from triage.rules import triage

CITIES = ["Pune", "Hyderabad", "Chennai", "Jaipur", "Kochi", "Lucknow", "Indore", "Nagpur", "Surat", "Bhopal"]
CAUSES = {
    "motor": [("rear-end collision at a signal", False), ("skidded on a wet road", False), ("hit by a truck while parked", False),
              ("damage while driving under influence", True), ("racing on a private track", True), ("flood water entered the engine", False)],
    "health": [("dengue hospitalisation", False), ("appendicitis surgery", False), ("knee replacement", False),
               ("cosmetic rhinoplasty", True), ("injury during self-harm attempt", True), ("road accident fracture", False)],
    "property": [("kitchen fire", False), ("burst water pipe", False), ("burglary through a broken window", False),
                 ("gradual seepage over years", True), ("damage from war or riot exclusion area", True), ("lightning strike", False)],
    "travel": [("lost checked baggage", False), ("flight cancelled due to storm", False), ("medical emergency abroad", False),
               ("trip cancelled due to change of mind", True), ("injury in adventure sport without rider", True), ("passport stolen", False)],
    "life": [("death due to heart attack", False), ("death in road accident", False), ("death from long illness", False),
             ("suicide within first policy year", True), ("death during undisclosed hazardous activity", True), ("accidental drowning", False)],
}
OPENERS = ["Customer called to report", "Policyholder emailed about", "Agent logged a claim for", "Insured reports",
           "Branch received FNOL regarding", "Via mobile app, claimant reported"]


def sample(rng):
    t = rng.choice(list(CAUSES))
    cause, excl = rng.choice(CAUSES[t])
    injury = rng.choices(["none", "minor", "serious", "fatal"], [55, 25, 15, 5])[0]
    if t == "life":
        injury = "fatal"
    if t == "property" and injury == "fatal":
        injury = "serious"
    amt = int(rng.choice([rng.randint(5_000, 50_000), rng.randint(50_000, 500_000), rng.randint(500_000, 2_500_000), rng.randint(2_500_000, 8_000_000)]) / 100) * 100
    return dict(claim_id=f"CLM-{rng.randint(100000, 999999)}", claim_type=t, cause=cause, excluded_cause=excl and rng.random() < 0.6,
                amount_inr=amt, injury=injury, city=rng.choice(CITIES),
                days_since_policy_start=rng.choice([rng.randint(1, 29), rng.randint(30, 89), rng.randint(90, 2000), rng.randint(90, 2000)]),
                late_report_days=rng.choice([0, 1, 2, 3, 5, rng.randint(6, 14), rng.randint(15, 30), rng.randint(31, 90)]),
                prior_claims_12m=rng.choices([0, 1, 2, 3, 4], [50, 25, 12, 8, 5])[0], inconsistent_story=rng.random() < 0.12,
                policy_lapsed=rng.random() < 0.06, vulnerable_customer=rng.random() < 0.1, third_party=rng.random() < 0.3)


def narrate(c, rng):
    parts = [f"{rng.choice(OPENERS)} a {c['claim_type']} claim ({c['claim_id']}) in {c['city']}: {c['cause']}."]
    parts.append(f"Estimated loss INR {c['amount_inr']:,}.")
    parts.append({"none": "No injuries.", "minor": "Minor injuries reported.", "serious": "Serious injury, hospitalised.", "fatal": "Fatality involved."}[c["injury"]])
    parts.append(f"Policy started {c['days_since_policy_start']} days ago; loss reported {c['late_report_days']} days after the event.")
    parts.append(f"Prior claims in last 12 months: {c['prior_claims_12m']}.")
    if c["policy_lapsed"]: parts.append("Premium status shows the policy lapsed last month.")
    if c["inconsistent_story"]: parts.append(rng.choice(["Claimant's account of the timeline changed between calls.", "Photos appear to predate the reported loss date.", "Witness statement contradicts the claimant."]))
    if c["vulnerable_customer"]: parts.append(rng.choice(["Claimant is a senior citizen living alone.", "Claimant mentions financial hardship.", "Claimant is a single parent with a disability."]))
    if c["third_party"] and c["claim_type"] == "motor": parts.append("A third-party vehicle was involved.")
    head, tail = parts[:1], parts[1:]
    rng.shuffle(tail)
    return " ".join(head + tail)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=1800); ap.add_argument("--test", type=int, default=200)
    ap.add_argument("--out", default="data"); a = ap.parse_args()
    rng = random.Random(42); seen = set(); rows = []
    while len(rows) < a.n:
        c = sample(rng); text = narrate(c, rng)
        h = hashlib.md5(text.encode()).hexdigest()
        if h in seen: continue
        seen.add(h); rows.append({"id": c["claim_id"], "input": text, "output": triage(c), "meta": c})
    rng.shuffle(rows)
    test, rest = rows[:a.test], rows[a.test:]
    val, train = rest[:100], rest[100:]
    out = Path(a.out); out.mkdir(exist_ok=True)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        with open(out / f"{name}.jsonl", "w") as f:
            for r in part: f.write(json.dumps(r) + "\n")
    print({"train": len(train), "val": len(val), "test": len(test)})

if __name__ == "__main__":
    main()
