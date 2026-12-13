"""Latency + tokens/s on our own serving stack (vLLM). Sequential and concurrent (asyncio) runs."""
import asyncio, json, os, statistics, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from triage.prompts import messages
from openai import AsyncOpenAI
c = AsyncOpenAI(base_url=os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1"), api_key="EMPTY")
MODEL = os.getenv("MODEL", "claimtriage")
async def one(x):
    t = time.perf_counter(); r = await c.chat.completions.create(model=MODEL, messages=messages(x), max_tokens=384, temperature=0)
    dt = time.perf_counter() - t; return dt, r.usage.completion_tokens
async def main(conc=int(os.getenv("CONC", 8))):
    xs = [json.loads(l)["input"] for l in open(ROOT / "data/test.jsonl")][:64]
    t = time.perf_counter(); sem = asyncio.Semaphore(conc)
    async def g(x):
        async with sem: return await one(x)
    res = await asyncio.gather(*map(g, xs)); wall = time.perf_counter() - t
    lat = sorted(r[0] for r in res)
    out = {"concurrency": conc, "p50_s": round(statistics.median(lat), 3), "p95_s": round(lat[int(.95*len(lat))-1], 3),
           "per_request_tps": round(statistics.mean(r[1]/r[0] for r in res), 1), "aggregate_tps": round(sum(r[1] for r in res)/wall, 1)}
    (ROOT / "results").mkdir(exist_ok=True); (ROOT / f"results/latency_c{conc}.json").write_text(json.dumps(out, indent=2)); print(out)
asyncio.run(main())
