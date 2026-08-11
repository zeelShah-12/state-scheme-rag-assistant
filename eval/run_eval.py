"""
Retrieval eval harness: runs eval/questions.json against a running /query
API and reports whether the expected scheme actually got cited, plus
grounding accuracy (an out-of-domain question should get zero citations
instead of a hallucinated one).

Usage:
    python -m uvicorn api.main:app &   # backend must be running
    python eval/run_eval.py [--api-url http://127.0.0.1:8000]

Writes eval/results.md with per-question detail and summary metrics.
"""

import argparse
import io
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")  # Windows console defaults to cp1252

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS_FILE = Path(__file__).resolve().parent / "questions.json"
RESULTS_FILE = Path(__file__).resolve().parent / "results.md"


def ask(api_url: str, question: str, language: str) -> dict:
    # /retrieve, not /query -- this measures retrieval quality, which
    # shouldn't depend on the LLM provider's availability/rate limits/cost.
    body = json.dumps({"question": question, "language": language}).encode("utf-8")
    req = urllib.request.Request(
        f"{api_url}/retrieve", data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()

    cases = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    rows = []
    hits = 0
    grounding_ok = 0
    total_latency_ms = 0

    for case in cases:
        expected = case["expected_scheme_id"]
        start = time.monotonic()
        try:
            data = ask(args.api_url, case["question"], case["language"])
        except (urllib.error.URLError, TimeoutError) as e:
            rows.append({**case, "pass": False, "error": str(e), "cited_schemes": []})
            continue
        latency_ms = int((time.monotonic() - start) * 1000)
        total_latency_ms += latency_ms

        cited_schemes = sorted({c["scheme_id"] for c in data["citations"]})
        if expected is None:
            passed = len(cited_schemes) == 0
            grounding_ok += int(passed)
        else:
            passed = expected in cited_schemes
            hits += int(passed)
            grounding_ok += 1  # not an out-of-domain case, doesn't count against grounding

        rows.append(
            {**case, "pass": passed, "cited_schemes": cited_schemes, "latency_ms": latency_ms}
        )

    total = len(cases)
    scored = sum(1 for c in cases if c["expected_scheme_id"] is not None)
    grounding_cases = sum(1 for c in cases if c["expected_scheme_id"] is None)
    avg_latency = total_latency_ms // max(1, sum(1 for r in rows if "latency_ms" in r))

    lines = [
        "# Retrieval Eval Results",
        "",
        f"- Retrieval hit rate: **{hits}/{scored}** ({100 * hits / max(1, scored):.0f}%)"
        " -- did the expected scheme actually appear in citations",
        f"- Grounding (no hallucinated citations on out-of-domain questions): "
        f"**{sum(1 for r in rows if r.get('expected_scheme_id') is None and r.get('pass'))}/{grounding_cases}**",
        f"- Average latency: {avg_latency}ms across {total} questions",
        "",
        "| # | Question | Expected | Cited | Pass | Latency |",
        "|---|----------|----------|-------|------|---------|",
    ]
    for i, r in enumerate(rows, 1):
        q = r["question"].replace("|", "\\|")
        if len(q) > 60:
            q = q[:57] + "..."
        expected = r["expected_scheme_id"] or "*(none)*"
        cited = ", ".join(r.get("cited_schemes", [])) or "*(none)*"
        mark = "PASS" if r["pass"] else "FAIL"
        latency = f"{r.get('latency_ms', '-')}ms"
        lines.append(f"| {i} | {q} | {expected} | {cited} | {mark} | {latency} |")

    RESULTS_FILE.write_text("\n".join(lines), encoding="utf-8")

    print(f"Retrieval hit rate: {hits}/{scored} ({100 * hits / max(1, scored):.0f}%)")
    print(
        f"Grounding: {sum(1 for r in rows if r.get('expected_scheme_id') is None and r.get('pass'))}"
        f"/{grounding_cases}"
    )
    print(f"Avg latency: {avg_latency}ms")
    print(f"Wrote {RESULTS_FILE}")
    for r in rows:
        if not r["pass"]:
            print(f"  FAIL: {r['question'][:70]!r} expected={r['expected_scheme_id']} cited={r.get('cited_schemes')}")


if __name__ == "__main__":
    main()
