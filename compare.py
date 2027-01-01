"""Compare two local Ollama models on the pinned BANKING77 slice."""
import argparse
import json
import os
import sys
from pathlib import Path

from fastapi import HTTPException

from banking import PROMPT, load_slice
from ship import ship_report


def recorded_report(path, budget_ms):
    report = json.loads(Path(path).read_text(encoding="utf8"))
    report["ship"] = ship_report(report, budget_ms)
    return report


def live_report(budget_ms):
    os.environ.setdefault("MODEL", "qwen2.5:0.5b")
    os.environ.setdefault("CHALLENGER_MODEL", "qwen2.5-coder:7b")
    from main import Trial, evaluate

    cases = load_slice()
    trial = Trial(
        cases=cases,
        baseline=PROMPT,
        candidate=PROMPT,
        compare_models=True,
        latency_budget_ms=budget_ms,
    )
    report = evaluate(trial)
    report["cases"] = [
        {
            "expected": row[1],
            "baseline": row[2],
            "candidate": row[3],
            "status": row[4],
            "baseline_ms": row[5],
            "candidate_ms": row[6],
        }
        for row in report.pop("rows")
    ]
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recorded",
        action="store_true",
        help="Score the committed comparison.json without calling a model.",
    )
    parser.add_argument("--budget-ms", type=int, default=None)
    parser.add_argument("--out", default="comparison.json")
    args = parser.parse_args(argv)
    try:
        if args.recorded:
            report = recorded_report("comparison.json", args.budget_ms)
        else:
            report = live_report(args.budget_ms)
            Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    except HTTPException as exc:
        print(exc.detail, file=sys.stderr)
        return 2
    except Exception as exc:
        print(exc, file=sys.stderr)
        return 2
    print(json.dumps({k: report[k] for k in report if k != "cases"}, indent=2))
    if report.get("cases"):
        changed = [row for row in report["cases"] if row["status"] != "stable"]
        print(json.dumps({"changed": changed}, indent=2))
    return 0 if report.get("decision") == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
