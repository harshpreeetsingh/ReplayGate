"""Decide which evaluated config meets an accuracy floor and optional latency budget."""
import argparse
import json
import sys
from pathlib import Path


def ship_report(report, latency_budget_ms=None):
    if "metrics" not in report or "threshold" not in report:
        raise ValueError("Report must include metrics and threshold.")
    threshold = report["threshold"]
    budget = latency_budget_ms if latency_budget_ms is not None else report.get("latency_budget_ms")
    configs = []
    for side in ("baseline", "candidate"):
        metrics = report["metrics"][side]
        blocked = []
        if metrics["accuracy"] < threshold:
            blocked.append("accuracy")
        if budget is not None and metrics["p95_ms"] > budget:
            blocked.append("latency")
        if side == "candidate" and report.get("regressions", 0):
            blocked.append("regressions")
        configs.append({
            "side": side,
            "model": metrics.get("model"),
            "accuracy": metrics["accuracy"],
            "correct": report.get("correct", [None, None])[0 if side == "baseline" else 1],
            "p95_ms": metrics["p95_ms"],
            "ship": not blocked,
            "blocked_by": blocked,
        })
    shippable = [item["side"] for item in configs if item["ship"]]
    if "candidate" in shippable:
        recommendation = "candidate"
    elif "baseline" in shippable:
        recommendation = "baseline"
    else:
        recommendation = None
    return {
        "threshold": threshold,
        "latency_budget_ms": budget,
        "configs": configs,
        "recommendation": recommendation,
        "rule": (
            "Ship a config only if accuracy is at least the threshold"
            + (" and p95 latency is within the budget" if budget is not None else "")
            + ". The candidate must also introduce zero regressions."
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", nargs="?", default="comparison.json")
    parser.add_argument("--budget-ms", type=int, default=None)
    args = parser.parse_args(argv)
    report = json.loads(Path(args.report).read_text(encoding="utf8"))
    result = ship_report(report, args.budget_ms)
    print(json.dumps(result, indent=2))
    return 0 if result["recommendation"] else 1


if __name__ == "__main__":
    sys.exit(main())
