"""Deterministic retrieval and tool-trace checks for paired JSON fixtures."""
import json
import sys
from statistics import mean


def _require_mapping(value, where):
    if not isinstance(value, dict):
        raise ValueError(f"{where} must be an object.")
    return value


def _require_list(value, where):
    if not isinstance(value, list):
        raise ValueError(f"{where} must be a list.")
    return value


def _require_text(value, where):
    if not isinstance(value, str):
        raise ValueError(f"{where} must be a string.")
    return value


def step_tool(step, where):
    if isinstance(step, str) and step.strip():
        return step.strip()
    if isinstance(step, dict):
        tool = step.get("tool")
        if isinstance(tool, str) and tool.strip():
            return tool.strip()
    raise ValueError(f"{where} must be a step name or an object with a tool.")


def structured_steps(steps):
    return any(isinstance(step, dict) for step in steps)


def args_valid(steps, required_args, where):
    required_args = required_args or {}
    if not isinstance(required_args, dict):
        raise ValueError("required_args must be an object of tool name to argument names.")
    for index, step in enumerate(steps, 1):
        if not isinstance(step, dict):
            return False
        tool = step_tool(step, f"{where}[{index}]")
        args = step.get("args", {})
        if not isinstance(args, dict):
            return False
        for key in required_args.get(tool, []):
            value = args.get(key)
            if value is None or (isinstance(value, str) and not value.strip()):
                return False
    return True


def reads_grounded(steps, retrieved):
    retrieved_ids = set(retrieved)
    reads = []
    for step in steps:
        if isinstance(step, dict) and step_tool(step, "step") == "read":
            reads.append(step)
    if not reads:
        return False
    for step in reads:
        args = step.get("args") if isinstance(step.get("args"), dict) else {}
        if args.get("id") not in retrieved_ids:
            return False
    return True


def score(case, side):
    case = _require_mapping(case, "case")
    run = _require_mapping(case.get(side), side)
    expected = set(_require_list(case.get("relevant"), "relevant"))
    retrieved = _require_list(run.get("retrieved"), f"{side}.retrieved")
    citations = _require_list(run.get("citations"), f"{side}.citations")
    steps = _require_list(run.get("steps"), f"{side}.steps")
    expected_steps = _require_list(case.get("expected_steps"), "expected_steps")
    answer = _require_text(run.get("answer"), f"{side}.answer")
    gold = _require_text(case.get("answer"), "answer")
    if not expected:
        raise ValueError("Provide relevant IDs and a ranked list.")
    cited = set(citations)
    rank = next((i for i, doc in enumerate(retrieved, 1) if doc in expected), None)
    names = [step_tool(step, f"{side}.steps") for step in steps]
    expected_names = [step_tool(step, "expected_steps") for step in expected_steps]
    result = {
        "recall_at_3": len(set(retrieved[:3]) & expected) / len(expected),
        "reciprocal_rank": 1 / rank if rank else 0,
        "citations_valid": bool(cited) and cited <= expected & set(retrieved),
        "steps_match": names == expected_names,
        "answer_match": answer.strip().casefold() == gold.strip().casefold(),
    }
    if structured_steps(steps) or structured_steps(expected_steps):
        result["tool_args_valid"] = args_valid(steps, case.get("required_args"), f"{side}.steps")
        result["reads_grounded"] = reads_grounded(steps, retrieved)
        if cited and result["reads_grounded"]:
            read_ids = {
                step.get("args", {}).get("id")
                for step in steps
                if isinstance(step, dict) and step.get("tool") == "read"
            }
            result["citations_valid"] = result["citations_valid"] and cited <= read_ids
        elif cited:
            result["citations_valid"] = False
    return result


def compare(cases):
    cases = _require_list(cases, "fixture")
    if not cases:
        raise ValueError("Use distinct IDs and at least one case.")
    ids = []
    for case in cases:
        case = _require_mapping(case, "case")
        if "id" not in case:
            raise ValueError("Each case needs an id.")
        ids.append(case["id"])
    if len(set(ids)) != len(ids):
        raise ValueError("Use distinct IDs and at least one case.")
    results = []
    for case in cases:
        baseline, candidate = (score(case, side) for side in ["baseline", "candidate"])
        if set(baseline) != set(candidate):
            raise ValueError("Baseline and candidate traces must use the same step format.")
        results.append(
            dict(
                id=case["id"],
                baseline=baseline,
                candidate=candidate,
                regressions=[key for key in candidate if candidate[key] < baseline[key]],
            )
        )
    summary = {
        side: {key: mean(row[side][key] for row in results) for key in results[0][side]}
        for side in ["baseline", "candidate"]
    }
    passed = all(not row["regressions"] and all(row["candidate"].values()) for row in results)
    return dict(decision="PASS" if passed else "HOLD", summary=summary, cases=results)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python evidence.py FIXTURE.json", file=sys.stderr)
        sys.exit(2)
    try:
        with open(sys.argv[1], encoding="utf8") as handle:
            report = compare(json.load(handle))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(exc, file=sys.stderr)
        sys.exit(2)
    print(json.dumps(report, indent=2))
    sys.exit(int(report["decision"] == "HOLD"))
