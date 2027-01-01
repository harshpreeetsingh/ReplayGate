"""Compare two prompts on the pinned BANKING77 slice with one local model."""
import json
import sys
from pathlib import Path

from banking import load_slice
from main import Trial, evaluate

BASELINE = "Label the ticket."
CANDIDATE = (
    "Classify the ticket. Delivery questions mean card_arrival. "
    "PIN updates mean change_pin. Missing cards after delivery mean lost_or_stolen_card."
)


def main():
    cases = load_slice()
    trial = Trial(baseline=BASELINE, candidate=CANDIDATE, cases=cases)
    report = evaluate(trial)
    print(report["correct"], report["decision"])
    Path("results.json").write_text(
        json.dumps(
            dict(
                prompts=[trial.baseline, trial.candidate],
                model=report["model"],
                predictions=[row[1:] for row in report["rows"]],
            ),
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )
    return 0 if report["decision"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
