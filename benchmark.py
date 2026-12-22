import csv, json
from main import Trial, evaluate
from pathlib import Path

labels = ["card_arrival", "change_pin", "lost_or_stolen_card"]
with open("bank.tmp") as f:
    data = list(csv.DictReader(f))
cases = [dict(message=r["text"], expected=k) for k in labels for r in
         [r for r in data if r["category"] == k][:10]]
assert len(cases)==30
trial=Trial(baseline="Label the ticket.",candidate="Classify the ticket. Delivery questions mean card_arrival. PIN updates mean change_pin. Missing cards after delivery mean lost_or_stolen_card.",cases=cases)
report=evaluate(trial)
print(report["correct"],report["decision"])
Path("results.json").write_text(json.dumps(dict(prompts=[trial.baseline,trial.candidate],
    model=report["model"],predictions=[row[1:] for row in report["rows"]]),indent=2))
