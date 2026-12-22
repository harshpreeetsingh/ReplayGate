"""Compare installed models on a balanced BANKING77 slice. Print only aggregate results."""
import csv
import json
from main import Trial, evaluate

with open("bank.tmp",encoding="utf8") as handle:
    rows=list(csv.DictReader(handle))
labels=["card_arrival","change_pin","lost_or_stolen_card"]
cases=[dict(message=row["text"],expected=label) for label in labels
       for row in [r for r in rows if r["category"]==label][:10]]
if len(cases)!=30:
    raise ValueError("Expected ten rows per label.")
report=evaluate(Trial(cases=cases,baseline="Label the ticket.",candidate="Label the ticket.",compare_models=True))
report.pop("rows")
print(json.dumps(report,indent=2))
