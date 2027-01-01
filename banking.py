"""Pinned BANKING77 slice used by the recorded 30-query comparisons."""
import csv
import hashlib
import json
from pathlib import Path
from urllib.request import urlretrieve

DATASET_URL = (
    "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/"
    "master/banking_data/test.csv"
)
DATASET_SHA256 = "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d"
LABELS = ("card_arrival", "change_pin", "lost_or_stolen_card")
PER_LABEL = 10
EXPECTED_FINGERPRINT = "7d8d62b0fc0ff0270bd6d7f9faf2b3f5a1618955ff4c5bd121880b3b11e97f3f"
DEFAULT_PATH = Path("bank.tmp")
PROMPT = "Label the ticket."


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dataset_fingerprint(cases):
    payload = [{"message": case["message"], "expected": case["expected"]} for case in cases]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def ensure_dataset(path=DEFAULT_PATH, download=True):
    path = Path(path)
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"Missing {path}. Download {DATASET_URL}")
        urlretrieve(DATASET_URL, path)
    digest = file_sha256(path)
    if digest != DATASET_SHA256:
        raise ValueError(
            f"{path} does not match the pinned BANKING77 test.csv "
            f"(sha256 {digest}, expected {DATASET_SHA256})."
        )
    return path


def load_slice(path=DEFAULT_PATH, download=True):
    path = ensure_dataset(path, download=download)
    with path.open(encoding="utf8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or "text" not in rows[0] or "category" not in rows[0]:
        raise ValueError("BANKING77 test.csv must have text and category columns.")
    cases = []
    for label in LABELS:
        matched = [row for row in rows if row["category"] == label][:PER_LABEL]
        if len(matched) != PER_LABEL:
            raise ValueError(f"Expected {PER_LABEL} rows for {label}.")
        for row in matched:
            message = row["text"].strip()
            if not message:
                raise ValueError(f"Empty ticket text for {label}.")
            cases.append({"message": message, "expected": label})
    fingerprint = dataset_fingerprint(cases)
    if fingerprint != EXPECTED_FINGERPRINT:
        raise ValueError(
            "Selected BANKING77 slice does not match the recorded dataset fingerprint."
        )
    return cases
