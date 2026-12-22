# ReplayGate

Would you ship a longer support prompt? Run two prompts against the same labeled tickets and inspect exactly which answers changed.

The included payment cases are synthetic and include Hinglish and an instruction embedded in a ticket. The default Qwen run got 4/9 correct on the baseline and 3/9 on the candidate. Two fixes hid three regressions. Results may vary. HOLD is the expected outcome for that run.

## How to reproduce

Each request supplies a labeled dataset. The local model sees the label vocabulary and ticket, never the expected answer as a separate field. Execution order alternates to spread first-call overhead. Exact matches determine fixed, stable, missed and regressed cases. Passing requires at least 90% accuracy and no new regressions. The fingerprint covers inputs, not model weights.

Use `python main.py demo.json` in CI with a running Ollama server. It prints JSON and exits 1 on HOLD. Treat execution errors as failures too. The HTTP tests mock the model to exercise both release outcomes.

## Interview exercise

Create a new fixture from anonymized support examples with consent. Keep a held-out split. Compare per-class recall and repeated-run variance. Explain why nine samples cannot establish release safety. This tool tests classification prompts only. It has no live payment access.

## Run locally

Use Python 3.9+ and start Ollama. From this directory run

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
ollama pull qwen2.5:0.5b
python test_demo.py
uvicorn main:app --port 8722
```

Open http://127.0.0.1:8722 and see /docs for the API. Single-user local demo. Keep it on loopback. Reports contain results and ticket text. Use sample data when sharing.
