# ReplayGate

## Hosting and monitoring

Build with `docker build -t demo .`. Set PUBLIC_HOST to the external hostname, terminate HTTPS at the host, and route only the web port (7860 by default). The image bundles Qwen and starts Ollama on loopback. A single worker admits two active requests plus six queued for up to eight seconds. Hosted mode caps admissions at 12 per minute per process. Use an edge rate limit for per-client quotas. Only use synthetic or public demo data.

The hourly Availability workflow probes Pages. Set the repository variable INFERENCE_URL to the HTTPS origin to also check /readyz. Failures appear in Actions. /healthz reports process availability and /readyz checks model presence. The app logs status, operation and latency without request bodies.

Run `python load_test.py PORT` against a local server without PUBLIC_HOST. With two local services sharing Ollama on a Mac, two-ticket comparisons completed 12/12 at concurrency two (p95 1749 ms) and 24/24 at eight (p95 1618 ms). Short warm runs exclude the public quota. Measure again on deployment hardware.

[Launch the browser demo](https://harshpreeetsingh.github.io/ReplayGate/)

MiniLM compares two sets of label descriptions by cosine similarity. Expected labels score predictions only. Use 2–12 labels and up to 40 messages. The Python version compares generative prompts. Both demos run inference in your browser using Transformers.js and Xenova/all-MiniLM-L6-v2. Allow roughly 35 MB for the first download from Hugging Face and jsDelivr. Inputs stay in the browser. The Docker instructions describe an optional self-hosted Qwen backend.

## Public data benchmark

On the first ten BANKING77 test examples each for card arrival, PIN changes and lost cards, Qwen 2.5 0.5B scored 22/30 on each prompt. The release gate held. This small slice does not represent all 77 intents. [PolyAI dataset](https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data) · [Recorded outputs](docs/results.json).

After setup, reproduce with

```sh
curl -fL https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv -o bank.tmp
python benchmark.py
```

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
