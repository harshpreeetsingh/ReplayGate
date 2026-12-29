# ReplayGate

[Live AI demo](https://replaygate-ai.kindly-snowboard.workers.dev/) · [Run in your browser](https://harshpreeetsingh.github.io/ReplayGate/)

The live demo sends inputs to Cloudflare Workers AI for BGE Small inference. Use public samples only. The browser version runs MiniLM on your device.

Compare two sets of label descriptions. Inspect per-class recall and macro recall over represented classes, flag candidate near ties (cosine margin below 0.05), and adjust the accuracy floor. A lost hit always blocks release. Margins are similarity gaps, not calibrated probabilities.

![Example showing how to swap two label descriptions](.github/demo.svg)

In the live demo, replace the labels with these rows. The columns are label, baseline description and candidate description.

~~~text
card | lost card | reset password
login | reset password | lost card
~~~

Replace the test cases with these expected labels and messages.

~~~text
card | lost card
login | reset password
~~~

Run the comparison. The baseline gets both right. The candidate swaps the predictions, so the decision is **HOLD** even if you lower the accuracy threshold.

[Project banner](.github/banner.png) · [Portfolio](https://harshpreeetsingh.github.io/Fieldwork/portfolio.html)

### Compare two installed models

The local app also reports per-model p95, Wilson 95% accuracy intervals, per-class recall, token counts when available and optional cost estimates at user-entered rates. Set the same prompt on both sides to isolate model changes. Local Ollama calls need no paid API. Use the setup below, download bank.tmp as described in the benchmark section, then run

```sh
ollama pull qwen2.5-coder:7b
export CHALLENGER_MODEL=qwen2.5-coder:7b
python compare.py
uvicorn main:app --port 8722
```

In the UI expand Models and enable the second model. Hosted mode disables challengers. The report includes a dataset fingerprint independent of prompts. Keep exported ticket text private.

On the first ten BANKING77 test rows for each of three intents, using the same prompt, Qwen 2.5 0.5B scored 22/30 and Qwen 2.5 Coder 7B scored 29/30. The larger model fixed seven cases and lost none. Local p95 was 90 vs 574 ms. See [aggregate run](comparison.json). These intervals describe each accuracy separately. This small selected sample cannot establish performance on all intents.

### Check retrieval and agent traces

Run `python evidence.py evidence.json` on saved baseline and candidate traces. Exit 1 blocks a change when a metric declines, top-three recall is zero, a citation is missing or outside the relevant retrieved IDs, exact step order changes from the expected sequence, or the normalized answer mismatches. The fixture is synthetic. These checks measure recorded outcomes, not factual entailment. GitHub Actions runs the fixture and tests for invented citations and failed steps.

## Hosting and monitoring

Build with `docker build -t demo .`. Set PUBLIC_HOST to the external hostname, terminate HTTPS at the host, and route only the web port (7860 by default). The image bundles Qwen and starts Ollama on loopback. A single worker admits two active requests plus six queued for up to eight seconds. Hosted mode caps admissions at 12 per minute per process. Use an edge rate limit for per-client quotas. Only use synthetic or public demo data.

The hourly Availability workflow probes Pages. Set the repository variable INFERENCE_URL to the HTTPS origin to also check /readyz. Failures appear in Actions. /healthz reports process availability and /readyz checks model presence. The app logs status, operation and latency without request bodies.

Run `python load_test.py PORT` against a local server without PUBLIC_HOST. With two local services sharing Ollama on a Mac, two-ticket comparisons completed 12/12 at concurrency two (p95 1749 ms) and 24/24 at eight (p95 1618 ms). Short warm runs exclude the public quota. Measure again on deployment hardware.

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

Each request supplies a labeled dataset. The local model sees the label vocabulary and ticket, never the expected answer as a separate field. Execution order alternates to spread first-call overhead. Exact matches determine fixed, stable, missed and regressed cases. Passing requires no regressions and at least the configured accuracy (90% by default). The fingerprint covers inputs, not model weights.

Use `python main.py demo.json` in CI with a running Ollama server. It prints JSON and exits 1 on HOLD. Treat execution errors as failures too. The HTTP tests mock the model to exercise both release outcomes.

## Interview exercise

Create a new fixture from anonymized support examples with consent. Keep a held-out split. Compare per-class recall and repeated-run variance. Explain why nine samples cannot establish release safety. The interactive runner tests classification. The separate evidence CLI evaluates saved retrieval and tool traces. It has no live payment access.

## Run locally

Use Python 3.12 and start Ollama. From this directory run

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
ollama pull qwen2.5:0.5b
python test_demo.py
uvicorn main:app --port 8722
```

Open http://127.0.0.1:8722 and see /docs for the API. Single-user local demo. Keep it on loopback. Reports contain results and ticket text. Use sample data when sharing.

## Server inference on Cloudflare

Run `npx wrangler deploy -c edge/wrangler.jsonc` from the repository root on a Workers AI account. The Worker serves a separate server-backed demo at its root. POST JSON to /run. Use public samples only, since this sends inputs to the Worker and text to Cloudflare's BGE Small embedding model. The sample is capped at 64 KB. A per-instance request limit is best effort. The free AI quota is shared across the account. Keep the GitHub Pages version for local browser inference and use Python for Ollama.

## Community

[Join the Discord](https://discord.gg/yzRuSd8bgT) for setup help, troubleshooting and ideas. Mention **ReplayGate** in **#app-support**. Use GitHub Issues for reproducible bugs and report security concerns privately.
