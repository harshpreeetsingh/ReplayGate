# ReplayGate

ReplayGate compares two prompt or model configurations on the same labeled tickets and blocks a release when the candidate loses a previously correct answer or misses an accuracy floor.

[Live Workers demo](https://replaygate-ai.kindly-snowboard.workers.dev/) · [Browser MiniLM demo](https://harshpreeetsingh.github.io/ReplayGate/) · [Portfolio](https://harshpreeetsingh.github.io/Fieldwork/portfolio.html)

The Workers demo embeds public samples with Cloudflare BGE Small. The GitHub Pages demo runs MiniLM in the browser. The Python app sends tickets to a local Ollama model and never includes the gold label as a separate field.

![Swap two label descriptions and the candidate loses both hits](.github/demo.svg)

## What it checks

A case is `stable`, `fixed`, `miss`, or `regression`. A regression is a ticket the baseline got right and the candidate got wrong. **PASS** requires zero regressions and candidate accuracy at least the threshold (90% by default). Lowering the threshold cannot override a lost hit.

The Python report also includes:

- exact-match accuracy and a Wilson 95% interval for each side
- per-class recall and macro recall over labels that appear in the fixture
- nearest-rank p95 latency: the sample at index `ceil(0.95 n) - 1` after sorting
- token counts when Ollama returns them, plus an optional cost estimate from user-entered rates
- a ship report: which config meets the accuracy floor, optional p95 budget, and the no-regression rule

Wilson intervals describe each accuracy separately. They are not a paired significance test. Execution order alternates by case so first-call overhead is not always charged to the same side.

`python evidence.py evidence.json` scores saved retrieval traces: recall@3, reciprocal rank, citations that must be relevant and retrieved, exact step order, and a case-insensitive answer match. `python evidence.py tools.json` does the same for multi-step tool calls and also checks required arguments and that every `read` id was retrieved. These checks score recorded outcomes. They do not test factual entailment.

## Quickstart

Python 3.12 and a local Ollama server:

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
ollama pull qwen2.5:0.5b
python test_demo.py
uvicorn main:app --port 8722
```

Open http://127.0.0.1:8722. Keep the app on loopback. `POST /run` expects JSON. `python main.py demo.json` prints the same report and exits 1 on HOLD.

Hosted label-swap check, using the Workers or Pages form:

```text
card | lost card | reset password
login | reset password | lost card
```

```text
card | lost card
login | reset password
```

On the live Workers demo that input scored 2/2 then 0/2 and returned HOLD.

## BANKING77 comparisons

Both banking scripts download the pinned PolyAI `test.csv`, keep the first ten test rows for `card_arrival`, `change_pin`, and `lost_or_stolen_card`, and refuse to run if the file hash or slice fingerprint does not match the recorded fixture. [PolyAI dataset](https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data).

Prompt comparison, same 0.5B model, two prompts:

```sh
ollama pull qwen2.5:0.5b
python benchmark.py
```

The committed [results.json](results.json) records 22/30 on both prompts, with two fixes and two regressions, so the gate is HOLD.

Model comparison, same prompt `Label the ticket.`, two installed models:

```sh
ollama pull qwen2.5:0.5b
ollama pull qwen2.5-coder:7b
python compare.py
```

`compare.py` defaults to those two models, writes `comparison.json`, and prints the aggregate plus changed cases. To rescore the committed aggregate without calling a model:

```sh
python compare.py --recorded
python ship.py comparison.json
python ship.py comparison.json --budget-ms 200
```

Recorded aggregate in [comparison.json](comparison.json): Qwen 2.5 0.5B 22/30, p95 90 ms; Qwen 2.5 Coder 7B 29/30, p95 574 ms; seven fixes, zero regressions, decision PASS. Those latency numbers are from the original local run, not a new measurement in this revision. Accuracy can move with model build and hardware; p95 will move with the machine.

## Architecture

| Surface | Model | Role |
| --- | --- | --- |
| `main.py` + `index.html` | Ollama Qwen, loopback only | Prompt or model comparison, CI CLI, Docker image |
| `docs/` on GitHub Pages | MiniLM in the browser | Label-description comparison, no server inference |
| `edge/worker.js` | Workers AI BGE Small | Same form as Pages, inputs leave the browser |
| `evidence.py` | none | Offline retrieval and tool-trace checks |
| `compare.py` / `benchmark.py` | Ollama | Reproducible BANKING77 slice |

Design choices:

- Gold labels stay out of the model prompt. The schema enum is the label vocabulary only.
- Challenger model names come from `CHALLENGER_MODEL`, not from the request body.
- A lost hit always holds the release, even if net accuracy rises.
- Public mode caps cases, rate, queue depth, and wall clock. `/healthz` is process liveness; `/readyz` checks that the configured Ollama model is present.
- Browser and Worker demos use cosine nearest description, not a generative classifier. Margins below 0.05 are flagged for review. They are similarity gaps, not calibrated probabilities.

The Docker image bundles `qwen2.5:0.5b`, listens on 7860, and expects `PUBLIC_HOST` plus HTTPS termination at the host. One worker admits two active requests and six queued. Hosted mode admits 12 POSTs per minute per process. Use an edge limit for per-client quotas.

## Limitations

The 30-query slice is three intents, ten test rows each, taken in file order. It can show a regression or a latency gap on that slice. It cannot estimate BANKING77 accuracy over 77 intents, production traffic, or another prompt. The Wilson intervals are wide: the recorded 22/30 interval is about 56–86%.

Other limits:

- Exact string match, not graded or rubric scoring
- Nearest-rank p95 on 30 samples is the 29th ordered latency, close to the maximum
- Alternating order reduces but does not remove warm-up bias
- Evidence fixtures are synthetic
- The public demos are for sample text only
- `demo.json` is nine synthetic payment tickets, including Hinglish and an instruction embedded in a ticket. A previously recorded Qwen 0.5B run scored 4/9 then 3/9 with HOLD. Treat that as a fixture illustration; rerun locally for a current score

A previously recorded local load smoke, two services sharing Ollama on a Mac, completed 12/12 comparisons at concurrency 2 (p95 1749 ms) and 24/24 at concurrency 8 (p95 1618 ms). Remeasure on the deployment hardware. `python load_test.py PORT` is loopback-only and expects no `PUBLIC_HOST`.

## Example output

Workers HOLD on the swapped labels, measured against the live demo:

```json
{"correct":[2,0],"total":2,"decision":"HOLD","engine":"BGE Small"}
```

Ship report on the recorded model comparison, 90% floor, no latency budget: recommend the candidate. The 0.5B side is blocked by accuracy (22/30). With `--budget-ms 200`, neither config ships: 0.5B still misses the accuracy floor, and 7B p95 574 ms exceeds 200 ms.

`python evidence.py evidence.json` on the committed fixture returns PASS. Baseline reciprocal rank is 0.5 because the relevant document is second; the candidate ranks it first.

## Deploy and monitor

```sh
npx wrangler deploy -c edge/wrangler.jsonc
docker build -t demo .
```

The hourly Availability workflow checks the Pages title. Set repository variable `INFERENCE_URL` to also probe `/readyz`. The app logs status, operation, and latency, not request bodies.

## Community

[Discord](https://discord.gg/yzRuSd8bgT) for setup questions. Use GitHub Issues for reproducible bugs and report security concerns privately.
