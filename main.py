import asyncio
import json
import math
import os
import time
from collections import deque
from hashlib import sha256
from typing import List, Optional

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from ship import ship_report

app = FastAPI()
public = os.getenv("PUBLIC_HOST", "").strip()
app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=["localhost", "127.0.0.1", "testserver"] + ([public] if public else []),
)
recent = deque()


@app.exception_handler(RequestValidationError)
async def invalid(request, exc):
    return JSONResponse({"detail": "Check the input format and length."}, 422)


@app.get("/healthz")
def health():
    return {"status": "ok"}


@app.get("/readyz")
async def ready():
    try:
        async with httpx.AsyncClient(timeout=4, trust_env=False) as client:
            r = await client.post(
                "http://127.0.0.1:11434/api/show",
                json={"model": os.getenv("MODEL", "qwen2.5:0.5b")},
            )
            r.raise_for_status()
    except httpx.HTTPError:
        raise HTTPException(503, "Model unavailable")
    return {"status": "ready"}


@app.middleware("http")
async def observe(request, call_next):
    start = time.monotonic()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response
    finally:
        print(
            json.dumps(
                dict(
                    service="ReplayGate",
                    status=status,
                    operation="inference" if request.url.path == "/run" else "other",
                    latency_ms=round((time.monotonic() - start) * 1000),
                )
            ),
            flush=True,
        )


slots = asyncio.Semaphore(2)
pending = 0


def origin_allowed(request, origin):
    if not origin:
        return True
    allowed = {str(request.base_url).rstrip("/")}
    if public:
        allowed.update({f"https://{public}", f"http://{public}"})
    return origin.rstrip("/") in allowed


@app.middleware("http")
async def guard(request, call_next):
    global pending
    if request.method != "POST":
        return await call_next(request)
    origin = request.headers.get("origin")
    if not origin_allowed(request, origin):
        return JSONResponse({"detail": "Use the app directly."}, 403)
    if request.headers.get("content-type", "").split(";")[0] != "application/json":
        return JSONResponse({"detail": "JSON required."}, 415)
    length = request.headers.get("content-length", "")
    if not length.isdecimal() or len(length) > 7 or int(length) > 1500000:
        return JSONResponse({"detail": "Invalid or oversized request."}, 413)
    now = time.monotonic()
    while recent and recent[0] <= now - 60:
        recent.popleft()
    if (public and len(recent) >= 12) or pending >= 8:
        return JSONResponse({"detail": "Busy. Retry in a minute."}, 429, headers={"Retry-After": "60"})
    if public:
        recent.append(now)
    pending += 1
    try:
        try:
            await asyncio.wait_for(slots.acquire(), timeout=8)
        except asyncio.TimeoutError:
            return JSONResponse({"detail": "Queue full. Retry shortly."}, 429, headers={"Retry-After": "10"})
        try:
            return await call_next(request)
        finally:
            slots.release()
    finally:
        pending -= 1


@app.middleware("http")
async def response_policy(request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    if request.method == "POST":
        response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/")
def home():
    return FileResponse("index.html")


DEFAULT = os.getenv("MODEL", "qwen2.5:0.5b")
# Only the operator can enable additional models. Never accept an arbitrary URL.
ALTERNATE = "" if public else os.getenv("CHALLENGER_MODEL", "")


def challenger_model():
    if public:
        return ""
    if ALTERNATE:
        return ALTERNATE
    return os.getenv("CHALLENGER_MODEL", "").strip()


@app.get("/models")
def models():
    return {"baseline": DEFAULT, "alternate": challenger_model()}


def ask(prompt, schema, model=None):
    try:
        r = httpx.post(
            "http://127.0.0.1:11434/api/generate",
            trust_env=False,
            timeout=90,
            json=dict(
                model=model or DEFAULT,
                prompt=prompt,
                format=schema,
                stream=False,
                options=dict(temperature=0, num_predict=120),
            ),
        )
        r.raise_for_status()
        payload = r.json()
        result = json.loads(payload["response"])
        if not isinstance(result, dict) or any(
            result.get(k) not in v["enum"] for k, v in schema["properties"].items()
        ):
            raise HTTPException(502, "Unexpected model response.")
        result["_tokens"] = [payload.get("prompt_eval_count"), payload.get("eval_count")]
        return result
    except HTTPException:
        raise
    except (ValueError, TypeError, KeyError, httpx.HTTPError):
        raise HTTPException(503, "Check Ollama and MODEL, then retry.")


class Case(BaseModel, extra="forbid"):
    message: str = Field(min_length=1, max_length=500)
    expected: str = Field(min_length=1, max_length=50)


class Trial(BaseModel, extra="forbid"):
    compare_models: bool = False
    threshold: float = Field(default=0.90, ge=0, le=1)
    input_rate: float = Field(default=0, ge=0, le=100000)
    output_rate: float = Field(default=0, ge=0, le=100000)
    latency_budget_ms: Optional[int] = Field(default=None, ge=1, le=600000)
    baseline: str = Field(min_length=1, max_length=800)
    candidate: str = Field(min_length=1, max_length=800)
    cases: List[Case] = Field(min_length=2, max_length=40)


def percentile_nearest_rank(values, percentile):
    ordered = sorted(values)
    if not ordered:
        raise ValueError("Need at least one latency sample.")
    rank = math.ceil(percentile * len(ordered))
    return ordered[rank - 1]


def evaluate(t: Trial):
    if public and len(t.cases) > 10:
        raise HTTPException(422, "Public demo supports ten cases per comparison.")
    alternate = challenger_model()
    if t.compare_models and not alternate:
        raise HTTPException(422, "Set CHALLENGER_MODEL locally before comparing models.")
    if not t.baseline.strip() or not t.candidate.strip():
        raise HTTPException(422, "Empty prompt.")
    if any(not c.message.strip() or not c.expected.strip() for c in t.cases):
        raise HTTPException(422, "Empty message or label.")
    tokens = [[], []]
    deadline = time.monotonic() + 55
    labels = sorted({c.expected for c in t.cases})
    if len(labels) < 2:
        raise HTTPException(422, "Include two or more labels.")
    schema = dict(type="object", properties={"label": dict(type="string", enum=labels)}, required=["label"])
    rows = []
    for i, c in enumerate(t.cases):
        pair = []
        for side in ([1, 0] if i % 2 else [0, 1]):
            prompt = [t.baseline, t.candidate][side]
            start = time.monotonic()
            if start > deadline and public:
                raise HTTPException(504, "Try fewer cases.")
            args = (prompt + "\nLabels " + json.dumps(labels) + "\nTicket " + json.dumps(c.message), schema)
            answer = ask(*args, model=alternate) if side and t.compare_models else ask(*args)
            tokens[side].append(answer.get("_tokens", [None, None]))
            pair.append((answer["label"], round(1000 * (time.monotonic() - start))))
        (a, ta), (b, tb) = pair[::-1] if i % 2 else pair
        status = ("stable" if b == c.expected else "regression") if a == c.expected else ("fixed" if b == c.expected else "miss")
        rows.append([c.message, c.expected, a, b, status, ta, tb])
    hits = [sum(r[j] == r[1] for r in rows) for j in (2, 3)]
    passed = not any(r[4] == "regression" for r in rows) and hits[1] >= t.threshold * len(rows)
    metrics = {}
    for name, col in [("baseline", 2), ("candidate", 3)]:
        times = [row[col + 3] for row in rows]
        recall = {}
        for label in labels:
            subset = [row for row in rows if row[1] == label]
            recall[label] = sum(row[col] == label for row in subset) / len(subset)
        metrics[name] = dict(
            recall=recall,
            macro_recall=sum(recall.values()) / len(labels),
            p95_ms=percentile_nearest_rank(times, 0.95),
        )
        # Wilson score interval for each marginal accuracy, not a paired significance test.
        n = len(rows)
        z = 1.959964
        rate = hits[col - 2] / n
        center = (rate + z * z / (2 * n)) / (1 + z * z / n)
        radius = z * math.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        samples = tokens[col - 2]
        usage = None
        if all(isinstance(v, int) for pair in samples for v in pair):
            reads, writes = map(sum, zip(*samples))
            usage = dict(
                input=reads,
                output=writes,
                estimated_cost=(reads * t.input_rate + writes * t.output_rate) / 1e6
                if t.input_rate or t.output_rate
                else None,
            )
        metrics[name].update(
            accuracy=rate,
            interval95=[max(0, center - radius), min(1, center + radius)],
            tokens=usage,
            model=alternate if col == 3 and t.compare_models else DEFAULT,
        )
    report = dict(
        threshold=t.threshold,
        latency_budget_ms=t.latency_budget_ms,
        dataset=sha256(json.dumps([c.model_dump() for c in t.cases], sort_keys=True).encode()).hexdigest(),
        regressions=sum(r[4] == "regression" for r in rows),
        fixes=sum(r[4] == "fixed" for r in rows),
        metrics=metrics,
        decision="PASS" if passed else "HOLD",
        correct=hits,
        total=len(rows),
        rows=rows,
        model=os.getenv("MODEL", "qwen2.5:0.5b"),
        fixture=sha256(t.model_dump_json().encode()).hexdigest(),
    )
    report["ship"] = ship_report(report, t.latency_budget_ms)
    return report


app.post("/run")(evaluate)

if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("Usage: python main.py FIXTURE.json", file=sys.stderr)
        sys.exit(2)
    try:
        result = evaluate(Trial.model_validate_json(open(sys.argv[1], encoding="utf8").read()))
    except HTTPException as exc:
        print(exc.detail, file=sys.stderr)
        sys.exit(2)
    except (OSError, ValueError) as exc:
        print(exc, file=sys.stderr)
        sys.exit(2)
    print(json.dumps(result, indent=2))
    sys.exit(0 if result["decision"] == "PASS" else 1)
