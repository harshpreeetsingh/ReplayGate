import csv, io, json, re, sqlite3, time, os
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

app = FastAPI()
from fastapi.responses import JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware
from threading import BoundedSemaphore

app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost","127.0.0.1","testserver"])
slots = BoundedSemaphore(2)

@app.middleware("http")
async def guard(request, call_next):
    if request.method != "POST":
        return await call_next(request)
    origin = request.headers.get("origin")
    if origin and origin != str(request.base_url).rstrip("/"):
        return JSONResponse({"detail":"Use the local app."},403)
    length = request.headers.get("content-length","")
    if not length.isdecimal() or len(length)>7 or int(length)>1500000:
        return JSONResponse({"detail":"Invalid or oversized request."},413)
    if not slots.acquire(blocking=False):
        return JSONResponse({"detail":"Busy. Retry shortly."},429)
    try:
        return await call_next(request)
    finally:
        slots.release()

@app.get("/")
def home():
    return FileResponse("index.html")

def ask(prompt, schema):
    try:
        r = httpx.post("http://127.0.0.1:11434/api/generate", trust_env=False, timeout=90,
            json=dict(model=os.getenv("MODEL","qwen2.5:0.5b"), prompt=prompt,
                      format=schema, stream=False, options=dict(temperature=0,num_predict=120)))
        r.raise_for_status()
        return json.loads(r.json()["response"])
    except (ValueError, KeyError, httpx.HTTPError):
        raise HTTPException(503,"Check Ollama and MODEL, then retry.")


from typing import List
from hashlib import sha256

class Case(BaseModel):
    message: str = Field(min_length=1,max_length=500)
    expected: str = Field(min_length=1,max_length=50)

class Trial(BaseModel):
    baseline: str = Field(min_length=1,max_length=800)
    candidate: str = Field(min_length=1,max_length=800)
    cases: List[Case] = Field(min_length=2,max_length=40)

def evaluate(t: Trial):
    labels = sorted({c.expected for c in t.cases})
    if len(labels)<2:
        raise HTTPException(422,"Include two or more labels.")
    schema=dict(type="object",properties={"label":dict(type="string",enum=labels)},required=["label"])
    rows=[]
    for i,c in enumerate(t.cases):
        pair=[]
        for prompt in [t.baseline,t.candidate][::(-1 if i%2 else 1)]:
            start=time.monotonic()
            answer=ask(prompt+"\nLabels "+json.dumps(labels)+"\nTicket "+json.dumps(c.message),schema)
            pair.append((answer["label"],round(1000*(time.monotonic()-start))))
        (a,ta),(b,tb)=pair[::-1] if i%2 else pair
        status=("stable" if b==c.expected else "regression") if a==c.expected else ("fixed" if b==c.expected else "miss")
        rows.append([c.message,c.expected,a,b,status,ta,tb])
    hits=[sum(r[j]==r[1] for r in rows) for j in (2,3)]
    passed=not any(r[4]=="regression" for r in rows) and hits[1]>=.9*len(rows)
    return dict(decision="PASS" if passed else "HOLD",correct=hits,total=len(rows),rows=rows,
                model=os.getenv("MODEL","qwen2.5:0.5b"),fixture=sha256(t.model_dump_json().encode()).hexdigest())

app.post("/run")(evaluate)

if __name__=="__main__":
    import sys
    result=evaluate(Trial.model_validate_json(open(sys.argv[1]).read()))
    print(json.dumps(result,indent=2))
    sys.exit(0 if result["decision"]=="PASS" else 1)
