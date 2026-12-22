"""Loopback-only live inference load smoke test."""
import httpx, time, math, sys
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
base="http://127.0.0.1:"+str(int(sys.argv[1]))
payload=dict(baseline="Classify",candidate="Classify support issue",cases=[
    dict(message="I was billed twice",expected="duplicate"),dict(message="Money came back",expected="reversal")])
client=httpx.Client(base_url=base,timeout=100,trust_env=False)
def run(_):
    start=time.monotonic()
    r=client.post("/run",json=payload)
    if r.status_code==200:
        assert len(r.json()["rows"])==2
    return r.status_code,round(1000*(time.monotonic()-start))
assert client.get("/readyz").status_code==200
assert run(0)[0]==200
for workers,total in [(2,12),(8,24)]:
    with ThreadPoolExecutor(workers) as pool:
        results=list(pool.map(run,range(total)))
    counts=Counter(k for k,_ in results)
    times=sorted(t for k,t in results if k==200)
    print(workers,dict(counts),"p95 ms",times[math.ceil(.95*len(times))-1])
    assert not set(counts)-{200,429}
    if workers==2:
        assert counts[200]==total
assert client.get("/healthz").is_success
assert client.post("/run",json=payload,headers={"Origin":"https://example.org"}).status_code==403
assert client.post("/run",json={}).status_code==422
