from main import *
from fastapi.testclient import TestClient
from unittest.mock import patch
import json
from pathlib import Path

trial=Trial.model_validate_json(open("demo.json").read())
gold=[c.expected for c in trial.cases]
for fail in (False,True):
    outputs=[{"label":v} for v in gold for _ in range(2)]
    if fail:
        outputs[1]["label"]="pending"
    with patch("main.ask",side_effect=outputs):
        result=TestClient(app).post("/run",json=trial.model_dump()).json()
        assert result["decision"]==("HOLD" if fail else "PASS")
        assert result["correct"]==[9,8 if fail else 9]

        assert 0<=result['metrics']['candidate']['macro_recall']<=1
        assert result['metrics']['baseline']['macro_recall']==1
        assert result['metrics']['candidate']['p95_ms']>=0
        assert result["ship"]["recommendation"]==("baseline" if fail else "candidate")

import main
client=TestClient(app)
body=trial.model_dump()
assert client.post('/run',json={**body,'threshold':1.1}).status_code==422
with patch.object(main,'ALTERNATE',''):
    assert client.post('/run',json={**body,'compare_models':True}).status_code==422
with patch.object(main,'ALTERNATE','test-model'):
    with patch('main.ask',return_value={'label':gold[0],'_tokens':[12,3]}) as llm:
        result=client.post('/run',json={**body,'compare_models':True,'input_rate':1,'output_rate':2}).json()
        cand=result['metrics']['candidate']
        assert cand['model']=='test-model' and cand['tokens']['input']==108
        assert cand['tokens']['estimated_cost']==162/1e6
        assert cand['interval95'][0] <= cand['accuracy'] <= cand['interval95'][1]
        assert sum(call.kwargs.get('model')=='test-model' for call in llm.call_args_list)==9
        assert result['decision']=='HOLD'

from evidence import compare
with open("evidence.json") as f:
    sample=json.load(f)
assert compare(sample)['decision']=='PASS'
for field,bad in [('citations',['invented']),('retrieved',[]),('steps',['answer']),('answer','90 days')]:
    attempt={**sample[0],'candidate':{**sample[0]['candidate'],field:bad}}
    assert compare([attempt])['decision']=='HOLD'

unexpected=client.post('/run',json={**body,'unexpected':True})
assert unexpected.status_code==422
assert unexpected.headers['cache-control']=='no-store'
assert client.get('/').headers['x-content-type-options']=='nosniff'

from banking import dataset_fingerprint, EXPECTED_FINGERPRINT
from ship import ship_report

cases=json.loads(Path("fixtures/banking30.json").read_text())
recorded=json.loads(Path("comparison.json").read_text())
assert dataset_fingerprint(cases)==recorded["dataset"]==EXPECTED_FINGERPRINT
assert recorded["correct"]==[22,29]
assert recorded["metrics"]["baseline"]["p95_ms"]==90
assert recorded["metrics"]["candidate"]["p95_ms"]==574

ship=ship_report(recorded)
assert ship["recommendation"]=="candidate"
assert ship["configs"][0]["blocked_by"]==["accuracy"]
budgeted=ship_report(recorded,200)
assert budgeted["recommendation"] is None
assert "latency" in budgeted["configs"][1]["blocked_by"]

with open("tools.json") as f:
    tools=json.load(f)
assert compare(tools)["decision"]=="PASS"
broken={**tools[0],"candidate":{**tools[0]["candidate"],"steps":[
    {"tool":"search","args":{}},
    {"tool":"read","args":{"id":"returns-v2"}},
    {"tool":"answer","args":{}},
]}}
assert compare([broken])["decision"]=="HOLD"
ungrounded={**tools[0],"candidate":{**tools[0]["candidate"],"steps":[
    {"tool":"search","args":{"query":"refund window"}},
    {"tool":"read","args":{"id":"faq"}},
    {"tool":"answer","args":{}},
]}}
assert compare([ungrounded])["decision"]=="HOLD"

try:
    compare([{"id":"missing"}])
    raise AssertionError("malformed evidence should fail")
except ValueError:
    pass

assert client.post("/run",json={**body,"baseline":"   "}).status_code==422
assert client.post("/run",json={**body,"latency_budget_ms":0}).status_code==422

gold_outputs=[{"label":v} for v in gold for _ in range(2)]
with patch("main.ask",side_effect=gold_outputs):
    slow=client.post("/run",json={**body,"latency_budget_ms":1}).json()
    assert slow["decision"]=="PASS"
    assert slow["ship"]["latency_budget_ms"]==1
    if slow["metrics"]["candidate"]["p95_ms"]>1:
        assert slow["ship"]["recommendation"]!="candidate"

predictions=json.loads(Path("results.json").read_text())["predictions"]
assert sum(row[0]==row[1] for row in predictions)==22
assert sum(row[0]==row[2] for row in predictions)==22
assert sum(row[3]=="regression" for row in predictions)==2
