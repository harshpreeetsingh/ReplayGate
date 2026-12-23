from main import *
from fastapi.testclient import TestClient
from unittest.mock import patch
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
