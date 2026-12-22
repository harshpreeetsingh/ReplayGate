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
