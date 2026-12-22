"""Deterministic retrieval and tool-trace checks for paired JSON fixtures."""
import json
import sys
from statistics import mean

def score(case, side):
    run = case[side]
    expected = set(case['relevant'])
    retrieved = run['retrieved']
    cited = set(run['citations'])
    if not expected or not isinstance(retrieved,list):
        raise ValueError("Provide relevant IDs and a ranked list.")
    rank = next((i for i,doc in enumerate(retrieved,1) if doc in expected),None)
    return {
        'recall_at_3': len(set(retrieved[:3]) & expected)/len(expected),
        'reciprocal_rank': 1/rank if rank else 0,
        'citations_valid': bool(cited) and cited <= expected & set(retrieved),
        'steps_match': run['steps'] == case['expected_steps'],
        'answer_match': run['answer'].strip().casefold() == case['answer'].strip().casefold()
    }

def compare(cases):
    if not cases or len({row['id'] for row in cases}) != len(cases):
        raise ValueError("Use distinct IDs and at least one case.")
    results=[]
    for case in cases:
        a,b=(score(case,k) for k in ['baseline','candidate'])
        results.append(dict(id=case['id'],baseline=a,candidate=b,
                            regressions=[k for k in b if b[k]<a[k]]))
    summary={side:{k:mean(r[side][k] for r in results) for k in results[0][side]}
             for side in ['baseline','candidate']}
    passed=all(not r['regressions'] and all(r['candidate'].values()) for r in results)
    return dict(decision='PASS' if passed else 'HOLD',summary=summary,cases=results)

if __name__=='__main__':
    with open(sys.argv[1],encoding='utf8') as f:
        report=compare(json.load(f))
    print(json.dumps(report,indent=2))
    sys.exit(int(report['decision']=='HOLD'))
