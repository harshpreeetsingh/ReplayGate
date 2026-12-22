const assert=require('node:assert/strict')
const calculate=require('vm').runInNewContext(require('fs').readFileSync('docs/demo.js','utf8')+'\ncalculate')
const cases=require('./docs/results.json').predictions.map(row=>row.slice(0,3).join('|')).join('\n')
assert.equal(calculate({cases}).correct.join(','),'22,22')
assert.equal(calculate({cases}).decision,'HOLD')
assert.equal(calculate({cases:'a|a|a\nb|a|b'}).decision,'PASS')
assert.throws(()=>calculate({cases:'a|b'}))

const infer=require('vm').runInNewContext(require('fs').readFileSync('docs/inference.js','utf8')+
  '\nembed=async texts=>texts.map(t=>/city|town|card/.test(t)?[1,0]:[0,1]); infer',{calculate})
;(async()=>{
  const labels='a|cash|card\nb|card|cash'
  const result=await infer({labels,cases:'a|card\nb|cash'})
  assert.equal(result.correct.join(','),'0,2')
  assert.equal(result.decision,'PASS')
  await assert.rejects(infer({labels,cases:'unknown|card'}))
})()

;(async()=>{
  const labels='a|cash|cash\nb|card|card'
  const result=await infer({labels,cases:'a|cash\na|card\nb|card',threshold:60})
  assert.equal(result.decision,'PASS')
  assert.equal(result.macro[1],.75)
  assert.equal(result.byClass[0].support,2)
  const tied=await infer({labels:'a|cash|cash\nb|cash|cash',cases:'a|cash'})
  assert.equal(tied.review[0].gap,0)
  await assert.rejects(infer({labels,cases:'a|cash',threshold:101}))
})()
