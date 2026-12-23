import html from '../docs/index.html'
const model='@cf/baai/bge-small-en-v1.5'
const headers={'cache-control':'no-store','x-content-type-options':'nosniff','referrer-policy':'no-referrer'}
const page=html.replace('<script src="inference.js"></script><script src="demo.js"></script>',`<script>
async function infer(input) {
 const response=await fetch('/run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(input)})
 const result=await response.json()
 if(!response.ok)throw Error(result.error || 'Please retry later.')
 return result
}
</script>`).replace('Running MiniLM · first download ~35 MB…','Running server AI…')
.replace('MiniLM matches words to columns locally.', 'BGE matches words to columns on the server.')
.replaceAll('MiniLM','BGE Small').replace('<form id=panel>','<form id=panel><p>Cloud inference · Use public samples only. Inputs are sent to Cloudflare. Maximum 64 KB.</p>')
const buckets=new Map()
export default {async fetch(req,env){
 const path=new URL(req.url).pathname
 const reply=(obj,status=200)=>Response.json(obj,{status,headers})
 if(req.method==='GET'&&path==='/')return new Response(page,{headers:{...headers,'content-type':'text/html; charset=utf-8'}})
 if(req.method==='GET'&&path==='/healthz')return reply({model})
 if(req.method!=='POST'||path!=='/run')return reply({error:'Not found'},404)
 if(req.headers.get('content-type')?.split(';')[0]!=='application/json')return reply({error:'Expected JSON'},415)
 if(!req.body||Number(req.headers.get('content-length'))>65536)return reply({error:'Limit 64 KB'},413)
 const minute=Math.floor(Date.now()/60000)
 const ip=req.headers.get('cf-connecting-ip')||'local'
 if(buckets.size>3000)buckets.clear()
 const prev=buckets.get(ip)
 const count=prev?.minute===minute?prev.count+1:1
 buckets.set(ip,{minute,count})
 if(count>12)return reply({error:'Try again in a minute.'},429)
 async function embed(texts){
  const result=await env.AI.run(model,{text:texts})
  if(result.data.length!==texts.length)throw Error('Inference incomplete')
  return result.data.map(v=>{const n=Math.hypot(...v);return v.map(x=>x/n)})
 }
 try{
  const reader=req.body.getReader(), decoder=new TextDecoder()
  let body='',size=0
  while(true){
   const {value,done}=await reader.read()
   if(done)break
   size+=value.length
   if(size>65536)return reply({error:'Limit 64 KB'},413)
   body+=decoder.decode(value,{stream:true})
  }
  const input=JSON.parse(body+decoder.decode())
  const allowed=["labels", "cases", "threshold"]
  if(!input||!allowed.slice(0,2).every(k=>typeof input[k]==='string')||Object.keys(input).some(k=>!allowed.includes(k)||typeof input[k]!=='string'&&!(k==='threshold'&&typeof input[k]==='number')))return reply({error:'Check input fields'},400)
  const result=await infer(input)
  return reply({...result,provider:model})
 }catch(e){
  return reply({error:'Unable to run. Check the input and try again.'},422)
 }
function calculate({cases}){
  const entries=cases.trim().split('\n')
  if(entries.length>500 || cases.length>50000) throw Error('Limit the comparison to 500 short rows.')
  const correct=[0,0]
  let regressions=0, fixes=0
  const rows=entries.map((line,index)=>{
    const parts=line.split('|').map(v=>v.trim())
    if(parts.length!==3 || parts.includes('')) throw Error('Check row '+(index+1))
    const [gold,a,b]=parts
    correct[0]+=Number(a===gold)
    correct[1]+=Number(b===gold)
    if(a===gold && b!==gold)regressions++
    if(a!==gold && b===gold)fixes++
    return [index+1,gold,a,b,a===gold?(b===gold?'stable':'regression'):(b===gold?'fixed':'miss')]
  })
  return {rows,correct,total:rows.length,decision:regressions===0 && correct[1]>=.9*rows.length?'PASS':'HOLD',
    model:regressions+' regressions',fixture:fixes+' fixes · 90% required and no regressions'}
}

async function infer({labels,cases,threshold=90}){
  function parse(text,n){
    const rows=text.trim().split('\n').map(line=>line.split('|').map(x=>x.trim()))
    if(rows.some(r=>r.length!==n||r.some(x=>!x||x.length>200)))throw Error('Check separators and keep each field under 201 characters.')
    return rows
  }
  const defs=parse(labels,3),tickets=parse(cases,2)
  const names=defs.map(r=>r[0])
  if(defs.length<2||defs.length>12||new Set(names).size!==names.length||tickets.length>40||tickets.some(([gold])=>!names.includes(gold)))
    throw Error('Use 2–12 unique labels and up to 40 tickets with matching expected labels.')
  const vectors=await embed([...defs.map(r=>r[1]),...defs.map(r=>r[2]),...tickets.map(r=>r[1])])
  const n=defs.length
  const margins=[]
  const predictions=tickets.map(([gold],i)=>{
    const predict=start=>{
      const scores=names.map((name,j)=>({name,score:vectors[2*n+i].reduce((s,v,k)=>s+v*vectors[start+j][k],0)})).sort((a,b)=>b.score-a.score)
      if(start)margins.push(scores[0].score-scores[1].score)
      return scores[0].name
    }
    return [gold,predict(0),predict(n)].join('|')
  })
  const result=calculate({cases:predictions.join('\n')})
  const byClass=names.map(name=>{
    const rows=result.rows.filter(row=>row[1]===name)
    return {name,support:rows.length,recall:[2,3].map(k=>rows.length?rows.filter(row=>row[k]===name).length/rows.length:null)}
  })
  const observed=byClass.filter(item=>item.support)
  const macro=[0,1].map(i=>observed.reduce((s,item)=>s+item.recall[i],0)/observed.length)
  const regressions=result.rows.filter(row=>row[4]==='regression').length
  const review=margins.map((gap,i)=>({case:i+1,gap})).filter(item=>item.gap<.05)
  if(!Number.isFinite(+threshold)||threshold<0||threshold>100)throw Error('Use a threshold from 0 to 100.')
  const decision=!regressions&&result.correct[1]*100>=threshold*result.total?'PASS':'HOLD'
  return {...result,engine:'BGE Small',decision,threshold:+threshold,byClass,macro,review,margins,
    fixture:result.fixture.replace('90%',threshold+'%')}
}

}}
