let encoder
async function embed(texts){
  if(!encoder){
    const {pipeline,env}=await import('https://cdn.jsdelivr.net/npm/@xenova/transformers@2.17.2/dist/transformers.min.js')
    env.allowLocalModels=false
    env.backends.onnx.wasm.numThreads=1
    encoder=await pipeline('feature-extraction','Xenova/all-MiniLM-L6-v2')
  }
  const vectors=[]
  for(let i=0;i<texts.length;i+=8){
    const batch=await encoder(texts.slice(i,i+8),{pooling:'mean',normalize:true})
    vectors.push(...batch.tolist())
  }
  return vectors
}
function nearest(query,choices){
  const scores=choices.map(v=>v.reduce((s,x,i)=>s+x*query[i],0))
  return scores.indexOf(Math.max(...scores))
}
async function infer({labels,cases}){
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
  const predictions=tickets.map(([gold],i)=>{
    const predict=start=>names[nearest(vectors[2*n+i],vectors.slice(start,start+n))]
    return [gold,predict(0),predict(n)].join('|')
  })
  return {...calculate({cases:predictions.join('\n')}),engine:'MiniLM'}
}
