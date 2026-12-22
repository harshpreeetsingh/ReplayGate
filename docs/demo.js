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
