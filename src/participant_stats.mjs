// Participant inference. Exact two-sided sign, t by the t density under
// x=sqrt(df)*cot(theta). Report percentile intervals before adjustment.
function choose(n,k) {
  let h=1
  for(let i=1;i<=k;i++)h=h*(n+1-i)/i
  return h
}
function signP(n,s) {
  let u=0
  for(let i=0;i<=Math.min(s,n-s);i++)u+=choose(n,i)
  return Math.min(1,2*u*2**(-n))
}
function tP(t,df) {
  function integrate(z) {
    const m=2048
    if(df===1)return z
    let u=Math.sin(z)**(df-1)
    for(let i=1;i<m;i++)u+=(i%2?4:2)*Math.sin(z*(i/m))**(df-1)
    return z*u/(m*3)
  }
  return integrate(Math.atan2(Math.sqrt(df),Math.abs(t)))/integrate(Math.PI/2)
}
function generator(seed){
  let u=seed>>>0
  return ()=>{
    u=(u+0x6d2b79f5)>>>0
    let v=u
    v=Math.imul(v^v>>>15,v|1)
    v^=v+Math.imul(v^v>>>7,v|61)
    return ((v^v>>>14)>>>0)/4294967296
  }
}
function quantile(sorted,v){
  const i=(sorted.length-1)*v, k=Math.floor(i)
  return sorted[k]+(i-k)*((sorted[k+1]??sorted[k])-sorted[k])
}
function stats(values,seed=278) {
  if(values.length<2||!values.every(Number.isFinite))throw Error('invalid sample')
  const n=values.length, est=values.reduce((a,b)=>a+b)/n
  const pos=values.filter(a=>a>0).length,neg=values.filter(a=>a<0).length
  const s=Math.sqrt(values.reduce((a,b)=>a+(b-est)**2,0)/(n-1))
  const rng=generator(seed),sample=[]
  for(let i=0;i<20000;i++){
    let y=0
    for(let j=0;j<n;j++)y+=values[Math.floor(rng()*n)]
    sample.push(y/n)
  }
  sample.sort((a,b)=>a-b)
  const p=s>0?tP(est*Math.sqrt(n)/s,n-1):1
  return {n,estimate:est,lo:quantile(sample,.025),hi:quantile(sample,.975),
          sd:s,positive:pos,negative:neg,ties:n-pos-neg,p,sign_p:signP(pos+neg,pos)}
}
function holm(rows,keys=['p','sign_p']) {
  for(let name of keys){
    let last=0
    const ordered=[...rows].sort((a,b)=>a[name]-b[name])
    for(let i=0;i<ordered.length;i++){
      const row=ordered[i]
      last=Math.max(last,Math.min(1,row[name]*(ordered.length-i)))
      row['holm_'+name]=last
    }
  }
  return rows
}

export {choose,signP,tP,generator,quantile,stats,holm}
