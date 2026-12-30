"use strict";
// Browser-only processing. Existing trial rows are never reallocated.
const CuePlan=(()=>{
 const sum=a=>a.reduce((x,y)=>x+y,0),vec=n=>Array(n).fill(0);
 const fail=t=>{throw Error(t)};
 function parse(text){
  const rows=text.trim().replace(/^\uFEFF/,"").split(/\r?\n/).map(t=>t.split(",").map(x=>x.trim()));
  const head=rows.shift(),tag=head[2]?.[0],cols=head.length-2;
  if(head[0]!=="person"||head[1]!=="fold"||!["q","t"].includes(tag)||cols<1||
    head.slice(2).some((x,i)=>x!==tag+i))fail("表头应为 person,fold,q0,q1,… 或 person,fold,t0,t1,…，下标从 0 起连续。");
  if(rows.length<2||rows.length>128||cols>512)fail("浏览器支持 2 至 128 人，最多 512 个位置。更大设计请使用 Python。");
  const seen=new Set(),groups=new Map(),people=[],raw=[];
  for(const [i,a]of rows.entries()){
   if(a.length!==head.length||a.some(z=>!/^(0|[1-9]\d*)$/.test(z)||+z>1e9))fail("第 "+(i+2)+" 行有空项、非整数或列数不符。");
   const [p,f,...u]=a.map(Number);
   if(seen.has(p))fail("每人只占一行，所有记录使用同一折。");
   seen.add(p);people.push([p,f]);raw.push(u);
   if(!groups.has(f))groups.set(f,[]);
   groups.get(f).push(i)
  }
  if(groups.size<2)fail("请预先指定至少两折。");
  const n=raw.length,k=tag==="q"?cols:1+Math.max(...raw.map(a=>Math.max(...a)));
  if(k<1||k>128||n+k>192)fail("目标编号从 0 开始，浏览器最多允许 128 类且人数与类别数之和不超过 192。");
  const hist=x=>{const d=vec(k);for(const b of x)d[b]++;return d};
  const d=tag==="q"?raw:raw.map(hist),L=sum(d[0]);
  if(!L||L>512||d.some(r=>sum(r)!==L))fail("每人任务总数必须相同，为 1 至 512 个。");
  return {tag,n,k,L,raw,d,people,groups:[...groups.values()]}
 }
 function profile(q,groups){
  const {n,L,k,d}=q;
  const log=x=>x>0?x*Math.log2(x):0;
  let v=0,cost=0;
  for(let j=0;j<k;j++){
   let pm=[1],base=0,count=0;
   for(const g of groups){
    const a=sum(g.map(i=>d[i][j])),r=a%L,p=r/L;
    v+=r*(L-r);count+=a;base+=Math.floor(a/L);
    if(r){
     const t=vec(pm.length+1);
     for(let i=0;i<pm.length;i++){t[i]+=pm[i]*(1-p);t[i+1]+=pm[i]*p}
     pm=t
    }
   }
   cost+=sum(pm.map((p,i)=>p*log(base+i)))-log(count/L)
  }
  return [v/L**2,Math.max(0,cost/n)]
 }
 function forecast(q){
  if(q.tag!=="q")fail("请提供未来任务的数量表。");
  const {groups,n}=q,idx=Array.from({length:n},(_,i)=>i);
  const [G,gb]=profile(q,[idx]),[H,hb]=profile(q,groups),[U,ub]=profile(q,idx.map(i=>[i]));
  const M=Math.max(...groups.map(a=>a.length)),a=H>G?(H-G)/M/((groups.length-2)*G+H):0;
  return {global_v:G,protected_v:H,independent_v:U,global_bits:gb,protected_bits:hb,independent_bits:ub,
          gap:H-G,global_slope:a,global_brier_bound:a*(H-G)/n}
 }
 function shuffle(v,rng){
  for(let j=v.length;j>1;j--){
   const s=Math.floor(4294967296/j)*j;let h;
   do{h=rng()}while(h>=s);
   const k=h%j;
   [v[j-1],v[k]]=[v[k],v[j-1]]
  }
 }
 function balance(d,L,k,rng){
  const n=d.length,items=[],used=[],edges=d.map(()=>new Map());
  const add=(i,j,w)=>{edges[i].set(j,(edges[i].get(j)||0)+w);used[j]+=w};
  for(let a=0;a<k;a++)for(let i=0;i<n;i++){
   let h=d[i][a];
   while(h){
    if(!items.length||items.at(-1)!==a||used.at(-1)===L){items.push(a);used.push(0)}
    const j=items.length-1,w=Math.min(h,L-used[j]);
    add(i,j,w);h-=w
   }
  }
  const N=items.length;
  while(edges.length<N){
   let need=L;edges.push(new Map());
   for(let j=0;j<N&&need;j++)if(used[j]<L){
    const w=Math.min(L-used[j],need);add(edges.length-1,j,w);need-=w
   }
   if(need)fail("补齐分配表失败。")
  }
  const y=d.map(()=>vec(L)),slots=vec(L).map((_,i)=>i);
  shuffle(slots,rng);
  for(const t of slots){
   const owner=vec(N).map(()=>-1);
   function match(i,seen){
    for(const j of edges[i].keys()){
     if(seen[j])continue;
     seen[j]=1;
     if(owner[j]<0||match(owner[j],seen)){owner[j]=i;return true}
    }
    return false
   }
   for(let i=0;i<N;i++)if(!match(i,vec(N)))fail("目标匹配未完成。");
   owner.forEach((i,j)=>{
    const w=edges[i].get(j);
    if(!(w>0))fail("分配表校验失败。");
    if(w===1)edges[i].delete(j);else edges[i].set(j,w-1);
    if(i<n)y[i][t]=items[j]
   })
  }
  const counts=Array.from({length:k},()=>vec(L));
  y.forEach((r,i)=>{
   const a=vec(k);r.forEach((v,t)=>{a[v]++;counts[v][t]++});
   if(a.some((v,j)=>v!==d[i][j]))fail("个人次数核验失败。")
  });
  if(counts.some(a=>Math.max(...a)-Math.min(...a)>1))fail("折内均衡核验失败。");
  return y
 }
 function generate(q){
  if(q.tag!=="q")fail("已采集记录只能审计。不能修改提示顺序。");
  const {groups,d,k,L,people}=q,rows=vec(d.length),pool=new Uint32Array(256);
  let remaining=0;
  function rng(){
   if(!remaining){globalThis.crypto.getRandomValues(pool);remaining=pool.length}
   return pool[--remaining]
  }
  for(const group of groups){
   const y=balance(group.map(i=>d[i]),L,k,rng);
   group.forEach((i,j)=>rows[i]=[...people[i],...y[j]].join(","))
  }
  return ["person,fold,"+vec(L).map((_,i)=>"t"+i).join(","),...rows].join("\n")+"\n"
 }
 function project(a){
  let active=a.map(()=>true);
  for(;;){
   const x=a.filter((_,j)=>active[j]);
   const level=(sum(x)-1)/x.length;
   if(x.every(v=>v>level))return a.map(v=>Math.max(v-level,0));
   active=a.map(v=>v>level)
  }
 }
 function observed(q){
  if(q.tag!=="t")fail("请提供已观察到的位置表。");
  const {n,L,k,groups,raw,d}=q,out={};
  for(const group of groups){
   const train=raw.map((_,i)=>i).filter(i=>!group.includes(i));
   const p=vec(k).map((_,j)=>sum(train.map(i=>d[i][j]))/(train.length*L));
   for(let t=0;t<L;t++){
    const a=vec(k);
    train.forEach(i=>a[raw[i][t]]++);
    const b=a.map(v=>v/train.length);
    const r=project(p.map((v,j)=>2*v-b[j]));
    for(const [name,v]of Object.entries({prior:p,peer:b,reflected:r})){
     const best=Math.max(...v),ties=v.filter(x=>x>=best-1e-12).length;
     const base=1+sum(v.map(x=>x*x)),h=name+"_credit",f=name+"_brier";
     for(const i of group){
      const x=v[raw[i][t]];
      out[h]=(out[h]||0)+(x>=best-1e-12?1/ties:0);
      out[f]=(out[f]||0)+base-2*x
     }
    }
   }
  }
  for(const key of Object.keys(out))out[key]/=n*L;
  return out
 }
 return {parse,forecast,generate,observed}
})();
if(typeof module!=="undefined"&&module.exports)module.exports=CuePlan;
