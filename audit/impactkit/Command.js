/* Command-level comparison under stated metadata access. No EEG inputs. */
"use strict";
const CommandAudit=(()=>{
const header="person,phase,position,target,first,eeg";
const names=["uniform","first","phase","position"];
const ok=(condition,message)=>{if(!condition)throw Error(message)};
function id(v){
  ok(/^(?:0|[1-9]\d*)$/.test(v)&&Number(v)<=1e12,"编号需为非负整数，不带前导零。");
  return Number(v)
}
function read(text,K){
  ok(Number.isInteger(K)&&K>=2&&K<=256,"候选总数应在 2 到 256 之间。");
  ok(typeof text==="string"&&text.length<=8000000,"单次指令表需小于 8 MB。");
  const lines=text.replace(/^\uFEFF/,"").trim().split(/\r?\n/);
  ok(lines.shift().split(",").map(q=>q.trim()).join(",")===header,"指令表首行应当使用示例中的六个列名。");
  ok(lines.length>=3&&lines.length<=20000,"指令表需要 3 到 20,000 行。");
  const keys=new Set();
  const a=lines.map((s,i)=>{
    const t=s.split(",").map(q=>q.trim());
    ok(t.length===6,"第 "+(i+2)+" 行须为六列。");
    const [u,h,j,y]=t.slice(0,4).map(id),f=t[4].split(/\s+/).map(id);
    ok(y<K&&f.every(k=>k<K)&&new Set(f).size===f.length,"第 "+(i+2)+" 行候选越界或重复。");
    const key=u+":"+h+":"+j;
    ok(!keys.has(key),"同一人、阶段及顺序的组合出现多次。");keys.add(key);
    const e=t[5]===""?null:Number(t[5]);
    ok(e===null||(/^(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(t[5])&&Number.isFinite(e)&&e>=0&&e<=1),"脑电得分须在 0 至 1 之间。");
    return {u,h,j,y,f,e}
  });
  ok(a.every(r=>(r.e===null)===(a[0].e===null)),"脑电得分必须整列填写或整列留空。");
  return a
}
function summary(rows,K){
  const table=new Map();
  for(const r of rows){
    for(const k of ["*",r.h,r.h+":"+r.j]){
      if(!table.has(k))table.set(k,new Int32Array(K));
      table.get(k)[r.y]++
    }
  }
  for(const [k,x]of table){
    const max=Math.max(...x),n=x.filter(p=>p===max).length;
    table.set(k,Array.from(x,p=>p===max?1/n:0))
  }
  return table
}
function credit(r,table,K){
  const h=table.get(r.h)||table.get("*");
  const p=table.get(r.h+":"+r.j);
  return [1/K,r.f.includes(r.y)?1/r.f.length:0,h[r.y],(p||h)[r.y],p?1:0]
}
function people(rows,fn){
  const sums=new Map(),count=new Map();
  for(const r of rows){
    const c=fn(r);
    if(!sums.has(r.u))sums.set(r.u,Array(c.length).fill(0));
    const x=sums.get(r.u);
    for(let i=0;i<x.length;i++)x[i]+=c[i];
    count.set(r.u,(count.get(r.u)||0)+1)
  }
  const out=Array.from(sums.values())[0].map(()=>0);
  for(const [u,x]of sums)for(let j=0;j<x.length;j++)out[j]+=x[j]/count.get(u)/sums.size;
  return out
}
function evaluate(text,K,reverse=false){
  const rows=read(text,K),ids=[...new Set(rows.map(r=>r.u))].sort((a,b)=>a-b);
  ok(ids.length>=3&&ids.length<=300,"至少需要 3 人，每次至多 300 人。");
  const ref=new Set(ids.filter((v,i)=>i%2===Number(reverse)));
  ok(ref.size>=2,"参考组至少需要两人。");
  const base=rows.filter(r=>ref.has(r.u)),test=rows.filter(r=>!ref.has(r.u));
  const train=[0,0,0,0];
  for(const u of ref){
    const table=summary(base.filter(r=>r.u!==u),K);
    const a=people(base.filter(r=>r.u===u),r=>credit(r,table,K));
    train.forEach((v,j)=>train[j]+=a[j]/ref.size)
  }
  const choice=train.findIndex(v=>v>=Math.max(...train)-1e-12);
  const table=summary(base,K);
  const stats=people(test,r=>{
    const c=credit(r,table,K),x=c[choice];
    if(r.e===null)return c;
    return [...c,r.e,r.e-x,Math.max(0,r.e-x),Math.max(0,x-r.e)]
  });
  return {reference:ref.size,n:ids.length-ref.size,commands:test.length,rule:names[choice],
    uniform:stats[0],first:stats[1],phase:stats[2],position:stats[3],coverage:stats[4],
    selected:stats[choice],room:1-stats[choice],correct:test.filter(r=>credit(r,table,K)[choice]===1).length,
    eeg:stats[5]??null,gain:stats[6]??null,help:stats[7]??null,loss:stats[8]??null,train}
}
return Object.freeze({header,names,read,evaluate})
})();
if(typeof module!=="undefined"&&module.exports)module.exports=CommandAudit;
