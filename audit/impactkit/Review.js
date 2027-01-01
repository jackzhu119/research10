"use strict";
const EvaluatePair=(()=>{
function compare(first,second,n,k,width){
  const rows=SplitAudit.read(first,n,k,width),other=SplitAudit.read(second,n,k,width);
  const keys=SplitAudit.header.split(",").filter(s=>s!=="score");
  if(rows.length!==other.length||rows.some((r,i)=>keys.some(x=>r[x]!==other[i][x])))
    throw Error("两个模型的行数、标签、分折、时间或位置不同。请先按同一批事件的相同顺序对齐。");
  if(rows[0].score===null||other[0].score===null)throw Error("两组模型都需要填写全部分数。");
  const a=SplitAudit.measure(rows,n,k,width),b=SplitAudit.measure(other,n,k,width),out={};
  for(const key of ["eeg","omit","matched","estimate"]){
    const p=a[key],q=b[key],win=p===null||q===null?null:Math.abs(p-q)<=1e-12?.5:q>p?1:0;
    out[key]={first:p,second:q,weight:win}
  }
  return out
}
return compare
})();
const SiteAudit=(()=>{
const header="site1,site2,auc";
function parse(text){
  if(typeof text!=="string"||text.length>2000000)throw Error("电极表过大。");
  const lines=text.replace(/^\uFEFF/,"").trim().split(/\r?\n/);
  if(lines.shift().split(",").map(v=>v.trim()).join(",")!==header)throw Error("电极表需要 site1,site2,auc 三列。");
  const sites=new Set(),score=new Map(),arr=[];
  const id=(x,y)=>[x,y].sort().join("/");
  for(const line of lines){
    const a=line.split(",").map(v=>v.trim()),[x,y,t]=a;
    if(a.length!==3||![x,y].every(v=>/^[a-zA-Z0-9][a-zA-Z0-9._-]{0,23}$/.test(v))||x===y)throw Error("需要两个不同的电极名，请使用英文字母或数字开头。");
    const v=Number(t);
    if(!/^(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(t)||!Number.isFinite(v)||v<0||v>1)throw Error("每个电极对需要 0 到 1 的校准 AUC。");
    if(score.has(id(x,y)))throw Error("出现重复电极对，请检查正反顺序。");
    score.set(id(x,y),v);sites.add(x);sites.add(y);arr.push([x,y,v])
  }
  if(sites.size<3||sites.size>64||sites.size*(sites.size-1)!==2*arr.length)throw Error("请提供 3 到 64 个电极中每一对的校准成绩。");
  const best=Math.max(...score.values()),anchors=arr.filter(v=>v[2]>=best-1e-12);
  const results=anchors.map(([p,q,v])=>{
    const rows=[...sites].filter(x=>x!==p&&x!==q).map(x=>{
      const a=score.get(id(q,x)),b=score.get(id(p,x));
      return {x,a,b,v,worst:Math.min(v,a,b),mean:(v+a+b)/3}
    });
    rows.sort((a,b)=>b.worst-a.worst||a.x.localeCompare(b.x,"en"));
    const high=Math.max(...rows.map(t=>t.mean));
    return {p,q,v,protect:rows.filter(t=>t.worst>=rows[0].worst-1e-12).map(t=>t.x),
            average:rows.filter(t=>t.mean>=high-1e-12).map(t=>t.x),rows}
  });
  return {sites:sites.size,pairs:arr.length,best,results}
}
return Object.freeze({parse,header})
})();
if(typeof module!=="undefined"&&module.exports)module.exports={EvaluatePair,SiteAudit};
