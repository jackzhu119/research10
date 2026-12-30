/* Independent offline P300 split audit. A CSV represents one session. */
"use strict";
const SplitAudit=(()=>{
const header="truth,score,fold,cycle,command,slot,run,start";
const fields=header.split(",");
function requireOK(test,reason){if(!test)throw new Error(reason)}
function whole(x,a=0,b=1e12){
  return Number.isSafeInteger(x)&&x>=a&&x<=b
}
function splitBy(rows,key){
  const groups=new Map();
  for(const r of rows){const v=key(r);if(!groups.has(v))groups.set(v,[]);groups.get(v).push(r)}
  return groups
}
function quotas(N,F){
  return Array.from({length:F},(_,i)=>Math.floor(N/F)+(i<N%F?1:0))
}
function sum(x){return x.reduce((a,b)=>a+b,0)}
function mean(x){return sum(x)/x.length}
function inc(N,h,r){
  if(h<r)return 0;
  let p=1;
  for(let i=0;i<r;i++)p*=(h-i)/(N-i);
  return p
}
function choose(n,x){
  let y=1;for(let i=1;i<=x;i++)y*=(n-i+1)/i;return y
}
// Fixed class sizes. Two distinct cycles contain the chosen positive and
// negative. Restrict independent class samples to the remaining marked slots.
function picks(N,h,u,v){
  const out=[];
  for(let x=0;x<=u;x++)for(let y=0;y<=v;y++){
    const held=x+y,other=u+v-held;
    if(held>h||other>N-h)continue;
    let p=choose(u,x)*choose(v,y);
    for(let i=0;i<held;i++)p*=(h-i)/(N-i);
    for(let i=0;i<other;i++)p*=(N-h-i)/(N-held-i);
    out.push([x,y,p])
  }
  return out
}
function classStats(C,R,n,k,p,q){
  const P=C*k,M=C*(n-k);
  const w=picks(P-1,p-1,k-1,k),z=picks(M-1,q-1,n-k,n-k-1);
  let area=0;
  for(const [a,c,u]of w)for(const [b,d,v]of z){
    const diff=(a+1)*(d+1)-b*c;
    area+=u*v*(diff>0?1:diff===0?.5:0)
  }
  const plus=inc(M,M-q,n-k),minus=inc(P,P-p,k);
  const a=inc(P-1,p-1,R-1),b=inc(M-1,q-1,R-1);
  return [(p*plus+q*minus)/(p+q),(.5+(C-1)*area)/C,1-(p*a+q*b)/(p+q),1-a*b/2]
}
function classPlan(C,R,n,k,F){
  const P=quotas(C*k,F),M=quotas(C*(n-k),F),memo=new Map();
  const v=P.map((p,i)=>{
    const q=M[(i+F-(C*k)%F)%F],code=p+":"+q;
    if(!memo.has(code))memo.set(code,classStats(C,R,n,k,p,q));
    return memo.get(code)
  });
  return [0,1,2,3].map(i=>mean(v.map(a=>a[i])))
}
function forecast(B,R,n,k,F){
  requireOK(whole(n,2,64)&&whole(k,1,n-1),"每轮需有 2–64 个位置，且同时包含两类。");
  requireOK(whole(B,2,1000000)&&whole(R,1,10000)&&whole(F,2,Math.min(B,30))&&B*R<=1e8,"请检查任务块、轮数和折数。整块方案要求块数不少于折数。");
  const N=B*R,cap=quotas(N,F),wholeBlock=quotas(B,F).map(b=>b*R);
  const byFold=cap.map(h=>{
    const a=inc(N*k-1,h*k-1,R-1),b=inc(N*(n-k)-1,h*(n-k)-1,R-1);
    const z=B*inc(N,h,R),w=B*(B-1)*inc(N,h,2*R);
    const lower=(h%R)/h;
    return {event:[1-(k*a+(n-k)*b)/n,1-a*b/2],
            cycle:[1-z*R/h,1-(R/h)**2*(z+w)/2],
            minimum:[lower,1-(1-lower)**2/2],block:[0,.5]}
  });
  const rows={};
  for(const key of ["event","cycle","minimum","block"]){
    rows[key]=[0,1].map(j=>Math.min(1,Math.max(0,mean(byFold.map(x=>x[key][j])))))
  }
  return {cap,wholeBlock,rows,stratified:classPlan(N,R,n,k,F),exposed:sum(cap.map(h=>h%R)),N}
}
function read(text,n,k,width){
  requireOK(whole(width,1)&&whole(n,2,64)&&whole(k,1,n-1),"请检查每轮位置数、目标数与窗口长度。");
  requireOK(typeof text==="string"&&text.length<=24000000,"单次最多读取 24 MB 文本。");
  const lines=text.replace(/^\uFEFF/,"").trim().split(/\r?\n/);
  requireOK(lines.length>=1+2*n&&lines.length<=250001,"需要至少两轮，最多 250,000 行事件。");
  requireOK(lines.shift().split(",").map(x=>x.trim()).join(",")===header,"首行列名或顺序不对。请使用所给模板。");
  const rows=lines.map((line,i)=>{
    const values=line.split(",").map(x=>x.trim());
    requireOK(values.length===8,"第 "+(i+2)+" 行需要 8 列。");
    const row={};
    for(let j=0;j<fields.length;j++){
      const t=values[j],v=Number(t);
      if(j===1&&t===""){row.score=null;continue}
      const good=j===1?/^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i.test(t)&&Number.isFinite(v):
            /^(?:0|[1-9]\d*)$/.test(t)&&whole(v);
      requireOK(good,"第 "+(i+2)+" 行的 "+fields[j]+" 无效。");
      row[fields[j]]=v
    }
    requireOK(row.truth<=1&&row.slot<n,"第 "+(i+2)+" 行的标签或位置越界。");
    return row
  });
  const scored=rows[0].score!==null;
  requireOK(rows.every(r=>(r.score!==null)===scored),"分数一列须全部填写或全部留空。");
  const cycles=splitBy(rows,r=>r.cycle);
  for(const [id,u]of cycles){
    requireOK(u.length===n&&new Set(u.map(r=>r.slot)).size===n&&sum(u.map(r=>r.truth))===k,"轮 "+id+" 不完整、位置重复或目标数量错误。");
    requireOK(u.every(r=>r.command===u[0].command&&r.run===u[0].run),"轮 "+id+" 跨块或跨段。请为每轮设置独立编号。")
  }
  const f=splitBy(rows,r=>r.fold);
  requireOK(f.size>=2&&f.size<=30,"需要 2–30 个非空测试折。");
  for(const [id,u]of f)requireOK(new Set(u.map(r=>r.truth)).size===2,"折 "+id+" 未同时包含正负两类，无法计算 AUC。");
  return rows
}
function contact(rows,width){
  let count=0,degree=0;
  for(const u of splitBy(rows,x=>x.run).values()){
    u.sort((a,b)=>a.start-b.start);
    let i=0,j=0;
    const inRange=new Map();
    for(const r of u){
      while(j<u.length&&u[j].start<r.start+width){
        const k=u[j++].fold;inRange.set(k,(inRange.get(k)||0)+1)
      }
      while(u[i].start<=r.start-width){
        const k=u[i++].fold;inRange.set(k,inRange.get(k)-1)
      }
      const edges=j-i-inRange.get(r.fold);
      degree+=edges;if(edges>0)count++
    }
  }
  requireOK(degree%2===0,"接触计数不对称。");
  return [count,degree/2]
}
function stats(rows,key,tie){
  const ord=(a,b)=>key(a)-key(b)||(tie?tie(a)-tie(b):0);
  const v=rows.slice().sort(ord);
  let pos=0,neg=0,win=0,tied=0;
  for(let i=0;i<v.length;){
    let j=i,p=0;
    while(j<v.length&&ord(v[i],v[j])===0)p+=v[j++].truth;
    const m=j-i-p;
    win+=p*neg;tied+=p*m;pos+=p;neg+=m;i=j
  }
  return [pos*neg,win,tied]
}
const rate=v=>v[0]?(v[1]+.5*v[2])/v[0]:null;
function pooled(rows,id){
  const out=[0,0,0];
  for(const u of splitBy(rows,id).values()){
    const s=stats(u,r=>r.score);
    for(let j=0;j<3;j++)out[j]+=s[j]
  }
  return out
}
function ledger(rows,cycles){
  const m=rows.filter(r=>r.r&&r.s);
  const plain=pooled(rows,r=>r.fold),omit=pooled(m,r=>r.fold);
  const cond=pooled(m,r=>r.fold+":"+r.r+":"+r.s);
  const within=pooled(m,r=>r.fold+":"+r.cycle);
  const between=cond.map((x,j)=>x-within[j]);
  const result={matched:rate(cond),estimate:within[0]&&between[0]?(rate(within)+(cycles-1)*rate(between))/cycles:null};
  for(const [k,v]of Object.entries({plain,omit,within,between})){
    result[k]=rate(v);["pairs","wins","ties"].forEach((t,i)=>result[k+"_"+t]=v[i])
  }
  return result
}
function splitCount(groups){let a=0,b=0;for(const u of groups.values()){
  if(u.some(x=>x.fold!==u[0].fold)){a++;b+=u.length}
}return [a,b]}
function measure(rows,n,k,width){
  const cycles=splitBy(rows,r=>r.cycle),commands=splitBy(rows,r=>r.command);
  const keys=splitBy(rows,r=>r.command+":"+r.slot);
  const stable=[...keys.values()].every(u=>u.every(r=>r.truth===u[0].truth));
  const [splitCycles,cycleRows]=splitCount(cycles),[splitBlocks,blockRows]=splitCount(commands);
  const [touch,edges]=contact(rows,width);
  const obs=[...new Set(rows.map(r=>r.fold))].sort((a,b)=>a-b);
  const qc={total:rows.length,cycles:cycles.size,blocks:commands.size,folds:obs.length,
    splitCycles,cycleRows,splitBlocks,blockRows,touch,edges,forced:0,covered:0,conflict:0,wrong:0,stable:+stable};
  const scored=rows[0].score!==null,levels=[];
  for(const f of obs){
    const test=[],ct=new Map(),role=new Map();
    for(const r of rows){
      if(r.fold===f){test.push(r);continue}
      const key=r.command+":"+r.slot;
      if(!ct.has(r.cycle))ct.set(r.cycle,[k,n-k]);
      const c=ct.get(r.cycle);c[1-r.truth]--;
      if(!role.has(key))role.set(key,[0,0]);
      const b=role.get(key);b[0]+=r.truth;b[1]++
    }
    for(const x of test){
      [x.r,x.s]=ct.get(x.cycle)||[k,n-k];
      x.q=x.r/(x.r+x.s);
      if(x.r===0||x.s===0)qc.forced++;
      const [num,den]=role.get(x.command+":"+x.slot)||[0,0];
      x.p=den?num/den:k/n;
      if(den){
        qc.covered++;
        if(num>0&&num<den)qc.conflict++;
        else if(x.truth*den!==num)qc.wrong++
      }
    }
    const z={quota:rate(stats(test,x=>x.q)),lookup:rate(stats(test,x=>x.p))};
    if(scored)Object.assign(z,{eeg:rate(stats(test,x=>x.score)),joint:rate(stats(test,x=>x.p,x=>x.score)),quotaJoint:rate(stats(test,x=>x.q,x=>x.score))});
    levels.push(z)
  }
  requireOK(qc.covered<=qc.blockRows&&(qc.splitCycles>0||qc.covered===qc.blockRows),"跨折位置数与拆开的块大小不一致。");
  for(const name of Object.keys(levels[0]))qc[name]=mean(levels.map(z=>z[name]));
  if(scored)Object.assign(qc,ledger(rows,cycles.size));
  return qc
}
function repair(rows,F){
  const blocks=splitBy(rows,r=>r.command);
  if(blocks.size<F)return null;
  const load=Array(F).fill(0),byBlock=new Map();
  const sorted=[...blocks].sort((a,b)=>b[1].length-a[1].length||a[0]-b[0]);
  for(const [key,u]of sorted){
    const j=load.indexOf(Math.min(...load));load[j]+=u.length;byBlock.set(key,j)
  }
  return rows.map(r=>({truth:r.truth,score:null,fold:byBlock.get(r.command),cycle:r.cycle,command:r.command,slot:r.slot,run:r.run,start:r.start}))
}
function encode(rows){return header+"\n"+rows.map(r=>fields.map(k=>r[k]===null?"":r[k]).join(",")).join("\n")+"\n"}
function evaluate(text,n,k,width){
  const rows=read(text,n,k,width),before=measure(rows,n,k,width);
  const alt=repair(rows,before.folds);
  return {before,after:alt?measure(alt,n,k,width):null,revised:alt?encode(alt):null}
}
return Object.freeze({forecast,read,measure,repair,encode,evaluate,header})
})();
if(typeof module!=="undefined"&&module.exports)module.exports=SplitAudit;
