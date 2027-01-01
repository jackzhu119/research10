"use strict";
const DeadlineAudit=(()=>{
const header="case,display,original,alternative,intent,issued",eps=1e-12;
const sum=v=>v.reduce((a,b)=>a+b,0);
function vec(text){
 const a=text.split("|"),x=a.map(Number);
 if(x.length<2||x.length>256||a.some(t=>!/^(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:e[+-]?[0-9]+)?$/i.test(t))||
    x.some(u=>!Number.isFinite(u)||u<0||u>1)||Math.abs(sum(x)-1)>1e-11)
   throw Error("请用 | 分隔 2 至 256 个概率。各数在 0 到 1 之间，和为 1。");
 return x
}
function index(t,k){
 if(t==="-")return null;
 if(!/^[1-9][0-9]{0,2}$/.test(t)||Number(t)>k)throw Error("目标或输出应从 1 开始编号，缺失填 -。");
 return +t-1
}
function row(t){
 const [id,m,a,b,y,u]=t;
 if(t.length!==6||!/^[1-9][0-9]{0,8}$/.test(id))throw Error("每行六列，编号应为不重复的正整数，最多九位。");
 const p=vec(a),q=b==="-"?null:vec(b),k=p.length,f=m==="-"?[]:m.split("/");
 if(f.length>4096||f.some(r=>r.length!==k||!/^[01]+$/.test(r)||!r.includes('1'))||(q&&q.length!==k))
    throw Error("检查两组候选数量和逐次显示掩码，最多 4,096 次显示。");
 const j=index(y,k),v=index(u,k),groups=new Map();
 for(let l=0;l<k;l++){
   const pattern=f.map(a=>a[l]).join("");
   if(!groups.has(pattern))groups.set(pattern,[]);
   groups.get(pattern).push(l)
 }
 function projection(x){
   const z=Array(k).fill(0);
   for(const g of groups.values()){
    const mu=sum(g.map(i=>x[i]))/g.length;for(const i of g)z[i]=mu
   }
   return z
 }
 const s=projection(p),gap=p.map((x,i)=>Math.abs(x-s[i]));
 const r={case:+id,options:k,displays:f.length,classes:groups.size,role_tv:sum(gap)/2,
     extra:Math.max(...gap)>eps,testable:q!==null,witness:null,change_tv:null,
     intent_gain:null,within_gain:null,between_gain:null,issued_gain:null};
 if(q){
   const d=p.map((x,i)=>Math.abs(x-q[i]));
   r.witness=Math.max(...d)>eps;r.change_tv=sum(d)/2;
   if(j!==null){
     const h=projection(q);
     r.intent_gain=p[j]-q[j];r.within_gain=(p[j]-s[j])-(q[j]-h[j]);r.between_gain=s[j]-h[j]
   }
   if(v!==null)r.issued_gain=p[v]-q[v]
 }
 return r
}
function analyze(text){
 if(typeof text!=="string"||text.length>24000000)throw Error("最多读取 24 MB。");
 const lines=text.replace(/^\uFEFF/,"").trim().split(/\r?\n/);
 if(lines.shift().trim()!==header||!lines.length||lines.length>50000)throw Error("请核对表头并填写 1 至 50,000 行记录。");
 const seen=new Set(),rows=lines.map((line,k)=>{
   try{
    const t=row(line.split(",").map(v=>v.trim()));
    if(seen.has(t.case))throw Error("同一编号只能出现一次。");
    seen.add(t.case);return t
   }catch(e){throw Error("第 "+(k+2)+" 行　"+e.message)}
 });
 const count=f=>rows.filter(f).length;
 const summary={cases:rows.length,paired:count(t=>t.testable),changes:count(t=>t.witness),
                asymmetry:count(t=>t.extra),hidden:count(t=>t.witness&&!t.extra)};
 for(const key of ["intent_gain","issued_gain","within_gain","between_gain","change_tv"]){
   const vals=rows.map(r=>r[key]).filter(v=>v!==null);
   summary[key]=vals.length?sum(vals)/vals.length:null;summary[key+"_n"]=vals.length
 }
 return {summary,rows}
}
function csv(rows){
 const keys=Object.keys(rows[0]);
 return keys.join(",")+"\n"+rows.map(r=>keys.map(k=>r[k]===null?"":typeof r[k]==="boolean"?+r[k]:r[k]).join(",")).join("\n")+"\n"
}
return Object.freeze({header,analyze,csv})
})();
if(typeof module!=="undefined"&&module.exports)module.exports=DeadlineAudit;
