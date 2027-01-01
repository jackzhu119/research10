"use strict";
(()=>{
const el=id=>document.getElementById(id);
const put=(id,s)=>{el(id).innerHTML=s};
const val=id=>el(id).value;
const num=id=>{let z=val(id).trim();if(!z||!Number.isInteger(+z))throw Error("请填写所有整数参数。");return +z};
const on=(id,fn)=>el(id).addEventListener("click",fn);
const escape=t=>String(t).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;");
const pct=(v,k=2)=>v==null?"—":(100*v).toFixed(k)+"%";
const gain=v=>(v>1e-12?"+":"")+(100*v).toFixed(2);
const dec=(v,d=4)=>v==null?"—":v.toFixed(d);
const prob=v=>v<.0001?"&lt;0.0001":dec(v);
const classOf=v=>Math.abs(v)<1e-12?"":v>0?"positive":"negative";
const cards=rows=>'<div class="metrics">'+rows.map(([t,v,p,c])=>'<div><span>'+t+'</span><b class="'+(c||"")+'">'+v+'</b>'+(p?'<small>'+p+'</small>':"")+'</div>').join("")+'</div>';
const bar=(name,v,c="")=>'<div class="range '+c+'"><span>'+name+'</span><div class="track"><i style="width:'+Math.max(0,Math.min(100,100*v))+'%"></i></div><strong>'+pct(v)+'</strong></div>';
const flag=(s,c="")=>'<p class="callout '+c+'">'+s+'</p>';
const card=(s)=>'<div class="card" style="margin-top:16px">'+s+'</div>';
const note=(s)=>'<p class="note">'+s+'</p>';
const table=(head,rows)=>'<div class="scroller" tabindex="0"><table><thead><tr>'+head.map(t=>'<th scope="col">'+t+'</th>').join("")+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(t=>'<td>'+t+'</td>').join("")+'</tr>').join("")+'</tbody></table></div>';
const badge=(isDemo)=>'<span class="tag '+(isDemo?"demo":"")+'">'+(isDemo?"合成示例":"当前输入")+'</span>';
const panelName={DL:"门锁 DL",EL:"照明 EL",TV:"电视 TV",eye:"Eye",won:"Won",Lee:"OpenBMI",cb:"ds005028 · CB",comb:"ds005028 · COMB",rc:"ds005028 · RC",ALS:"BNCI 008-2014",Matrix:"BNCI 009-2014",Guger:"BNCI 003-2015",pc:"Cattan 电脑",vr:"Cattan 头显"};
const rule={first:"首个显示集合",phase:"阶段众数",position:"历史同位置众数",uniform:"均匀猜测"};
const MiPanel={OpenBMI:"OpenBMI",WBCIC_2C:"WBCIC 双类",PhysioNet1_MI:"PhysioNet",Cho1_MI:"Cho",Dreyer1_MI:"Dreyer"};
const ex=Bundle.examples;
function route(){
 const h=location.hash.slice(1),links=[...document.querySelectorAll("nav a")],r=links.some(a=>a.hash==="#"+h)?h:"home";
 document.querySelectorAll(".page").forEach(s=>s.hidden=s.id!==r);
 for(const a of links){if(a.hash==="#"+r)a.setAttribute("aria-current","page");else a.removeAttribute("aria-current")}
 window.scrollTo(0,0)
}
window.addEventListener("hashchange",route);
const opt=(x,t)=>{const o=document.createElement("option");o.value=x;o.textContent=t;return o};
for(const p of ["Lee","won","DL","EL","TV","eye","ALS","Matrix","Guger","cb","comb","rc","pc","vr"])el("evidence").add(opt(p,panelName[p]));
function chart(){
 const r=Bundle.commands.find(r=>r.panel===val("evidence"));
 put("evidence-chart",'<p class="tagline">'+r.n+' 名受测者 · '+r.commands+' 条指令 · 对照使用'+rule[r.rule]+'</p>'+
  bar("非脑电对照",r.reference,"neutral")+bar("脑电模型",r.eeg)+
  '<p>脑电减对照为 <strong class="'+classOf(r.mean)+'">'+gain(r.mean)+' 个百分点</strong>，95% 重采样区间为 '+gain(r.lo)+' 到 '+gain(r.hi)+'，校正后 p 值为 '+prob(r.holm)+'。</p>')
}
el("evidence").addEventListener("change",chart);chart();
function download(name,s){
 const url=URL.createObjectURL(new Blob([s],{type:"text/csv;charset=utf-8"}));
 const a=document.createElement("a");a.download=name;a.href=url;
 document.body.appendChild(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),2000)
}
const demo={
 time:()=>val("time-data")===ex.deadline,
 cue:()=>[ex.quota,ex.record].includes(val("cue-data")),
 cmd:()=>val("cmd-data")===ex.command,fold:()=>val("event-a")===ex.a&&(!val("event-b").trim()||val("event-b")===ex.b),
 site:()=>val("site-data")===ex.site,quiet:()=>val("bits")==="1110 1110 11"
};
function changed(key){
 put(key+"-out","");
 if(key!=="plan"){
  const a=el(key+"-tag"),b=demo[key]();a.className=b?"tag demo":"tag";a.textContent=b?"合成示例":"当前输入"
 }
}
function wire(key,fields,execute,reset){
 for(const id of fields)for(const event of ["input","change"])el(id).addEventListener(event,()=>changed(key));
 function go(){
  changed(key);
  try{execute()}catch(e){put(key+"-out",flag(escape(e.message),"error"))}
 }
 on(key+"-go",go);on(key==="plan"?"plan-reset":key+"-demo",()=>{reset();go()});
 reset();go()
}
function upload(id,to,group){
 el(id).addEventListener("change",async(ev)=>{
  const f=ev.target.files[0];if(!f)return;
  ev.target.value="";el(to).value="";changed(group);
  try{
   if(f.size>24000000)throw Error("单个文件不超过 24 MB。");
   const text=await f.text();el(to).value=text;changed(group)
  }catch(e){put(group+"-out",flag(escape(e.message),"error"))}
 })
}
upload("cmd-upload","cmd-data","cmd");upload("site-upload","site-data","site");
upload("event-upload","event-a","fold");upload("other-upload","event-b","fold");
el("event-upload").addEventListener("change",()=>{el("event-b").value=""});
on("remove-b",()=>{el("event-b").value="";changed("fold")});
for(const [button,k,name]of [["cmd-template","command","Commands"],["site-template","site","Sites"],["event-template","a","ModelA"],["other-template","b","ModelB"]]){
 on(button,()=>download(name+".csv",ex[k]))
}
const set=(k,v)=>{el(k).value=v};
function cue(){
 const a=CuePlan.parse(val("cue-data")),shown=a.tag==="q",n=a.groups.length;
 let s='<div class="split"><h2>'+(shown?"新实验配额":"已有记录 · 只读")+'</h2>'+badge(demo.cue())+'</div>';
 s+=cards([["参加人数",a.n],["每人位置数",a.L],["测试折数",n]]);
 if(shown){
  const z=CuePlan.forecast(a);
  s+=table(["采集前的排法","平均计数偏差平方和","平均位置互信息（比特）"],
    [["全组共同均衡",dec(z.global_v),dec(z.global_bits)],["各折独立均衡",dec(z.protected_v),dec(z.protected_bits)],["每人独立随机",dec(z.independent_v),dec(z.independent_bits)]]);
  if(z.gap>0)s+=flag("全组共同均衡会留下反向线索。若每人预计次数已公开，可用其他折的位置计数把 Brier 损失至少降低 "+dec(z.global_brier_bound,5)+"。这不是正确率变化。","caution");
  else s+=flag("在这些配额下，各折独立均衡可以达到全组均衡的计数下限。任意全组排法仍可能透露线索。");
  s+=note("每个位置上，逐类计算人数与预期人数的差，将平方相加后对位置取平均。表中显示采集前的期望，单次排表会有波动。互信息是每张表内的位置与目标关联，对随机排法取平均。");
  s+=flag(n===a.n?"逐人留出时应让每位受试者独立随机排序。":"按预定分折安排，每折内每类在任意两个位置的人数相差至多 1。最后独立随机打乱每折的列。");
  s+='<div class="actions"><button id="cue-build">生成并下载新排表</button></div><p class="note" id="cue-receipt">仅用于未来采集。不要用新顺序替换旧记录。保存后的排表和随机状态不得作为测试输入。</p>'
 }else{
  const z=CuePlan.observed(a);
  s+=table(["只用训练折","指令得分","Brier 损失"],Object.entries({prior:"总体频率",peer:"同位置频率",reflected:"反向位置偏差"}).map(([k,t])=>[t,pct(z[k+"_credit"]),dec(z[k+"_brier"],5)]));
  s+=note("同位置频率高的目标优先。反向规则将同位置频率相对总体频率的偏差反转，再投影回概率单纯形。指令得分将并列第一均分。Brier 为各类概率与实际标签的平方误差总和，越小越好。");
  s+=flag("上述比较不使用脑电或测试折的历史标签。一个对照优于总体频率，可以提示有额外线索，不能证明实际算法用过它。")
 }
 s+=note("各折独立排表保护单个位置相对该人预设频率的条件概率。若解码器知道同折其他人标签、反馈、之前的答案或目标相关的显示安排，这项保证不再适用。");
 put("cue-out",card(s));
 if(shown){
  let plan;
  on("cue-build",()=>{
   try{
    if(!plan)plan=CuePlan.generate(a);
    download("Assigned.csv",plan);
    el("cue-build").textContent="再次下载同一排表";
    put("cue-receipt","已逐人核对次数和折内位置均衡。请一次性保存并妥善保管，刷新或修改输入会丢失本次随机结果。")
   }catch(e){put("cue-receipt",escape(e.message))}
  })
 }
}
wire("cue",["cue-data"],cue,()=>set("cue-data",ex.quota));
on("cue-record",()=>{set("cue-data",ex.record);el("cue-go").click()});
upload("cue-upload","cue-data","cue");
on("cue-template",()=>download("Quota.csv",ex.quota));
on("record-template",()=>download("Records.csv",ex.record));
function command(){
 const q=CommandAudit.evaluate(val("cmd-data"),num("K"),val("reverse")==="1");
 let s='<div class="split"><h2>未参与选规则的人</h2>'+badge(demo.cmd())+'</div><p class="tagline">参考组 '+q.reference+' 人，评价组 '+q.n+' 人，共 '+q.commands+' 条评价指令。</p>';
 s+=cards([["参考组选择",rule[q.rule]],["非脑电对照",pct(q.selected)],["剩余提升空间",pct(q.room)],["对照得满分",q.correct+" / "+q.commands]]);
 s+=table(["规则","参考组逐人留出","评价组"],CommandAudit.names.map((k,j)=>[rule[k]+(q.rule===k?" ✓":""),pct(q.train[j]),pct(k==="position"?q.position:q[k])]));
 if(q.eeg!=null){
   s+=bar("非脑电对照",q.selected,"neutral")+bar("脑电模型",q.eeg);
   s+='<p>两者相差 <strong class="'+classOf(q.gain)+'">'+gain(q.gain)+' 个百分点</strong>。逐指令正差贡献 '+pct(q.help)+'，负差贡献 '+pct(q.loss)+'。</p>'
 }
 s+=note("历史位置覆盖率 "+pct(q.coverage)+"。若位置缺失，回退至该阶段众数；阶段也缺失时使用参考组总众数。首个显示集合按集合内均匀猜测计分。规则不接触评价组的历史目标。");
 if(q.room<1e-10)s+=flag("当前访问条件下，对照已全对。需要独立安排任务文本或解耦首个刺激与目标后重新采集，才能观察额外的指令准确率提升。","caution");
 s+=note("未来用户通常没有其他人的测试答案。此对照衡量特定信息条件下的基准上限，不估计已公开模型的泄漏比例。");
 put("cmd-out",card(s))
}
wire("cmd",["cmd-data","K","reverse"],command,()=>{set("K",4);set("cmd-data",ex.command);set("reverse",0)});
function forecast(){
 const b=num("B"),r=num("R"),n=num("N"),q=num("k"),f=num("F");
 const z=SplitAudit.forecast(b,r,n,q,f);
 const title={event:"按事件随机分配，按轮容量定类数",cycle:"整轮随机分配",minimum:"固定近均衡轮数的理论下界",block:"完整指令分配"};
 let s='<h2>仅凭同一指令的重复位置查表</h2>';
 s+=table(["拆分方法","已见位置占比","查表 AUC"],Object.entries(title).map(([k,t])=>[t,pct(z.rows[k][0]),dec(z.rows[k][1],5)]));
 s+='<p>若正负事件分别按常用分层折数分配，预计 <strong>'+pct(z.stratified[0])+'</strong> 的事件能够单靠每轮剩余目标数确定角色。计数 AUC 为 '+dec(z.stratified[1],5)+'，查表 AUC 为 '+dec(z.stratified[3],5)+'。</p>';
 s+=flag("强制按轮数接近等分时，至少 "+z.exposed+" / "+z.N+" 轮位于被拆开的指令中。允许改变各折轮数，即可让每条指令完整进入一折。");
 s+='<h3>按轮均衡</h3><div class="tape">'+z.cap.map(t=>'<b>'+t+'</b>').join("")+'</div><h3>保持指令完整</h3><div class="tape">'+z.wholeBlock.map(t=>'<b>'+t+'</b>').join("")+'</div>';
 s+=note("每个数是一折的轮数。表中均为固定设计下的预期值或下界。这里的查表使用其他折里同一指令、同一位置的历史标签。AUC 为阳性得分高于阴性的概率，并列计半分。下界针对重复位置访问，不是脑电分类的预测准确率。");
 put("plan-out",card(s))
}
wire("plan",["B","R","N","k","F"],forecast,()=>{["B","R","N","k","F"].forEach((t,i)=>set(t,[12,5,12,2,5][i]))});
function inspect(){
 const n=num("fn"),k=num("fk"),w=num("width"),a=val("event-a"),b=val("event-b");
 const z=SplitAudit.evaluate(a,n,k,w),p=z.before,q=z.after;
 const pair=b.trim()?EvaluatePair(a,b,n,k,w):null;
 let s='<div class="split"><h2>风险来自哪里？</h2>'+badge(demo.fold())+'</div>';
 s+=cards([["闪烁事件",p.total],["完整指令",p.blocks],["独立轮次",p.cycles],["验证折",p.folds]]);
 const rows=[["跨折的指令","splitBlocks"],["跨折的轮次","splitCycles"],["有原始样本接触的事件","touch"],["跨折共享原始采样的事件对","edges"],["可由轮内计数确定角色的事件","forced"],["训练折出现过相同指令及位置","covered"],["计数对照 AUC","quota"],["重复位置查表 AUC","lookup"]];
 s+=table(["诊断量","原始拆分","整指令重排"],rows.map(([t,key],i)=>[t,i>=6?dec(p[key]):p[key],q?(i>=6?dec(q[key]):q[key]):"—"]));
 if(!p.stable)s+=flag("同一位置的角色不恒定，冲突事件 "+p.conflict+" 条，单一历史角色与本次标签相反的事件 "+p.wrong+" 条。不能使用固定角色的解析预测。","caution");
 if(p.eeg!=null){
  s+='<h3>模型 A 与有意加入辅助信息的对照</h3>';
  s+=table(["输入","平均折内 AUC"],[["原有模型 A",dec(p.eeg)],["先按计数排序，再按 A 排序",dec(p.quotaJoint)],["先按位置排序，再按 A 排序",dec(p.joint)]]);
  s+=note("后两项有意加入了训练角色信息，用于压力测试。差值不等于真实脑电分数被抬高的幅度。")
 }
 if(pair){
  const labels={eeg:"原始等折平均",omit:"只删除可确定行",matched:"同折、同剩余正负数",estimate:"轮内与轮间标准化"};
  s+='<h3>同一批历史折外分数</h3>';
  s+=table(["口径","A","B","较高者"],Object.entries(pair).map(([k,v])=>[labels[k],dec(v.first),dec(v.second),v.weight==null?"支持不足":v.weight===.5?"并列":v.weight?"B":"A"]));
  s+=note("配对支持来自 "+p.within_pairs+" 个轮内正负对和 "+p.between_pairs+" 个跨轮匹配对。原始 AUC 等权平均各折，其余按可用配对数加权。标准化按同轮与不同轮配对在完整设计中的比例加权。");
  if(pair.estimate.weight==null)s+=flag("没有同时具备轮内和跨轮可比对，不能给出标准化排序。","caution");
  if(demo.fold())s+=flag("合成示例故意让 B 利用计数优势。比较同一折、剩余正负数都相同的事件，可以去掉这种组间排序优势。");
  s+=note("条件比较只对组内次序及并列关系都没变化的计数干预保持不变。不能修复任意泄漏、时间重叠或跨折重拟合偏差。")
 }
 if(q){
  if(q.touch>0)s+=flag("重排后仍有 "+q.touch+" 个事件在不同折共享采样点。请合并相接的连续片段或设置时间隔离，再使用新分折。","caution");
  s+='<div class="actions"><button id="repair">下载整指令拆分表</button></div>';
  s+=note("浏览器按指令从长到短，依次分到当前最小的一折。原行、标签和时间索引不变。模型分数已经清空，必须在新折内重新拟合。Python 接口另提供有计算预算限制的精确分配。")
 }else s+=flag("指令数少于折数，不能生成同折数的完整指令方案。","caution");
 put("fold-out",card(s));if(q)on("repair",()=>download("Grouped.csv",z.revised))
}
wire("fold",["event-a","event-b","fn","fk","width"],inspect,()=>{set("event-a",ex.a);set("event-b",ex.b);set("fn",12);set("fk",2);set("width",100)});
function quiet(){
 const a=val("bits").replace(/\s/g,""),kind=val("curve");
 if(!/^(?:[01]{10}|[01]{20})$/.test(a))throw Error("请输入正好 10 或 20 个二元输出，只使用 0、1 和空白。");
 const n=a.length,r=a.split("1").length-1;
 if(kind!=="none"&&n!==(kind==="mdm"?20:10))throw Error("输出数与模型不匹配。个人模型需 10 个，MDM 需 20 个。");
 const s=r*2-n;
 let t='<div class="split"><h2>静息输出</h2>'+badge(demo.quiet())+'</div>';
 t+=cards([["左侧",n-r+" / "+n],["右侧",r+" / "+n],["优先复核",s>0?"左侧提示":s<0?"右侧提示":"无方向差异"]]);
 t+=note("若安静期经常输出右侧，先核对左侧提示时是否容易误判。平票不指定方向。票数比例不是错误概率。");
 if(kind!=="none"){
  const v=Bundle.curves[kind],sigmoid=x=>1/(1+Math.exp(-x)),u=s/n;
  t+='<h3>匹配研究条件时的提示错误概率</h3>'+bar("左侧提示",sigmoid(v.left+v.slope*u),"neutral")+bar("右侧提示",sigmoid(v.right-v.slope*u));
  t+=flag("来自 "+v.training+" 人资料的历史参考曲线。不同设备、窗口或经过校正的分类器可能不适用。Shin 29 人外部检验未确认个人曲线能提高预测质量。","caution")
 }
 put("quiet-out",card(t))
}
wire("quiet",["bits","curve"],quiet,()=>{set("bits","1110 1110 11");set("curve","none")});
put("pilot-table",table(["数据","人数","Brier 改善","联合重采样区间","校正后 p"],Bundle.pilot.map(v=>[MiPanel[v.panel],v.n,dec(v.mean,5),dec(v.donor_lo,5)+" 至 "+dec(v.donor_hi,5),prob(v.holm)])));

function deadline(){
 const out=DeadlineAudit.analyze(val("time-data")),r=out.summary;
 const pp=x=>x===null?"—":gain(x)+" 个百分点";
 const yn=t=>t===null?"未重放":t?"变化":"未变";
 let s='<div class="split"><h2>时间可用性与按键区分</h2>'+badge(demo.time())+'</div>';
 s+=cards([["可配对",r.paired+" / "+r.cases],["判决变化",r.changes],["组内分配不均",r.asymmetry],["仅重放检出",r.hidden]]);
 if(r.paired)s+=flag(r.changes?"若两次运行在截止前的可用信息完全相同，输出变化说明判决依赖了其他信息。先确认随机性和实现，再解释来源。":"当前替换没有改变判决。其他未来片段或中间分数仍可能不同。",r.changes?"caution":"");
 else s+=flag("当前没有成对的输出，暂时不能判断时间依赖。","caution");
 s+=note("组内按键在截止前有完全相同的二元显示历史。若原始分配在组内不均，可能用到了注视、语言先验或其他按键线索。仅重放检出表示原始组内均匀，但替换后输出发生变化。");
 if(r.paired){
  s+="<h3>原始减去替换后的平均得分</h3>";
  s+=table(["指标","配对行数","得分变化"],[["目标得分",r.intent_gain_n,pp(r.intent_gain)],["其中同组按键区分",r.within_gain_n,pp(r.within_gain)],["其中不同组权重",r.between_gain_n,pp(r.between_gain)],["设备输出一致度",r.issued_gain_n,pp(r.issued_gain)]]);
  s+=note("目标得分的两个分项可相加。组内均分只用于解释差值，无法修复所有时间依赖。只平均各项有标签的配对记录，未按人检验。最终方向需由独立目标判断。")
 }
 if(demo.time())s+=flag("合成例子中，第 2 条只在两组之间移动，第 3 条模拟合法辅助信息。第 5 条没有意图标签。三次判决改变，平均目标得分的净变化仍为零。");
 s+='<h3>逐条核对</h3>'+table(["编号","候选组数","原始组内总变差","重放总变差","判决","目标差值"],out.rows.slice(0,30).map(z=>[z.case,z.classes,dec(z.role_tv),dec(z.change_tv),yn(z.witness),dec(z.intent_gain)]));
 s+=note("总变差等于各候选概率差绝对值之和的一半。显示前 30 行，导出包含全部行。")+ '<button class="soft" id="time-result">下载核对结果</button>';
 put("time-out",card(s));on("time-result",()=>download("Audit.csv",DeadlineAudit.csv(out.rows)))
}
wire("time",["time-data"],deadline,()=>set("time-data",ex.deadline));
upload("time-upload","time-data","time");
on("time-template",()=>download("Replay.csv",ex.deadline));
function sites(){
 const q=SiteAudit.parse(val("site-data"));
 let s='<div class="split"><h2>按单点失效后的最低校准分数选择</h2>'+badge(demo.site())+'</div>';
 s+=cards([["测量位置",q.sites],["候选电极对",q.pairs],["最高校准 AUC",dec(q.best)],["并列核心对",q.results.length]]);
 s+='<label for="anchor">原两点方案</label><select id="anchor"></select><div id="site-result"></div>';
 s+=flag("备选只基于校准记录。它没有使用未来测试信息，不能保证真实失效时的下限。正常表现最好的三个位置也需要独立验证。","caution");
 s+=note("实际运行时需要已知哪个位置失效，且使用对应两点预先拟合的模型。三点完整模型和三个备用模型共 76 个系数，按 64 位数值计算为 608 字节，不含其他程序和协议开销。")
 put("site-out",card(s));
 q.results.forEach((r,j)=>el("anchor").add(opt(j,r.p+" 与 "+r.q)));
 function show(){
  const d=q.results[+val("anchor")];
  put("site-result",flag("按最差表现选 "+d.protect.join("、")+"。按平均表现选 "+d.average.join("、")+"。")+
   table(["备选位置",d.p+" 失效",d.q+" 失效","备选失效","最低","平均"],d.rows.map(z=>[z.x,dec(z.a),dec(z.b),dec(z.v),dec(z.worst),dec(z.mean)])))
 }
 el("anchor").addEventListener("change",show);show()
}
wire("site",["site-data"],sites,()=>set("site-data",ex.site));
route()
})();
