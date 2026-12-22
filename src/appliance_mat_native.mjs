// Dataset and stimulus check, S280. Native path base is the author
// repository root or an archive with Appliance-XX/sourcedata subtrees.
import {readFileSync,existsSync} from 'node:fs'
import {join} from 'node:path'
import {createHash} from 'node:crypto'
import {inflateRawSync} from 'node:zlib'
import {pathToFileURL} from 'node:url'
import {assert,group,count,sum,readTable,receipt,csv} from './appliance_tables.mjs'
const req=assert
const str=a=>Buffer.from(a).toString('latin1')
const inflate=(x,n)=>inflateRawSync(x,{maxOutputLength:n})
const digest=x=>createHash('sha256').update(x).digest('hex')
function manifest(g=null,regex=null) {
 const path=new URL('../catalog/source_Appliance.csv',import.meta.url)
 return readFileSync(path,'utf8').trim().split('\n').slice(1).map(s=>s.split(','))
   .filter(a=>(!g||a[0].slice(10)===g)&&(!regex||regex.test(a[5])))
}
function checkedBytes(base,r){
 const p=join(base,r[5])
 const data=readFileSync(existsSync(p)?p:join(base,r[0],r[1]))
 assert(data.length===+r[2]&&digest(data)===r[3].slice(7),'MAT SHA-256')
 const blob=createHash('sha1').update('blob '+data.length+'\0').update(data).digest('hex')
 assert(blob===r[6],'MAT author blob')
 return data
}
// MATLAB v5, little-endian plain full real numeric matrices only.
function readMat(buf,keep=()=>true,partial=false){
 const V=a=>new DataView(a.buffer,a.byteOffset,a.byteLength)
 const view=V(buf),get=i=>view.getUint32(i,true)
 req(str(buf.subarray(0,6))==='MATLAB' && view.getUint16(126,true)===0x4d49,'v5 little endian')
 const out={},meta=[]
 for(let i=128;i+8<=buf.length;){
  const t=get(i),len=get(i+4)
  req(t===15||t===14,'outer element '+t)
  if(i+8+len>buf.length&&partial)break
  req(len>0&&i+8+len<=buf.length,'element size')
  let el
  if(t===15){
   req(buf[i+8]===120&&((buf[i+8]<<8|buf[i+9])%31)===0,'zlib')
   const head=buf.subarray(i+10,i+8+len-4)
   let lim=len<100000?8000000:len<4000000?20000000:68000000
   el=inflate(head,lim,false)
   let a=1,b=0;for(let z=0;z<el.length;){let end=Math.min(el.length,z+4000);while(z<end){a+=el[z++];b+=a}a%=65521;b%=65521}
   req(((b<<16|a)>>>0)===view.getUint32(i+8+len-4,false),'adler')
  }else el=buf.subarray(i,i+len+8)
  const v=V(el),u=x=>v.getUint32(x,true)
  req(u(0)===14&&u(4)+8===el.length,'matrix')
  let p=8
  function next(){
   let w=u(p),kind=w&65535,small=w>>>16,bytes=small||u(p+4),start=p+(small?4:8)
   req(small<=4&&start+bytes<=el.length,'matrix section')
   p+=small?8:8+8*Math.ceil(bytes/8)
   return {kind,bytes,start}
  }
  const flags=next(),dims=next(),nm=next()
  const klass=u(flags.start)&255
  const name=str(el.subarray(nm.start,nm.start+nm.bytes))
  const shape=Array.from({length:dims.bytes/4},(_,j)=>u(dims.start+4*j))
  const numeric=klass>=6&&klass<=15 && !(u(flags.start)&0x800)
  let info={name,klass,shape}
  meta.push(info)
  if(numeric&&keep(name,shape)){
   const {kind,bytes,start}=next(), C=({1:Int8Array,2:Uint8Array,3:Int16Array,4:Uint16Array,5:Int32Array,6:Uint32Array,7:Float32Array,9:Float64Array})[kind]
   req(!!C&&shape.reduce((q,b)=>q*b,1)*C.BYTES_PER_ELEMENT===bytes,'storage '+kind)
   req(p===el.length&&!Object.hasOwn(out,name),'payload')
   let d=el.subarray(start,start+bytes)
   if(d.byteOffset%C.BYTES_PER_ELEMENT!==0||d.byteLength<0.35*d.buffer.byteLength)d=d.slice()
   info.kind=kind
   out[name]={...info,values:new C(d.buffer,d.byteOffset,bytes/C.BYTES_PER_ELEMENT)}
  }
  i+=8+len
  if(!partial)req(i===buf.length||i+8<=buf.length,'trailing bytes')
 }
 return {out,meta}
}
function clockRecord(q,rec,keepMeans=false) {
 const {out,meta}=q
 const signal=out.sig||out.sig_vec,trig=out.trig||out.trigger
 req(!!trig&&!!signal,'schema '+meta.map(x=>x.name).join(','))
 const n=trig.values.length
 const dim=signal.shape,C=signal.values.length/n
 req(dim.length===2&&(dim[0]===n||dim[1]===n)&&(C===25||C===31),'dimensions '+dim+' n='+n)
 const sparse=[]
 for(let j=0;j<n;j++){
  const val=trig.values[j];req(Number.isSafeInteger(val),'code')
  if(val!==0)sparse.push([j,val])
 }
 const means=[]
 if(keepMeans)for(let j=0;j+25<=n;j+=25){
  let y=[j]
  for(let c=0;c<C;c++){
   let z=0
   for(let t=j;t<j+25;t++)z+=signal.values[dim[1]===n?t*C+c:c*n+t]
   req(Number.isFinite(z),'nonfinite')
   y.push(Math.fround(z/25))
  }
  means.push(y)
 }
 const [group,path,size,id,,author,blob]=rec
 return {group:group.slice(10),path,bytes:+size,sha:id.slice(7),author,blob,n,C,
     signal:signal.name,kind:signal.kind,trig:trig.name,tk:trig.kind,sparse,means}
}

const trainingData=(v,i,label=null)=>{const key=label||v.group+String(+v.author.match(/Dat_sub(\d+)\//)[1]).padStart(2,'0');return {key,source:[key,v.author,v.bytes,v.n,v.C,v.sparse.length,v.means.length,v.n%25,500,v.signal,v.kind,v.trig,v.tk,v.sha,v.blob],clock:v.sparse.map(([t,d])=>[key,t,d]),bins:v.means.map(row=>[key,...row])}}
function extract(raw,r,features=false,label=null) {
 const obj=readMat(raw,n=>["trig","sig","trigger","sig_vec"].includes(n))
 return trainingData(clockRecord(obj,r,features),0,label)
}
function getAC(base) {
 return manifest('AC',/_Training\.mat$/).map(r=>{
  const {source,clock,bins}=extract(checkedBytes(base,r),r,true)
  return {source,clock,bins}
 })
}
function acAudit(z){
 return [{records:z.length,bytes:sum(z.map(x=>x.source[2])),
    samples:sum(z.map(x=>x.source[3])),clocks:sum(z.map(x=>x.clock.length)),
    bins:sum(z.map(x=>x.bins.length)),means:sum(z.map(x=>x.bins.length*x.source[4])),
    source_ticks_unused:sum(z.map(x=>x.source[7])),
    series_digest:digest(z.map(x=>digest(JSON.stringify(x))).join('\n'))}]
}

// S280. Analyze native trigger frames independently of derivative labels.
function fromClock({source,clock,bins=[]}) {
 const [id,path,bytes,n,C,m,b,tail,hz,signal,kind,trig,tk,sha,blob]=source
 const g=id.slice(0,2), person=+path.match(/Dat_sub(\d+)\//)[1],K=g==='BS'?6:4
 assert(['BS','DL','TV','AC','EL'].includes(g)&&Number.isInteger(person))
 assert(m===clock.length&&bins.length===b&&hz===500&&n%25===tail)
 assert(n>0&&(C===31||C===25)&&sha.length===64&&blob.length===40)
 let last=-1
 for(let [a,t,v] of clock){
  assert(id===a&&Number.isInteger(t)&&last<t&&t<n&&Number.isInteger(v)&&v!==0,'clock')
  last=t
 }
 assert(!b||Math.floor(n/25)===b)
 for(let j=0;j<bins.length;j++){
  const [a,t,...y]=bins[j]
  assert(a===id&&t===25*j&&y.length===C&&y.every(Number.isFinite),'means')
 }
 const where=c=>clock.flatMap((r,i)=>r[2]===c?[i]:[])
 const starts=where(11),end=where(13),on=where(12)
 const frames=[],used=new Set()
 for(let j=0;j<starts.length;j++){
  let i=starts[j],limit=starts[j+1]??clock.length
  let b=on.filter(t=>t>i&&t<limit),e=end.filter(t=>t>i&&t<limit)
  if(b.length!==1||e.length!==1||e[0]<=b[0])continue
  const target=clock.slice(i+1,b[0]).filter(r=>r[2]>=1&&r[2]<=K)
  const flashes=clock.slice(b[0]+1,e[0]).filter(r=>r[2]>=1&&r[2]<=K)
  const digits=flashes.map(r=>r[2]),ticks=flashes.map(r=>r[1]), y=target.length===1?target[0][2]:null
  const strict=y!==null&&b[0]-i===2&&e[0]-b[0]===digits.length+1
  let valid=digits.length===10*K,adj=0
  for(let l=0;l<digits.length;l+=K){
   if(count(digits.slice(l,l+K))!==K)valid=false
   if(l>0&&digits[l-1]===digits[l])adj++
  }
  const slots=[]
  if(valid&&y!==null)for(let l=0;l<digits.length;l+=K)slots.push(digits.slice(l,l+K).indexOf(y))
  for(let k=i;k<=e[0];k++)used.add(k)
  frames.push({g,person,K,id,index:j,start:clock[i][1],cue:target[0]?.[1]??null,
    stim:clock[b[0]][1],end:clock[e[0]][1],strict,y,flashes:digits.length,digits,ticks,
    valid,adj,slots,word:digits.join(''),path:slots.join('')})
 }
 return {id,path,g,person,K,bytes,n,C,m,frames,start:starts.length,end:end.length,on:on.length,
   spare:clock.filter((r,i)=>!used.has(i)),complete:frames.filter(f=>f.valid&&f.strict)}
}
function matchClock(x,row) {
 const {frames:w}=x
 const bins=w.flatMap(u=>u.ticks)
 const value=w.flatMap(u=>u.digits.map(d=>u.y===null?-1:+(u.y===d)))
 const underFirst=w.flatMap(u=>u.digits.map(d=>+(u.digits[0]===d)))
 const exact=row.n===bins.length&&row.explicit
 const off=exact?bins.map((t,i)=>t-row.sample[i]):[]
 return {comparable:+exact,events:bins.length,rows:row.n,delta:off.length&&count(off)===1?off[0]:null,
   exact:off.filter(o=>!o).length,plus:off.filter(o=>o===1).length,minus:off.filter(o=>o===-1).length,
   labels:exact?value.filter((y,i)=>y>=0&&row.y[i]===y).length:0,
   ifFirst:exact?underFirst.filter((y,i)=>row.y[i]===y).length:0,
   ifFirstBlocks:exact?sum(w.map(z=>+(z.y===z.digits[0]))):0}
}
function nativeTable(files,study){
 const all=files.flatMap(x=>x.complete),g=files[0].g,K=files[0].K
 const per=group(all,z=>z.person)
 const obs=group(all,z=>z.word)
 let within=0,across=0,equalPairs=0,crossPairs=0,consistent=0
 for(const a of per.values()){
  if(count(a.map(v=>v.word))===1)consistent++
  for(const u of group(a,z=>z.word).values()){
   within+=u.length>1?u.length:0
   equalPairs+=u.length*(u.length-1)/2
   const others=obs.get(u[0].word).length-u.length
   if(others)across+=u.length
   crossPairs+=u.length*others/2
  }
 }
 const tot=f=>sum(files.map(f))
 const spare=files.flatMap(x=>x.spare.map(r=>r[2]))
 const base={study,g,K,files:files.length,people:count(files.map(x=>x.person)),triggers:tot(x=>x.m),
    marker11:tot(x=>x.start),marker12:tot(x=>x.on),marker13:tot(x=>x.end),
    framed:tot(x=>x.frames.length),strict:tot(x=>x.frames.filter(z=>z.strict).length),
    ten_permutations:tot(x=>x.frames.filter(z=>z.valid).length),usable:all.length,
    other:spare.length,extra15:spare.filter(x=>x===15).length,
    extra_digit:spare.filter(x=>x>0&&x<=K).length,
    different:obs.size,constant_persons:consistent,all_commands:[...per.values()].filter(a=>count(a.map(v=>v.y))===K).length,
    within,across,equalPairs,crossPairs,adjacent:sum(all.map(x=>x.adj)),boundaries:9*all.length,
    first_target:sum(all.map(z=>+(z.y===z.digits[0])))}
 const transitions=Array(K).fill(0)
 for(const {digits:d} of all)for(let j=K;j<d.length;j+=K)transitions[d.slice(j,j+K).indexOf(d[j-1])]++
 return {...base,...Object.fromEntries(transitions.map((v,i)=>['previous_in_'+(i+1),v]))}
}
function matchSum(files,deriv,study,pair) {
 const g=files[0].g
 const pairs=files.map(x=>[x,deriv.filter(v=>pair(x,v))])
 const used=pairs.filter(([x,a])=>a.length===1)
 const rows=used.map(([x,a])=>matchClock(x,a[0]))
 const field=k=>sum(rows.map(y=>y[k]))
 return {study,g,native:files.length,derivative:deriv.length,paired:rows.length,
  distinct:count(used.map(([x,a])=>a[0].file)),comparable:field('comparable'),
  same_delta:rows.filter(r=>r.delta!==null).length,exact_files:rows.filter(r=>r.delta===0).length,
  events:field('events'),rows:field('rows'),exact_ticks:field('exact'),minus_one:field('minus'),
  plus_one:field('plus'),instructed_matches:field('labels'),first_matches:field('ifFirst')}
}
function acResults(all,events){
 let files=all.map(fromClock)
 assert(files.length===6&&files.every(z=>z.g==='AC'))
 const tables=events.filter(v=>v.g==='AC'&&v.n>=40)
 return {native:[nativeTable(files,'combined')],comparison:[matchSum(files,tables,'combined',(x,v)=>x.person===v.person)]}
}
export {manifest,checkedBytes,readMat,clockRecord,trainingData,fromClock,matchClock,matchSum,
 nativeTable,acResults,extract,getAC,acAudit}
if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url){
 const [sourceDir,eventDir]=process.argv.slice(2)
 const z=getAC(sourceDir)
 const tables=acResults(z,receipt(eventDir).map(readTable))
 tables.receipt=acAudit(z)
 for(let [key,rows] of Object.entries(tables)) {
  const prior=readFileSync(new URL('../results/S280/'+key+'.csv',import.meta.url),'utf8')
  assert(prior===csv(rows),'mismatch '+key)
 }
 console.log('Verified AC native, conversion and training receipt')
}
