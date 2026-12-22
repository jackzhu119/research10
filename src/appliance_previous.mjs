import {readFileSync} from 'node:fs'
import {pathToFileURL} from 'node:url'
import {assert,sum,count,mean,group,readTable,receipt,csv} from './appliance_tables.mjs'
import {digest} from './portable_archive.mjs'
import {manifest,checkedBytes,extract,fromClock,nativeTable,matchSum} from './appliance_mat_native.mjs'
import {stats,holm} from './participant_stats.mjs'

// S280b. Identity of the preceding symbol anywhere in the next permutation.
// Completeness and digit validity use independent checks. Include an explicit
// sensitivity analysis for strict frames with no auxiliary markers.
function usable(x,mode){
 return {...x,complete:mode==='strict'?x.complete:x.frames.filter(u=>u.valid&&u.y!==null)}
}
function residue(first,a){
 const allowed=Array.from({length:a.length},(_,i)=>i+1).filter(x=>x!==first)
 return a.filter(v=>v!==first).map(v=>allowed.indexOf(v)+1).join('')
}
function boundary(frames) {
 const places=[0,0,0,0],initial=[],patterns=[]
 for(let u of frames){
  assert(u.K===4&&u.valid&&u.y!==null)
  const d=u.digits
  initial.push([u.y,d[0]===u.y?residue(u.y,d.slice(0,4)):'not_first'])
  for(let p=4;p<d.length;p+=4){
   const last=d[p-1],a=d.slice(p,p+4),j=a.indexOf(last)
   places[j]++
   patterns.push([last,j+1,residue(last,a)])
  }
 }
 // An adjacency assigns zero mass under both repaired laws.
 const invalid=places[0]!==0||!sum(places)
 const bits=invalid?null:(places[1]*Math.log2(1.5)+(places[2]+places[3])*Math.log2(.75))/sum(places)
 return {places,initial,patterns,bits}
}
function previousCheck(files,events) {
 const tests=[],native=[],conversion=[],residual=[],initial=[],scores=[],checks=[]
 for(const [g,x] of group(files,z=>z.g)){
  const long=events.filter(v=>v.g===g&&v.n>10*v.K)
  conversion.push(matchSum(x,long,'combined',(file,row)=>row.person===file.person))
  checks.push({g,people:x.length,only_start_absent:sum(x.map(v=>v.on-v.start)),
     authenticated_events:sum(x.flatMap(v=>v.frames.map(u=>u.flashes))),
     one_command:sum(x.flatMap(v=>v.frames.map(u=>+(u.y!==null)))),
     nonstrict:sum(x.map(v=>v.frames.filter(u=>!u.strict).length)),
     good_nonstrict:sum(x.map(v=>v.frames.filter(u=>u.valid&&!u.strict&&u.y!==null).length)),
     auxiliary_25:sum(x.map(v=>v.count25??0)),
     outside_digit:sum(x.map(v=>v.spare.filter(r=>r[2]>=1&&r[2]<=v.K).length)),
     files_single_spare_digit:x.filter(v=>v.spare.length&&v.spare.every(r=>r[2]>=1&&r[2]<=v.K)&&count(v.spare.map(r=>r[2]))===1).length})
  for(const mode of ['all_valid','strict']){
   const w=x.map(z=>usable(z,mode))
   native.push(nativeTable(w,mode))
   const all=boundary(w.flatMap(z=>z.complete))
   const people=w.filter(y=>y.complete.length).map(y=>boundary(y.complete))
   const val=people.map(q=>q.bits)
   const valid=val.length>0&&!val.includes(null)
   scores.push({g,mode,people:people.length,adjacent:all.places[0],transitions:sum(all.places),
    second_given_boundary:all.places[1]/sum(all.places),unit_mean_bits:all.bits,
    person_mean_bits:valid?mean(val):null,positive:val.filter(x=>x>0).length})
   if(mode==='strict')continue
   if(['DL','EL'].includes(g)&&valid)tests.push({g,comparison:'fixed_swap_over_redraw',...stats(val,280)})
   for(let k of ['123','132','213','231','312','321','not_first']){
    if(k!=='not_first')for(let j=1;j<=4;j++)for(let v=1;v<=4;v++){
     const choose=all.patterns.filter(([a,b])=>a===v&&b===j)
     residual.push({g,previous:v,slot:j,others:k,n:choose.filter(t=>t[2]===k).length,total:choose.length})
    }
    for(let v=1;v<=4;v++){
     const chosen=all.initial.filter(t=>t[0]===v)
     initial.push({g,cue:v,others:k,n:chosen.filter(t=>t[1]===k).length,total:chosen.length})
    }
   }
  }
 }
 assert(tests.length===2)
 return {native,conversion,checks,initial,residual,scores,tests:holm(tests)}
}
function verifyCombined(g,entries){
 const list=entries.map(e=>e.source)
 return {g,records:list.length,bytes:sum(list.map(r=>r[2])),samples:sum(list.map(r=>r[3])),
  clocks:sum(list.map(r=>r[5])),bins:sum(list.map(r=>r[6])),
  means:sum(list.map(r=>r[4]*r[6])),omitted_tail_samples:sum(list.map(r=>r[7])),
  series_digest:digest(entries.map(z=>z.hash).join('\n'))}
}
function unpacked(z){
 const y={...z,source:z.source.slice(),bins:[]}
 y.source[6]=0
 return {...fromClock(y),count25:y.clock.filter(v=>v[2]===25).length}
}
function s280b(entries,events){
 const types=['DL','EL','TV']
 return {...previousCheck(types.flatMap(g=>entries[g].map(unpacked)),events),
         receipt:types.map(g=>verifyCombined(g,entries[g]))}
}
function combinedSources(base,groups=['DL','EL','TV']){
 const loadOne=r=>{
  const {source,clock,bins}=extract(checkedBytes(base,r),r,true)
  return {source,clock,hash:digest(JSON.stringify({source,clock,bins}))}
 }
 return Object.fromEntries(groups.map(g=>[g,manifest(g,/_Training\.mat$/).map(loadOne)]))
}
export {combinedSources,boundary,residue,usable,unpacked,previousCheck,s280b}
if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url){
 const [base,clockDir]=process.argv.slice(2)
 const data=s280b(combinedSources(base),receipt(clockDir).map(readTable))
 for(let [k,v] of Object.entries(data)){
  const a=readFileSync(new URL('../results/S280/'+k+'_combined.csv',import.meta.url),'utf8').trim().split(/[,\n]/)
  const b=csv(v).trim().split(/[,\n]/)
  assert(a.length===b.length&&a.every((x,i)=>x===b[i]||(x!==''&&b[i]!==''&&Math.abs(Number(x)-Number(b[i]))<1e-11)),k)
 }
 console.log('Verified native combined clocks and order profiles')
}
