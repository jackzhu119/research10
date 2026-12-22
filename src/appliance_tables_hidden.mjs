import {readFileSync} from 'node:fs'
import {pathToFileURL} from 'node:url'
import {readTable,group,mean,sum,assert,csv,count,receipt} from './appliance_tables.mjs'
import {parts} from './appliance_order.mjs'
// S279. Recoverability up to renaming when display identity is unobserved.
// Each signature assigns one symbol to one position on each of ten passes.
// Different signatures can coexist in one order iff they never collide in
// any column. Color classes in the conflict graph therefore embed in tables:
// assign each signature its first position as its name, and assign any
// missing symbols bijectively to remaining positions on each pass. Hence the
// fewest tables equals the chromatic number. This does not assume that
// subjects actually shared any of those hypothetical tables.
function compatible(a,b) {
  assert(a.length===b.length)
  for(let i=0;i<a.length;i++)if(a[i]===b[i])return false
  return true
}
function complete(words,K) {
  assert(words.length>0&&words.length<=K)
  const a=Array(K).fill('')
  for(let w of words){
    assert(!a[+w[0]])
    a[+w[0]]=w
  }
  const missing=a.map((x,j)=>x?-1:j).filter(x=>x>=0)
  for(let j of missing)a[j]=String(j)
  for(let t=1;t<words[0].length;t++) {
    const rest=Array.from({length:K},(_,j)=>j).filter(j=>!words.some(w=>+w[t]===j))
    assert(rest.length===missing.length)
    missing.forEach((j,i)=>a[j]+=rest[i])
  }
  for(let t=0;t<words[0].length;t++)assert(count(a.map(w=>w[t]))===K)
  return a
}
function bounds(words,K) {
  const q=[...new Set(words)].sort(),n=q.length
  assert(n>0)
  const lower=Math.ceil(n/K)
  const first=count(q.map(w=>w[0]))
  if(first===1)return {n,lower:n,upper:n,partitions:1,groups:q.map(w=>[w])}
  const edges=q.map((s,i)=>q.map((v,j)=>i!==j&&!compatible(s,v)))
  const degree=edges.map(a=>sum(a.map(Number)))
  const ix=Array.from({length:n},(_,i)=>i).sort((i,j)=>degree[j]-degree[i]||i-j)
  const clique=[]
  const greedy=[]
  for(let i of ix) {
    if(clique.every(j=>edges[i][j]))clique.push(i)
    const h=greedy.find(v=>v.every(j=>!edges[i][j]))
    if(h)h.push(i)
    else greedy.push([i])
  }
  let low=Math.max(lower,clique.length)
  let bins=greedy,partitions=null
  if(n<=24){
    // Enumerate canonical unlabeled partitions in descending conflict degree.
    for(let m=low;m<=greedy.length;m++){
      let ways=0,work=[]
      function rec(i) {
        if(i===n){
          if(!ways)bins=work.map(v=>v.slice())
          ways++
          return
        }
        const j=ix[i]
        for(const group of work)if(group.length<K&&group.every(u=>!edges[u][j])){
          group.push(j);rec(i+1);group.pop()
        }
        if(work.length<m){work.push([j]);rec(i+1);work.pop()}
      }
      rec(0)
      if(ways){partitions=ways;low=m;break}
    }
  }
  const groups=bins.map(v=>v.map(i=>q[i]))
  assert(low<=groups.length && count(groups.flat())===n)
  groups.forEach(w=>complete(w,K))
  return {n,lower:low,upper:groups.length,partitions,groups}
}
function frequencyFit(train,w,i,j,mode) {
  const b=mode==='marginal'?train:train.filter(h=>h.s[i]===w.s[i])
  const counts=Array.from({length:w.K},(_,u)=>b.filter(x=>x.s[j]===u).length)
  const m=Math.max(...counts),truth=counts[w.s[j]]
  return {ok:truth===m?1/counts.filter(t=>t===m).length:0,missing:+!b.length}
}
function assess279(input) {
  const records=input.map(readTable).sort((a,b)=>a.file<b.file?-1:a.file>b.file?1:0).flatMap(parts)
  const graphs=[],decisions=[],transfer=[],coverage=[]
  for(const [key,z] of group(records,r=>r.g+'/'+r.source)){
    const {g,source,K}=z[0]
    const per=group(z,w=>w.person),master=bounds(z.map(v=>v.word),K)
    const by=[...per.values()].map(x=>bounds(x.map(r=>r.word),K))
    let full=0,noRepeat=0
    for(let one of by) {
      const all=one.groups.flat()
      if(one.upper===1&&one.n===K){
        full++
        noRepeat+=+all.every(x=>!x.includes(String(K-1)+'0'))
      }
    }
    const places=group(z,r=>r.word)
    graphs.push({cohort:g,source,K,people:per.size,blocks:z.length,distinct:master.n,
       lower:master.lower,upper:master.upper,optimal_partitions:master.partitions,
       single_person_orders:by.filter(q=>q.upper===1).length,
       complete_person_orders:full,no_boundary_repeat:noRepeat,
       person_distinct_min:Math.min(...by.map(q=>q.n)),person_distinct_max:Math.max(...by.map(q=>q.n)),
       person_lower_min:Math.min(...by.map(q=>q.lower)),person_upper_max:Math.max(...by.map(q=>q.upper)),
       cross_person_words:[...places.values()].filter(x=>count(x.map(q=>q.person))>1).length})
    if(g!=='AC'||source!=='long')continue
    for(const [person,rec] of per){
      assert(rec.length===50&&rec.every((x,j)=>x.index===j))
      const a=rec.slice(0,25),test=rec.slice(25)
      const c=bounds(a.map(v=>v.word),K),m=K-c.n
      const factorial=n=>n<2?1:n*factorial(n-1)
      const donors=z.filter(x=>x.person!==person&&x.index<25)
      coverage.push({known:c.n,compatible:c.upper===1,completions:c.upper===1?factorial(m)**9:0,
          held_seen:test.filter(v=>a.some(q=>q.word===v.word)).length,
          only_peer:test.filter(v=>donors.some(q=>q.word===v.word)).length})
      for(let x of test) {
        const s=z.filter(r=>r.person!==person&&r.index===x.index)
        transfer.push({person,peers:s.length,match:s.filter(v=>x.word===v.word).length,
              first_slot:frequencyFit(s,x,0,0,'marginal').ok})
        for(let i=0;i<9;i++)for(let j=i+1;j<10;j++){
          for(let mode of ['oracle','marginal','peers','uniform']){
            const r=mode==='uniform'?{ok:1/K,missing:0}:frequencyFit(mode==='peers'?donors:a,x,i,j,mode)
            decisions.push({person,mode,i,j,...r})
          }
        }
      }
    }
  }
  const scores=[]
  for(const [label,z]of group(decisions,r=>r.mode)){
    for(let cut of ['first','all']){
      const q=z.filter(r=>cut==='all'||!r.i)
      const paired=[...group(q,r=>r.person).values()].map(w=>mean(w.map(r=>r.ok)))
      scores.push({mode:label,input:cut,people:paired.length,queries:q.length,
           missing:sum(q.map(v=>v.missing)),accuracy:mean(paired),min:Math.min(...paired),max:Math.max(...paired)})
    }
  }
  return {graphs,scores,coverage:[{people:coverage.length,train:25,held:25,
     known_min:Math.min(...coverage.map(w=>w.known)),known_max:Math.max(...coverage.map(w=>w.known)),
     compatible:coverage.filter(v=>v.compatible).length,unique:coverage.filter(v=>v.completions===1).length,
     held_seen:sum(coverage.map(v=>v.held_seen)),held_peer_train:sum(coverage.map(v=>v.only_peer)),
     same_number_peer_matches:sum(transfer.map(r=>r.match)),same_number_checks:sum(transfer.map(r=>r.peers)),
     same_number_first_slot:mean(transfer.map(r=>r.first_slot))}]}
}
export {compatible,complete,bounds,frequencyFit,assess279}
if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url) {
  const q=assess279(receipt(process.argv[2]))
  for(const [key,v] of Object.entries(q)) {
    const expected=readFileSync(new URL('../results/S279/'+key+'.csv',import.meta.url),'utf8')
    assert(csv(v)===expected,key)
  }
  console.log('Verified S279 signatures, coverage and scores')
}
