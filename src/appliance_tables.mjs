import {readFileSync} from 'node:fs'
import {join} from 'node:path'
import {createHash} from 'node:crypto'
import {pathToFileURL} from 'node:url'
// S277c. Tables only. Never assume that a derivative file is a physical block.
const studies = {nm000204:['BS',6], nm000208:['DL',4], nm000213:['TV',4],
                 nm000222:['AC',4], nm000223:['EL',4]}
const sum = x => x.reduce((s,v)=>s+v,0)
const mean = x => x.length ? sum(x)/x.length : null
const count = x => new Set(x).size
const frequencies = x => {
  const m = new Map()
  for (let k of x) m.set(k,(m.get(k)||0)+1)
  return m
}
const group = (x,f) => {
  const m=new Map()
  for (const y of x) {
    const k=f(y)
    if (!m.has(k)) m.set(k,[])
    m.get(k).push(y)
  }
  return m
}
function assert(x,label='input') { if (!x) throw Error(label) }
function readTable([file,src]) {
  const id = file.split('/')[0], [g,K] = studies[id]
  const m = file.match(/sub-(\d+)_ses-(\d+)_task-p300_run-(\d+)_events\.tsv$/)
  assert(m,'name')
  const person=+m[1],session=+m[2],run=+m[3]
  const lines=src.trim().split(/\r?\n/)
  assert(lines.shift()==='onset\tduration\ttrial_type\tvalue\tsample','header')
  const t=lines.map(x=>x.split('\t'))
  assert(t.length && t.every(x=>x.length===5),'columns')
  const sample=t.map(x=>+x[4]),onsets=t.map(x=>+x[0])
  const y=t.map(x=>x[2]==='Target'?1:x[2]==='NonTarget'?0:-1)
  const n=y.length, explicit=!y.includes(-1)
  const digit=t.filter((x,i)=>y[i]>=0 && +x[3]!==y[i]+1).length
  const off=sample.filter((x,j)=>!Number.isInteger(x)||!Number.isFinite(onsets[j])||Math.abs(x-onsets[j]*500)>0.500001).length
  const gaps=sample.slice(1).map((v,i)=>v-sample[i])
  const notOrdered=gaps.filter(x=>x<=0).length
  const slots=[],mis=[]
  for(let j=0;explicit && j+K<=n;j+=K) {
    const z=y.slice(j,j+K)
    if(sum(z)===1)slots.push(z.indexOf(1))
    else {mis.push(j);slots.push(-1)}
  }
  const eligible=explicit && n===10*K && !mis.length && !off && !digit && !notOrdered
  const targets=y.filter(x=>x===1).length
  const other=y.filter(x=>x<0).length
  return {g,K,file,person,session,run,n,explicit,digit,off,notOrdered,targets,other,
          sample,gaps,slots,mis:mis.length,eligible,y,word:eligible?slots.join(''):null}
}
function bySize(all) {
  const sizes=[]
  for(let [k,w] of group(all,x=>[x.g,x.n,x.explicit].join('/'))) {
    const {g,n,explicit,K}=w[0]
    const total=f=>sum(w.map(f))
    sizes.push({cohort:g,K,rows:n,explicit,files:w.length,subjects:count(w.map(z=>z.person)),
        events:w.length*n,target:total(z=>z.targets),generic:total(z=>z.other),
        inconsistent_value:total(z=>z.digit),off_grid:total(z=>z.off),
        non_increasing:total(z=>z.notOrdered),packets:total(z=>z.slots.length),
        bad_packets:total(z=>z.mis),partial_rows:explicit?w.length*(n%K):0,
        clean_files:total(z=>+z.eligible)})
  }
  return sizes.sort((a,b)=>a.cohort.localeCompare(b.cohort)||a.rows-b.rows)
}
function scan(all) {
  const paths=[],positions=[],transitions=[]
  for(let [g,u] of group(all,x=>x.g)) {
    const K=u[0].K,w=u.filter(r=>r.eligible)
    const z=group(w,r=>r.word),p=group(w,r=>r.person)
    const within=sum(Array.from(p.values(),v=>v.filter(r=>v.some(q=>q!==r&&q.word===r.word)).length))
    const across=w.filter(v=>z.get(v.word).some(q=>q.person!==v.person)).length
    const a=Array.from({length:K},()=>Array(K).fill(0))
    for(let v of w)for(let i=1;i<10;i++)a[v.slots[i-1]][v.slots[i]]++
    const q=w.flatMap(v=>v.gaps)
    const f=frequencies(w.map(v=>v.word))
    const lag=w.flatMap(v=>v.slots.slice(1).map((j,i)=>j+K-v.slots[i]))
    const med=q.sort((x,y)=>x-y)
    paths.push({cohort:g,K,files:u.length,people:count(u.map(v=>v.person)),
       eligible:w.length,eligible_people:p.size,distinct:z.size,within,across,
       equal_pairs:sum(Array.from(f.values(),v=>v*(v-1)/2)),
       expected_pairs_iid:w.length*(w.length-1)/(2*K**10),
       repeat_slot:sum(a.map((v,i)=>v[i])),transitions:lag.length,
       adjacent:lag.filter(z=>z===1).length,one_gap:lag.filter(z=>z===2).length,
       min_ticks:med[0]??null,median_ticks:med[Math.floor(med.length/2)]??null,
       max_ticks:med.at(-1)??null})
    for(let i=0;i<K;i++) {
      for(let j=0;j<K;j++)transitions.push({cohort:g,K,from:i+1,to:j+1,n:a[i][j]})
      for(let j=0;j<10;j++)positions.push({cohort:g,K,pass:j+1,slot:i+1,n:w.filter(r=>r.slots[j]===i).length})
    }
  }
  return {paths,positions,transitions}
}
function csv(rows) {
  const key=Object.keys(rows[0])
  const quote=x=>{const s=String(x??'');return /[",\r\n]/.test(s)?'"'+s.replaceAll('"','""')+'"':s}
  return key.join(',')+'\n'+rows.map(w=>key.map(k=>quote(w[k])).join(',')+'\n').join('')
}
function summarize(input) {
  const all=input.map(readTable).sort((a,b)=>a.file<b.file?-1:a.file>b.file?1:0)
  assert(count(all.map(r=>r.file))===all.length,'duplicate names')
  return {sizes:bySize(all),...scan(all)}
}
function receipt(base) {
  const digest=b=>createHash('sha256').update(b).digest('hex')
  const records=readFileSync(new URL('../catalog/appliance_sources.csv',import.meta.url),'utf8').trim().split('\n').slice(1)
  const input=[]
  for(let line of records) {
    const fields=line.split(','), id=fields[1]
    const raw=readFileSync(join(base,id+'.csv'))
    assert(digest(raw)===fields.at(-1),'metadata digest')
    const n=input.length
    for(let row of raw.toString('utf8').trim().split('\n').slice(1)) {
      const a=row.split(',')
      if(!a[1].endsWith('_events.tsv')) continue
      assert(!a[1].includes('..')&&a[1].startsWith('sub-'))
      const src=readFileSync(join(base,id,a[1]))
      assert(src.length===+a[2]&&digest(src)===a.at(-1),'event digest')
      input.push([id+'/'+a[1],src.toString('utf8')])
    }
    assert(input.length-n===Number(fields[7]))
  }
  return input.sort((a,b)=>a[0]<b[0]?-1:a[0]>b[0]?1:0)
}
function main(base) {
  const input=receipt(base)
  const z=summarize(input)
  for(let [key,table]of Object.entries(z)){
    const archive=readFileSync(new URL('../results/S277/'+key+'.csv',import.meta.url),'utf8')
    const a=archive.trim().split('\n'),b=csv(table).trim().split('\n')
    assert(a.length===b.length&&a.every((v,i)=>v===b[i]),key)
  }
  console.log('Verified',input.length,'event tables and',Object.keys(z).length,'aggregates')
}
export {receipt,studies,readTable,bySize,scan,summarize,csv,group,frequencies,mean,sum,count,assert}
if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url)main(process.argv[2])
