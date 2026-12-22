import {readFileSync} from 'node:fs'
import {pathToFileURL} from 'node:url'
import {readTable,group,frequencies,mean,sum,assert,csv,receipt} from './appliance_tables.mjs'
import {stats,holm} from './participant_stats.mjs'
// S278. A model for presentations, not an identification of implementation.
function* permutations(w){
  if(!w.length){yield [];return}
  for(let j=0;j<w.length;j++) {
    for(let y of permutations([...w.slice(0,j),...w.slice(j+1)])) yield [w[j],...y]
  }
}
function law(K,lambda){
  assert(lambda.length===K-1 && lambda.every(v=>v>=0) && Math.abs(sum(lambda)-1)<1e-12)
  // Whenever the first proposed option equals the last previous one,
  // exchange it with position j. Each allowable full result has itself
  // as a preimage and exactly one extra possible preimage by the inverse swap.
  // Conditional on the target not being last, its chance of moving
  // from j to the first position is lambda_j / (K*(K-1)).
  return Array.from({length:K},(_,i)=>Array.from({length:K},(_,j)=>
    i===K-1 ? j===0?0:(1+lambda[j-1])/K
            : j===0?1/(K-1):1/K-lambda[j-1]/(K*(K-1))))
}
function rules(K) {
  const other=Array(K-1).fill(0)
  other[0]=1
  return [law(K,other),law(K,Array(K-1).fill(1/(K-1)))]
}
function exact(){
  const rows=[]
  for(let K=3;K<=7;K++){
    const ways=[Array.from({length:K-1},(_,j)=>+(j===0)),Array(K-1).fill(1),
                Array.from({length:K-1},(_,j)=>j+1)]
    for(let h=0;h<ways.length;h++){
      // Option zero is the last previous symbol. Enumerate every input
      // and every repair with integer multiplicity before computing rates.
      const w=ways[h],L=sum(w),M=law(K,w.map(v=>v/L))
      const f=new Map(),seen=Array.from({length:K},()=>Array(K).fill(0))
      function add(path,weight){
        const j=path.join('')
        f.set(j,(f.get(j)||0)+weight)
        for(let i=0;i<K;i++)seen[path[i]][i]+=weight
      }
      let n=0
      for(let p of permutations(Array.from({length:K},(_,i)=>i))){
        n++
        if(p[0])add(p,L)
        else for(let j=1;j<K;j++){
          const a=p.slice();[a[0],a[j]]=[a[j],a[0]]
          add(a,w[j-1])
        }
      }
      assert(f.size===n-n/K)
      for(let [v,s]of f)assert(v[0]!=='0' && s===L+w[v.indexOf('0')-1])
      let err=0
      for(let i=0;i<K;i++)for(let j=0;j<K;j++){
        err=Math.max(err,Math.abs(seen[i][j]/(L*n)-M[i?0:K-1][j]))
      }
      assert(err<1e-14)
      rows.push({K,repair:['second','uniform','increasing'][h],proposals:n,support:f.size,
                 mass:sum(Array.from(f.values())),expected:L*n,max_error:err})
    }
  }
  return rows
}
function collision(M,first){
  // Sum of squares of masses of length-10 words.
  let a=first.map(x=>x*x)
  for(let t=1;t<10;t++)a=a.map((_,j)=>sum(a.map((p,i)=>p*M[i][j]**2)))
  return sum(a)
}
function parts(row) {
  const {K,n,g,person,session,run,slots,sample}=row
  if(!row.explicit||row.mis||row.off||row.notOrdered||row.digit||n%(10*K)!==0)return []
  const length=n/(10*K),arr=[]
  for(let j=0;j<length;j++) {
    const s=slots.slice(j*10,(j+1)*10)
    const x=sample.slice(j*10*K,(j+1)*10*K)
    const gaps=x.slice(1).map((v,i)=>v-x[i])
    arr.push({g,K,person,session,run,index:j,source:length===1?'short':'long',s,
      word:s.join(''),between:j?x[0]-sample[j*10*K-1]:null,inside:Math.max(...gaps)})
  }
  return arr
}
function evalLaw(input){
  const data=input.map(readTable).sort((a,b)=>a.file<b.file?-1:a.file>b.file?1:0).flatMap(parts)
  const summary=[],counts=[],profile=[],tests=[]
  for(let [key,b]of group(data,v=>v.g+'/'+v.source)){
    const {K,g,source}=b[0], [M,N]=rules(K),k={cohort:g,source,K}
    const A=Array.from({length:K},()=>Array(K).fill(0))
    const rr=[]
    for(let v of b) {
      let bits=0,forbidden=0,alt=0,redraw=0
      for(let i=1;i<10;i++) {
        const a=v.s[i-1],z=v.s[i]
        A[a][z]++
        if(!M[a][z]){assert(N[a][z]===0);forbidden++;continue}
        bits+=Math.log2(M[a][z]/N[a][z])
        alt+=Math.log2(K*M[a][z])
        redraw+=Math.log2(K*N[a][z])
      }
      rr.push({person:v.person,bits:bits/9,forbidden,alt:alt/9,redraw:redraw/9})
    }
    const f=Array(K).fill(1/K),first=K===4?Array.from({length:K},(_,i)=>+(i===0)):f
    const firstSeen=Array.from({length:K},(_,j)=>b.filter(v=>v.s[0]===j).length)
    const byPerson=Array.from(group(rr,v=>v.person).values())
    const scores=byPerson.map(w=>mean(w.map(v=>v.bits)))
    const total=b.length,blocked=sum(rr.map(v=>v.forbidden))
    const pairs=total*(total-1)/2
    const gaps=b.filter(v=>v.between!==null).map(v=>v.between)
    const maxWithin=Math.max(...b.map(v=>v.inside))
    const pathFreq=frequencies(b.map(v=>v.word))
    const same=sum(Array.from(pathFreq.values(),n=>n*(n-1)/2))
    const denom=sum(A[K-1])
    summary.push({...k,people:scores.length,blocks:total,first_target:firstSeen[0],last_to_first:blocked,
      transitions:9*total,max_inside:maxWithin,min_between:gaps.length?Math.min(...gaps):null,
      between_not_longer:gaps.filter(v=>v<=maxWithin).length,from_last:denom,next_second:A[K-1][1],
      implied_second:K*A[K-1][1]/denom-1,matched:same,expected_swap:pairs*collision(M,first),
      expected_redraw:pairs*collision(N,first),expected_iid:pairs/K**10,
      bits_vs_redraw:mean(scores),raw_bits_vs_redraw:mean(rr.map(v=>v.bits)),
      swap_vs_iid:blocked?null:mean(rr.map(v=>v.alt)),redraw_vs_iid:blocked?null:mean(rr.map(v=>v.redraw))})
    for(let i=0;i<K;i++){
      for(let j=0;j<K;j++)counts.push({...k,from:i+1,to:j+1,n:A[i][j],rate:A[i][j]/sum(A[i]),
        second_swap:M[i][j],redraw:N[i][j]})
      profile.push({...k,slot:i+1,first_was:firstSeen[i],visits_from_last:A[K-1][i],
        lambda:i?K*A[K-1][i]/denom-1:null})
    }
    if(source==='long')tests.push({...k,...stats(scores)})
  }
  assert(tests.length===3)
  return {summary,counts,profile,tests:holm(tests),enumerations:exact()}
}
export {rules,law,parts,exact,permutations,collision,evalLaw}
if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url){
  const data=evalLaw(receipt(process.argv[2]))
  for(const [key,v] of Object.entries(data)) {
    const expect=readFileSync(new URL('../results/S278/'+key+'.csv',import.meta.url),'utf8')
    const a=expect.trim().split(/[,\n]/),b=csv(v).trim().split(/[,\n]/)
    assert(a.length===b.length&&a.every((r,i)=>r===b[i]||(r!==''&&b[i]!==''&&Math.abs(Number(r)-Number(b[i]))<1e-11)),key)
  }
  console.log('Verified',Object.keys(data).length,'S278 results')
}
