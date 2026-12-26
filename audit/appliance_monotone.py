"""S281d. Certify overlaps under unknown increasing changes of channel units.

For each sample interval i take the vector sign(x[i+1] - x[i]). Comparisons
are exact on the source types and have a separate tie state. Hashing selected
coordinates only shortlists alignments. Expand a diagonal to *all* long paths
of identical sign vectors; this is necessary for a strict pointwise monotone
transfer. A maximal matching path with inconsistent ranks can still contain
shorter monotone subpaths. Report such paths rather than discard them.
"""
from collections import defaultdict,Counter
from pathlib import Path
from functools import lru_cache
import json,sys
import numpy as np
from appliance import ROOT,load_records,streams,write_tables
from appliance_segments import L,catalog,reference,measured,diagonals

def sign_key(x,l=L):
    n=len(x)-l+1
    if l<2:raise ValueError('need a difference')
    if n<=0:return np.empty(0,dtype=np.uint64)
    # Sample eight channels at sixteen spaced offsets without projecting
    # across channels. Every exact match gives the same unsigned hash.
    code=np.zeros(len(x)-1,dtype=np.uint64)
    for j in np.linspace(0,x.shape[1]-1,min(8,x.shape[1]),dtype=int):
        a,b=x[:-1,j],x[1:,j]
        code=3*code+(a<b)+2*(a>b).astype('u8')
    h=np.zeros(n,dtype=np.uint64)
    for t in np.linspace(0,l-2,16,dtype=int):
        h*=np.uint64(4294967311)
        h+=code[t:t+n]
    return h

def paths(x,y,d,l=L):
    a=max(0,-d);b=min(len(x),len(y)-d)
    if b-a<2*l-1:return
    u=x[a:b];v=y[a+d:b+d]
    same=((u[1:]<u[:-1])==(v[1:]<v[:-1])) & ((u[1:]>u[:-1])==(v[1:]>v[:-1]))
    edges=np.diff(np.r_[False,same.all(1),False])
    for i,j in np.flatnonzero(edges).reshape(-1,2):
        if j-i+1>=2*l-1:yield int(a+i),int(a+i+d),int(j-i+1)

def increasing(x,y):
    for a,b in zip(x.T,y.T):
        order=a.argsort()
        p=a[order];q=b[order]
        if not np.all((p[1:]>p[:-1])==(q[1:]>q[:-1])) or np.any(q[1:]<q[:-1]):
            return False
    return True

def transfer(x,y):
    if np.array_equal(x.astype('f8'),y.astype('f8')):return 'identical'
    for u,v,name in [(x,y,'forward'),(y,x,'backward')]:
        if v.dtype=='<f4' and np.array_equal((u.astype('f8')*.04883).astype('f4'),v):
            if increasing(u,v):return name
            return name+'_ties'
    return 'strict' if increasing(x,y) else 'inconsistent'

def bounds(x,y):
    """Endpoint bounds. Use an interior candidate to avoid halfway parity."""
    if y.dtype!='<f4' or not np.array_equal(np.sign(x),np.sign(y)):raise ValueError
    m=x!=0
    if not m.any():raise ValueError('unidentified scale')
    a=np.abs(x[m].astype('f8'));u=np.abs(y[m])
    left=(np.nextafter(u,np.float32(-np.inf)).astype('f8')+u)/(2*a)
    right=(np.nextafter(u,np.float32(np.inf)).astype('f8')+u)/(2*a)
    return float(left.max()),float(right.min())

def shortest_decimal(lo,hi):
    # Prefer first interior point with the shortest decimal expansion.
    for n in range(16):
        v=(np.floor(lo*10**n)+1)/10**n
        if lo<v<hi:return float(v)
    raise ValueError('no decimal in interval')

def scan(base,private):
    rows={reference(r):r for r in catalog()if reference(r)}
    assert len(rows)==4344
    @lru_cache(maxsize=5)
    def get(i):
        return measured(base,rows[i])
    matches=[];counts=[];scale=[]
    for c in (25,31):
        names=[s for s in sorted(rows)if (25 if s.startswith('AC')else 31)==c]
        seq=[sign_key(get(i))for i in names]
        diag=diagonals(seq)
        print('sign candidates',c,len(diag),flush=True)
        del seq
        counts.append(dict(channels=c,arrays=len(names),pairs=len(names)*(len(names)-1)//2,
                           offsets=len(diag),anchor=L,guarantee=2*L-1))
        for a,b,d in diag:
            i,j=names[a],names[b]
            x,y=get(i),get(j)
            for t,u,n in paths(x,y,d):
                w,v=x[t:t+n],y[u:u+n]
                kind=transfer(w,v)
                matches.append(dict(i=i,j=j,p=t,q=u,n=n,kind=kind))
                if i.startswith('TV') and i[4]=='C' and j[4]=='L' and i[:4]==j[:4]:
                    lo,hi=bounds(w,v)
                    scale.append((j,t,n,lo,hi,w.size))
    private.mkdir(parents=True,exist_ok=True)
    (private/'rank_paths.json').write_text(json.dumps(matches,separators=(',',':')))
    groups=defaultdict(list)
    for z in matches:
        i,j=z['i'],z['j']
        groups[i[:2],j[:2],i[4],j[4],int(i[:4]==j[:4]),z['kind']].append(z)
    out=[]
    for (g,h,a,b,same,k),v in sorted(groups.items()):
        out.append(dict(group_a=g,group_b=h,phase_a=a,phase_b=b,same_record_id=same,transform=k,
              pairs=len({(z['i'],z['j'])for z in v}),paths=len(v),ticks=sum(z['n']for z in v)))
    assert len(scale)==50
    scale.sort()
    lo,hi=scale[0][3:5]
    fixed=shortest_decimal(lo,hi)
    summary=[]
    for label,group in [('first',scale[:1]),('others',scale[1:]),('all',scale)]:
        low=max(v[3]for v in group);high=min(v[4]for v in group)
        perfect=0
        for i,t,n,_,_,N in group:
            x=get(i[:4]+'C00')[t:t+n]
            y=get(i)
            assert x.shape==y.shape and x.size==N
            perfect+=int(np.count_nonzero((x.astype(float)*fixed).astype('f4')==y))
        summary.append(dict(part=label,splits=len(group),samples=sum(v[2]for v in group),
                 scale_low=low,scale_high=high,first_decimal=fixed,interior=int(low<fixed<high),
                 comparisons=sum(v[-1]for v in group),confirmed=perfect))
    write_tables(ROOT/'results/S281',dict(monotone_scan=counts,monotone_matches=out,scale=summary))

def clock(v,kind='clock'):
    a=np.zeros(v['source'][3],dtype=np.uint8)
    for _,t,b in v[kind]:a[t]=b
    return a

def clocks(data):
    count=defaultdict(Counter);sets=[];loci=[]
    for g in ['AC','TV','EL']:
        src=data[g]
        for c in src['combined']:
            key=c['source'][0]
            parts=sorted((v for v in src['units'] if v['source'][0][:5]==key[:4]+'L'),
                         key=lambda v:v['source'][0])
            if not parts:continue
            whole=clock(c)
            starts={v['id']:v['positions'][0]for v in src['placement'] if len(v['positions'])==1}
            pos=0
            for v in parts:
                i=v['source'][0];n=v['source'][3]
                start=starts.get(i,pos)
                if g!='TV':assert i in starts
                if g in ('AC','TV'):assert start==pos
                y=whole[start:start+n]
                assert len(y)==n
                for kind in (['clock','auxiliary'] if g=='AC'else ['clock']):
                    x=clock(v,kind)
                    for delta in ([0,350]if g=='AC'and kind=='clock'else[0]):
                        u=x[delta:];w=y[:n-delta]
                        freqs=np.bincount(256*u.astype(int)+w)
                        for k in np.flatnonzero(freqs):
                            count[g,kind,delta][divmod(int(k),256)]+=int(freqs[k])
                        loci.append((g,kind,delta,len(u),n-len(u),np.count_nonzero(x[:delta])+np.count_nonzero(y[n-delta:]),
                                     int(np.array_equal(u,w)),np.count_nonzero(u!=w),np.count_nonzero((u!=w)&(u!=0)&(w!=0))))
                pos+=n
            if g in ('AC','TV'):assert pos==len(whole)
            sets.append((g,len(parts),int(pos==len(whole)),pos,len(whole)))
    pairs=[];checks=[];represented=[]
    for (g,kind,lag),v in sorted(count.items()):
        vals=np.array([a[3:]for a in loci if a[:3]==(g,kind,lag)])
        a,b,c,d,e,f=vals.sum(0)
        assert a==sum(v.values())
        line=dict(g=g,stream=kind,lag=lag)
        checks.append(dict(**line,files=len(vals),samples=a,trim_each=b,nonzero_trimmed=c,
                           exact_files=d,conflicts=e,nonzero_both_different=f))
        for (x,y),n in sorted(v.items()):pairs.append(dict(**line,split_code=x,combined_code=y,count=n))
    for g in ['AC','TV','EL']:
        w=np.array([a[1:]for a in sets if a[0]==g])
        a,b,c,d=w.sum(0)
        represented.append(dict(g=g,groups=len(w),parts=a,full_coverage=b,part_samples=c,combined_samples=d))
    return dict(clock_agreement=checks,clock_pairs=pairs,concatenation=represented)

if __name__=='__main__':
    base=Path(sys.argv[1])
    if 'clocks' in sys.argv:write_tables(ROOT/'results/S281',clocks(load_records(base/'s281')))
    else:scan(base/'ms',base/'s281c')
