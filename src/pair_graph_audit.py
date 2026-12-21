"""S127. Small-domain proof checks, machine-resolution controls and a failed onset prediction."""
from pathlib import Path
from itertools import product
from collections import Counter
import numpy as np
import pandas as pd
import sys
from pair_graph import graph,components,constant,analog,display,candidates,integer
from equal_packet_audit import queue
from native_signal import History

def literal(lengths,L,rows):
    M=len(lengths)
    code={};inverse={};multiplicity=Counter()
    for z in product(range(2),repeat=M):
        y=[];n=[];trajectory=[];parity=[]
        for j,m in enumerate(lengths):
            n.append(m);y.append(z[j])
            if j in rows:
                trajectory.append(queue(n,y,L))
                parity.extend(z[i]^z[j] for i in rows[j])
            n.append(m);y.append(1-z[j])
        tr=tuple(trajectory);p=tuple(parity)
        assert code.setdefault(tr,p)==p and inverse.setdefault(p,tr)==tr
        multiplicity[tr]+=1
    c=len(set(components(M,rows)))
    assert set(multiplicity.values())=={2**c}
    assert len(code)==2**(M-c)
    return c,2**M,len(code)

def exhaust():
    hist=Counter()
    for M in range(1,7):
        for L in range(2,9):
            for lengths in product([1,2,3],repeat=M):
                full=graph(lengths,L)
                take=[('all',full)]
                if full:
                    miss=tuple(full)[len(full)//2]
                    take.append(('central_missing',graph(lengths,L,[miss])))
                for label,rows in take:
                    c,assign,classes=literal(lengths,L,rows)
                    hist[M,L,label,c]+=1
    return pd.DataFrame([dict(M=m,L=L,observation=k,components=c,streams=v,assignments=v*(2**m),classes=v*(2**(m-c)))
                         for (m,L,k,c),v in sorted(hist.items())])

def production():
    rows=[]
    for n in range(1,152):
        L=750;q,r=divmod(L,n);h=q+int(r>0)
        for M in sorted({1,q,q+1,q+2,max(1,2*q),2*q+1,h+100}):
            g=graph([n]*M,L)
            count=len(set(components(M,g)))
            assert count==constant(M,n,L)
            rows.append(dict(length=n,pairs=M,observations=len(g),components=count,
                original_onset_test=bool(r>0 and M==q+2),original_failed=bool(r>0 and M==q+2 and count!=1)))
    return pd.DataFrame(rows)

def deletion():
    rows=[]
    for n in (100,125,150,151):
        for miss in [-1]+list(graph([n]*20,750)):
            g=graph([n]*20,750,[miss])
            labels=components(20,g)
            rows.append(dict(length=n,omitted_pair=miss+1,observations=len(g),components=len(set(labels)),
                             attached_to_first=labels.count(0)))
    return pd.DataFrame(rows)

def simulate(lengths,L,seed):
    rng=np.random.default_rng(seed)
    packets=[rng.normal(size=(2,n)) for n in lengths]
    M=len(packets)
    actual=rng.integers(2,size=M)
    device=History(length=L)
    levels={}
    for j,(pair,sign) in enumerate(zip(packets,actual,strict=True)):
        device.observe(sign,pair[0])
        if len(device.samples[1-sign])==L:
            mu,sd=device.affine()
            levels[j]=2047.5+54.6*(pair[1][0]-mu)/sd
        device.observe(1-sign,pair[1])
    full=graph(lengths,L);central=tuple(full)[len(full)//2]
    images={j:candidates(packets,L,j,r) for j,r in full.items()}
    results=[]
    true_id=sum(int(z^actual[0])<<i for i,z in enumerate(actual[1:]))
    for missing in [False,True]:
        rows=graph(lengths,L,[central] if missing else [])
        estimates={}
        residual=[];calibration=[]
        for j,older in rows.items():
            deltas={r:abs(w-levels[j]) for r,w in images[j].items()}
            best=min(deltas,key=deltas.get)
            residual.append(deltas[best])
            calibration.append(len([w for w in images[j].values() if display(w)==display(levels[j])]))
            estimates[j]=best
        labels,pred=analog(M,rows,estimates)
        assert labels==components(M,rows)
        failures=sum(int((actual[i]^actual[p])!=z) for i,(p,z) in enumerate(zip(labels,pred,strict=True)))
        words,k,wordset=integer(M,rows,images,{j:display(levels[j]) for j in rows})
        excluded=int(not bool((wordset>>true_id)&1))
        c=len(set(labels))
        results.append(dict(length=lengths[0],missing=missing,count=1,observations=len(rows),components=c,
            analog_attached=labels.count(0),analog_errors=failures,analog_unique=int(c==1),max_error=max(residual),
            integer_attached=k,integer_excluded=excluded,integer_full=int(words==1),
            ambiguous_readings=sum(n>1 for n in calibration),integer_assignments=words,
            integer_uncertainty=np.log2(words) if words>0 else np.nan,
            excess_digital=np.log2(words)-c+1 if words>0 else np.nan))
    return results

def run(dest):
    dest.mkdir(parents=True,exist_ok=True)
    t=exhaust()
    t.to_csv(dest/'exhaustive.csv',index=False)
    print(t.groupby('observation')[['streams','assignments','classes']].sum().to_string())
    a=production();a.to_csv(dest/'constant.csv',index=False)
    print('earlier predicted onset',a.original_onset_test.sum(),'failures',a.original_failed.sum())
    z=deletion();z.to_csv(dest/'omissions.csv',index=False)
    print(z.groupby(['length','components']).size().unstack().fillna(0).to_string())
    seeds=iter(np.random.SeedSequence(127).spawn(256))
    p=pd.DataFrame([r for n in (100,125,150,151) for i in range(64)
                    for r in simulate([n]*20,750,next(seeds))])
    group=p.groupby(['length','missing'])
    oper={v:('sum' if v in ('count','analog_errors','analog_unique','integer_excluded','integer_full',
              'ambiguous_readings','observations') else 'max' if v=='max_error' else 'mean') for v in p.columns[2:]}
    summary=group.agg(oper)
    summary.to_csv(dest/'synthetic.csv')
    print(summary.round(5).to_string())
    assert p.analog_errors.sum()==0 and p.integer_excluded.sum()==0
if __name__=='__main__':run(Path(sys.argv[1]))
