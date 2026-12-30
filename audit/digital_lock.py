"""S675/676. No assessment label enters the fitted bank or output-only alert."""
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np,pandas as pd
from digital_source import (PANEL,BASE,ROOT,REST,EXTRA,roster,subject,files,aggregate,tab,save,target,MOTOR)
from power_lock import HEADS,Fitted,FORECAST,FAULT,inspect,six,PROJ,measured
from fallback_bank import Bank,CHANNELS,TAGS,WIDTH
from cue_check import direction

NOM=BASE/'s675nomination'
FALL=BASE/'s676pred'
BANK=BASE/'s676bank'
AUDIT=['switch','bank','aligned','quantized','quantized_aligned','original']
METHODS=['bank','aligned','conditional','spline','intact']


def seal_check(g):
    ref=pd.read_csv(ROOT/'results/S675/input.csv').set_index('panel').loc[g]
    assert aggregate(files(g))=={k:ref[k]for k in ['files','size','sha256']}
    if g!='WBCIC_3C':
        for n in [664,665,666]:inspect(g,n)


def savebank(name,bank):
    payload=bank.serialize()
    name.parent.mkdir(exist_ok=True,parents=True)
    with name.with_suffix('.tmp').open('wb')as f:f.write(payload)
    name.with_suffix('.tmp').replace(name)
    fresh=Bank.restore(name.read_bytes())
    assert fresh.serialize()==payload
    return fresh,len(payload)


def participant(job):
    g,early,k=job
    a=subject(early)
    y=target(early)
    z=subject(k)
    with np.load(REST/(k+'.npz'))as t:
        window=t['native'];fresh=t['direct']
        assert tuple(t['sites'])==CHANNELS
    alerts=[];outputs=[];scores=[];quality=[];margin=[]
    for j,kind in enumerate(HEADS):
        model=Fitted(a['x'],y,a['quiet'],kind)
        # Binary-only observable, before any task inputs.
        stop=model.score(window)
        vote=direction(stop>0)
        assert vote==np.sign((stop>0).sum()-5)
        outputs.append(stop>0);alerts.append(vote)
        margin.append(stop)
        b=Bank.fit(a['x'],y,CHANNELS,kind,a['quiet'])
        raw,size=savebank(BANK/f'{k}-{kind}.npz',b.compact(False,False))
        aligned,extended=savebank(BANK/f'{k}-{kind}-aligned.npz',b.compact(True,False))
        small=b.compact(True,True)
        assert raw.coefficients.size==WIDTH[kind]*7 and aligned.anchor.size==7*15
        np.testing.assert_array_equal(aligned.coefficients,raw.coefficients)
        full=model.score(z['x'])
        v=[];err=[];flips=[]
        for s,names in enumerate(TAGS):
            x=z['direct'][s]
            v0=raw.score(x,names)
            v1=aligned.score(x,names,fresh[s])
            v2=small.score(x,names)
            v3=small.score(x,names,fresh[s])
            before=measured(a['quiet'],PROJ[s])
            gold=Fitted(a['direct'][s],y,before,kind)
            r0=gold.score(x)
            r1=gold.align(fresh[s],x)
            if g!='WBCIC_3C':
                with np.load(FORECAST/(k+'.npz'))as q,np.load(FAULT/(k+'.npz'))as m:
                    assert list(q['heads'])==list(m['heads'])==list(HEADS)
                    assert m['methods'].tolist()==['conditional','mean','spline','refit']
                    existing=q['raw'][j,0]
                    cond,_,spline,archive=m['scores'][j,s]
            else:
                other,_,_=six(model,kind,a,z,y,s)
                cond,_,spline,archive=other
                existing=full
            v.append([v0,v1,cond,spline,full])
            checks=[(v0,archive),(v0,r0),(v1,r1),(v2,v0),(v3,v1),(full,existing)]
            err.append([np.max(abs(left-right))for left,right in checks])
            flips.append([np.count_nonzero((left>0)!=(right>0))for left,right in checks])
        scores.append(v)
        errors=np.max(err,axis=0);changed=np.sum(flips,axis=0)
        for u,name in enumerate(AUDIT):
            if not name.startswith('quantized'):
                assert errors[u]<1.e-6 and not changed[u],(k,kind,name,errors[u],changed[u])
            quality.append(dict(panel=g,head=kind,check=name,decisions=len(full)*(7 if u!=5 else 1),
                     worst=errors[u],flips=changed[u]if u!=5 else changed[u]//7,
                     bank_scalars=raw.coefficients.size,extra=aligned.anchor.size,bank_file_bytes=size,
                     aligned_file_bytes=extended))
    z=np.array(scores)
    assert z.shape==(2,7,len(METHODS),len(full))
    assert np.all(z[:,:,4]==z[:,:1,4])and np.isfinite(z).all()
    save(NOM/(k+'.npz'),heads=HEADS,bits=outputs,nomination=alerts,quiet=margin,task=z[:,0,4])
    save(FALL/(k+'.npz'),heads=HEADS,scores=z,methods=METHODS,tags=TAGS)
    return quality


def artifacts(g,n):
    keys=[k for _,k in roster(g)]
    if n==675:return [NOM/(k+'.npz')for k in keys]
    return [FALL/(k+'.npz')for k in keys]+[BANK/f'{k}-{h}{s}.npz'for k in keys for h in HEADS for s in ('','-aligned')]


def main(workers):
    jobs=[]
    for g in PANEL:
        seal_check(g)
        jobs.extend((g,a,b)for a,b in roster(g))
    with ProcessPoolExecutor(workers)as ex:
        rows=[q for group in ex.map(participant,jobs)for q in group]
    t=pd.DataFrame(rows)
    assert len(jobs)==121
    tab(676,'verification',t.groupby(['panel','head','check']).agg({
        k:'sum'if k in ['decisions','flips']else'max'for k in t.columns[3:]}).reset_index())
    for n in (675,676):
        tab(n,'seal',[dict(panel=g,people=len(roster(g)),**aggregate(artifacts(g,n)))for g in PANEL])


if __name__=='__main__':
    if sys.argv[1]=='check':
        for g in PANEL:
            for a,b in roster(g):
                if (REST/(b+'.npz')).exists():
                    tests=participant((g,a,b))
                    print(g,len(tests),max(t['worst']for t in tests),sum(t['flips']for t in tests))
                    break
    elif sys.argv[1]=='seal':main(int(sys.argv[2]))
    else:raise ValueError()
