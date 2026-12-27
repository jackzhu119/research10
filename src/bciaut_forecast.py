"""S551. Lock study forecasts from the non-Pz reference, before blind grouping."""
from concurrent.futures import ProcessPoolExecutor
import sys
import pandas as pd
import numpy as np
from first_order import BASE,ROOT,tab
from bciaut_parse import KEYS,VIEWS,check,name
from rotation_decomposition import save
from pair_exclusion import forecast,overlap
from typing_packets import digest

OUT=BASE/'s551out'
PHASES=['train','test']
JOBS=[(p,v) for p in range(1,16) for v in range(1,8)]


def reference(f,phase):
    with np.load(KEYS/f)as q:
        return {k[len(phase)+1:]:q[k]for k in q if k.startswith(phase+'_')}


def predict(job):
    p,v=job
    f=name(p,v)
    stats=[];bundle={}
    length=0
    for h,phase in enumerate(PHASES):
        ref=reference(f,phase)
        roles=ref['y'];g=ref['block'];clock=ref['clock']
        length+=len(g)
        part=np.random.default_rng([551,p,v,h]).integers(5,size=len(g))
        bundle[phase+'_event']=part
        for i in np.unique(g):
            x=g==i;t=clock[x];y=roles[x]
            if (t<0).any():raise ValueError('incomplete reference')
            for arm,width in [('whole',350),('prefix',300)]:
                for mode,span in [('observable',width-4),('any',width-1)]:
                    a=overlap(t,span)
                    r=forecast(y,a)
                    stats.append(dict(person=p,visit=v,part='pilot'if p==1 else'held',phase=phase,block=i,arm=arm,
                        match=mode,events=len(y),positives=y.sum(),**r))
    bundle['permutation']=np.random.default_rng([551,p,v,2]).permutation(length)
    save(OUT/'splits'/f,**bundle)
    return stats


def summarize(data):
    rows=[]
    for (stage,phase,arm,match),v in data.groupby(['part','phase','arm','match']):
        def apply(d):
            return [np.average(d[metric],weights=d[base])for metric,base in [('direct','pairs'),('chain','pairs'),('keep','events')]]
        means=np.mean([apply(d)for _,d in v.groupby(['person','visit'])],0)
        rows.append(dict(part=stage,phase=phase,arm=arm,match=match,people=v.person.nunique(),
                   visits=len(v.groupby(['person','visit'])),blocks=len(v),events=v.events.sum(),edges=v.edges.sum(),
                   pairs=v.pairs.sum(),direct=means[0],chain=means[1],retention=means[2]))
    return pd.DataFrame(rows)


def seal():
    return digest(list((OUT/'splits').glob('*.npz'))+[OUT/'forecast.csv'])


def verify():
    check('keys','signals')
    assert seal()==pd.read_csv(ROOT/'results/S551/seal.csv').iloc[0].to_dict()


def run(pilot=False):
    if not pilot:
        check('keys','signals')
        a=pd.read_csv(ROOT/'results/S550/fidelity.csv')
        assert (a.width_min==350).all() and (a.width_max==350).all()
    jobs=JOBS[:7]if pilot else JOBS
    rows=[]
    with ProcessPoolExecutor(3)as pool:
        for j,v in enumerate(pool.map(predict,jobs),1):
            rows.extend(v)
            if j%21==0:print('predicted',j,flush=True)
    v=pd.DataFrame(rows)
    stats=summarize(v)
    print(stats.query("arm=='whole'").round(6).to_string(index=False))
    if not pilot:
        v.to_csv(OUT/'forecast.csv',index=False)
        tab(551,'forecast',stats)
        tab(551,'seal',[seal()])


if __name__=='__main__':run('pilot'in sys.argv)
