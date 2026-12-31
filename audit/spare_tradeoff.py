"""S738 reuses all locked spare choices. No fitted or selected rates."""
from collections import defaultdict
import pandas as pd,numpy as np
from first_order import tab,ROOT,BASE
from spare_lock import file,arm,cases,seal,GIP
from spare_outcome import METRICS
from lead_external_score import T,LABELS,STUDY,file as external_file,seal as external_seal
from longitudinal_score import OUT,name,PEOPLE,VISITS,digest
from failure_tradeoff import envelope,interval,mean_pair

METHODS=arm.METHODS


def read(n,key):
    return pd.read_csv(ROOT/f'results/S{n}/{key}.csv')


def guard(y,expected):
    a=expected.set_index('method').loc[list(METHODS),list(METRICS)].to_numpy()
    assert y.shape==(len(y),4,len(METRICS))and len(y)>0
    np.testing.assert_allclose(y.mean(0),a,rtol=0,atol=1.e-11)


def cohorts():
    for n in [725,726]:
        folder=BASE/f's{n}credit'
        assert seal(n,folder)==read(n,'outcome_seal').to_dict('records')[0]
        p=defaultdict(lambda:defaultdict(list))
        for g,_,d in cases():
            if n!=g:continue
            with np.load(file(n,d,folder))as z:
                assert tuple(z['metrics'])==METRICS and tuple(z['methods'])==METHODS
                vals=z['values']
            p['GIPSA'if d[0]in GIP else d[0]][d[1]].append(vals)
        for tag,by in sorted(p.items()):
            a=np.stack([np.stack(rows).mean(0)for rows in by.values()])
            r=read(n,'levels')
            guard(a,r[r.dataset==tag])
            yield n,tag,'same_visit'if n==725 else'transfer','command',a
    assert external_seal(T)==read(727,'outcome_seal').to_dict('records')[0]
    data=[]
    for i in STUDY:
        with np.load(external_file(i,T))as z:
            assert tuple(z['methods'])==METHODS and tuple(z['metrics'])==METRICS
            data.append(z['values'][LABELS.index('both_targets')])
    a=np.stack(data)
    guard(a,read(727,'controls').query('metric=="both_targets"'))
    yield 727,'BI2015a','transfer','both_targets',a
    assert digest(list(OUT.glob('*.npz')))==read(734,'test_seal').to_dict('records')[0]
    r=[]
    for i in PEOPLE:
        d=[]
        for v in VISITS[1:]:
            with np.load(OUT/name(i,v))as f:d.append(f['extra'])
        r.append(np.stack(d).mean(0))
    for k,mode in enumerate(['same_visit','transfer']):
        a=np.stack(r)[:,k]
        guard(a,read(735,'controls').query('mode==@mode'))
        yield 735,'BCIAUT',mode,'object',a


def region(dom):
    if dom is None:return dict(status='empty')
    a,b=dom
    return dict(status='point'if a==b else'all'if a==0 and b==1 else'range',
          lo=float(a),hi=float(b),start_fraction=str(a),stop_fraction=str(b))


def main():
    limits=[];compare=[];bounds=[]
    for n,dataset,mode,score,a in cohorts():
        N=len(a)
        w=np.random.default_rng(738).multinomial(N,np.full(N,1/N),20000)/N
        for goal in ['average','worst']:
            v=a[:,:,[METRICS.index('intact'),METRICS.index(goal)]]
            lines={key:mean_pair(v[:,m])for m,key in enumerate(METHODS)}
            header=dict(source=n,dataset=dataset,mode=mode,score=score,people=N,failure=goal)
            for k,r in envelope(lines).items():
                limits.append(dict(**header,choice=k,intact=float(lines[k][0]),
                              lost=float(lines[k][1]),**region(r)))
            for k in ['intact','average','uniform']:
                delta=v[:,0]-v[:,METHODS.index(k)]
                x=w@delta
                a0,b0=delta.mean(0)
                r=interval(lines['protected'],[lines[k]])
                compare.append(dict(**header,other=k,delta_intact=a0,delta_lost=b0,**region(r)))
                l,h=np.quantile(x,[.025,.975],axis=0)
                up=(x.min(1)>=-1.e-12)&(x.max(1)>1.e-12)
                down=(x.max(1)<=1.e-12)&(x.min(1)<-1.e-12)
                bounds.append(dict(**header,other=k,intact_low=l[0],intact_high=h[0],
                            lost_low=l[1],lost_high=h[1],
                            boot_dominates=up.mean(),boot_dominated=down.mean(),
                            boot_other=(~(up|down)).mean()))
    assert len(limits)==96 and len(compare)==len(bounds)==72
    tab(738,'best',limits)
    tab(738,'protected',compare)
    tab(738,'resampling',bounds)
    d=pd.DataFrame(limits)
    print(d[(d.choice=='protected')][['dataset','mode','failure','status','lo','hi']].round(4).to_string(index=False))
    q=pd.DataFrame(compare)
    print(q[(q.other=='intact')&q.dataset.isin(['Lee','BCIAUT'])][['dataset','mode','failure','delta_intact','delta_lost','lo','hi']].round(6).to_string(index=False))


if __name__=='__main__':main()
