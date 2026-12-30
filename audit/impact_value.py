"""S654: targeted check enrichment above choosing a hand at random.
The upper bound on a static table is maximized on the evaluation set,
even though that would require observing the outcomes. Never deploy it.
"""
import numpy as np,pandas as pd
from functools import lru_cache
from impact_inputs import SETS,BASE,ROOT,A,roster,target,tab,save,check_seal
from personal_quiet import hand_stats,warning
from rest_compare import holm,assess


@lru_cache(None)
def draws(n,seed):
    return np.random.default_rng(seed).multinomial(n,np.ones(n)/n,20000)/n


def stats(x,seed=654):
    x=np.array(x,dtype=float)
    return assess(x,seed,draws(len(x),seed)@x)


def tails(a):
    return dict(zip(['low','high'],np.quantile(a,[.025,.975])))


def finish(n,rows):
    p=holm([x['p_sign']for x in rows])
    tab(n,'primary',[{**r,'holm':z}for r,z in zip(rows,p)])


def value(panel,start):
    check_seal(654,panel)
    obs=roster(panel)
    n,t=SETS[panel]
    valid=np.asarray([v for k,v in obs])
    shape=(n,t-1,7)
    g=np.zeros(shape);lo=g.copy();ba=g.copy()
    names='current historical_labels vote20 first previous left right'.split()
    if start:names+=['prefix_mean','prefix_vote','prefix_labels']
    policy={k:g.copy()for k in names}
    miss=events=0
    for i,(keys,ok)in enumerate(obs):
        for j,(before,now,eligible)in enumerate(zip(keys,keys[1:],ok)):
            if not eligible:continue
            y=target(now);old=target(before)
            with np.load(A/(now+'.npz'))as a,np.load(A/(before+'.npz'))as b:
                q=a['quiet'];x=a['raw'];p=x[:,:20]
                assert len(y)==x.shape[1] and q.shape==(7,20)
                u=hand_stats(y[start:],x[:,start:]>0)
                v=hand_stats(old,b['raw']>0)
                g[i,j]=u['gap'];lo[i,j]=u['lower'];ba[i,j]=u['ba']
                d=dict(current=q.sum(1),vote20=(q>0).sum(1)-10,first=q[:,0],
                       historical_labels=v['gap'],previous=b['quiet'].sum(1),
                       left=np.ones(7),right=-np.ones(7))
                if start:
                    d.update(prefix_mean=p.mean(1),prefix_vote=(p>0).sum(1)-10)
                    if set(y[:20])=={0,1}:d['prefix_labels']=hand_stats(y[:20],p>0)['gap']
                    else:miss+=1
                events+=len(y[start:])
                for k,r in d.items():policy[k][i,j]=np.sign(r)
    if miss:policy.pop('prefix_labels')
    w=valid/valid.sum(1,keepdims=True)
    def people(a):
        return (w*a.mean(-1)).sum(1)
    # Contribution of each person to each independent static cell
    h=(w[...,None]*g/14.).reshape(n,-1)
    oracle=np.sign(h.sum(0)).reshape(1,t-1,7)
    policy.update(static_oracle=np.broadcast_to(oracle,shape),perfect=np.sign(g))
    maxgain=people(abs(g)*.5)
    val={};rows=[];tests=[];saved={}
    info=dict(panel=panel,window='tail'if start else'full',people=n,updates=int(valid.sum()),
              events=events,prefix_missing=miss)
    for k,f in policy.items():
        u=warning(g,f);gain=people(u['gain']);hit=people(u['hit'])
        val[k]=gain
        saved[k+'_gain']=gain
        saved[k+'_hit']=hit
        assert np.allclose(people(u['regret']),maxgain-gain)
        # Identical formulation based directly on error rates.
        err=1-people(ba)+gain
        assert np.allclose(err,1-people(lo)-people(u['regret']))
        rows.append(dict(**info,rule=k,hit=hit.mean(),excess_error=gain.mean(),regret=(maxgain-gain).mean(),
            chosen_error=err.mean(),random_error=1-people(ba).mean(),
            available=maxgain.mean(),share=gain.mean()/maxgain.mean(),raw_ba=people(ba).mean(),
            raw_lower=people(lo).mean(),ties=people((f==0)*1.).mean()))
    assert abs(val['static_oracle'].mean()-np.abs(h.mean(0)).sum())<1.e-12
    if not start:
        df=pd.read_csv(ROOT/'results/S652/levels.csv')
        old=df[(df.panel==panel)&(df.window=='all')&(df.task=='current')].iloc[0]
        for k,f in [('current','hit'),('historical_labels','historical_labels'),('previous','historical_rest')]:
            np.testing.assert_allclose(saved[k+'_hit'].mean(),old[f],rtol=0,atol=1.e-10)
    for k in (['prefix_mean']if start else['historical_labels','vote20']):
        tests.append(dict(**info,reference=k,ours=val['current'].mean(),
                           control=val[k].mean(),**stats(val['current']-val[k])))
    r=draws(n,654)
    bound=np.abs(r@h).sum(1)
    static=dict(**info,cells=h.shape[1],current=val['current'].mean(),empirical_max=val['static_oracle'].mean(),
           difference=(val['current']-val['static_oracle']).mean(),**tails(r@val['current']-bound))
    save(BASE/'s654value'/f'{panel}_{start}.npz',gap=g,weight=w,components=h,**saved)
    return rows,tests,static


if __name__=='__main__':
    rows,tests,upper=[],[],[]
    for panel in SETS:
        for start in (0,20):
            r,t,c=value(panel,start)
            rows.extend(r);tests.extend(t);upper.append(c)
    assert len(tests)==6
    tab(654,'value',rows);finish(654,tests);tab(654,'static',upper)
