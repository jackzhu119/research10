"""Compare outcomes for identity-matched training on identical test comparisons."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from first_order import ROOT,tab
from swap_training import OUT,DRAWS,load,design
from native_pair_bias import one_fold
from typing_packets import digest
from composition_scores import sign_test
from appliance_eeg import idx,interval
from script_transfer import adjust


def score(y,p,g,X):
    """One score for every command- and fold-matched positive-negative comparison."""
    pos=[];neg=[]
    for group in np.unique(g):
        ix=np.flatnonzero(g==group)
        a,b=np.nonzero(y[ix,None]&~y[None,ix]&(p[ix,None]==p[None,ix]))
        pos.extend(ix[a]);neg.extend(ix[b])
    first=X[:,pos];other=X[:,neg]
    return ((first>other)+.5*(first==other)).mean(1),len(pos)


def assess(r):
    i=r['index'];g,stratum,x,y,p,links,graph=load(i)
    f=f'{i:03d}.npz'
    with np.load(OUT/'scores'/f)as z:
        head=z['head'];local=z['local'];sub=z['sub'];coef=z['coef'];stats=z['stats'];outer=z['outer']
    assert not (head[0,:,2]!=1).any()
    assert not (local[0,:,2]!=1).any()
    assert head.shape[0]==DRAWS+1
    # Verify held decisions and labels through the original isolated-query API.
    for h in range(5):
        held=p==h
        controls=np.bincount(stratum[sub[0,h]],minlength=stratum.max()+1)
        for k,tr in enumerate(sub[:,h]):
            np.testing.assert_array_equal(np.bincount(stratum[tr],minlength=len(controls)),controls)
            assert not (tr&held).any()
            safe,beta=one_fold(y,tr,held,graph)
            np.testing.assert_array_equal(safe[:,0],head[k,held,2])
            np.testing.assert_equal(beta,coef[k,h,-2])
            a=x[held]@coef[k,h,:-2]
            np.testing.assert_allclose(a,head[k,held,0],atol=1.e-11,rtol=1.e-12)
            np.testing.assert_allclose(a+beta*safe[:,0],head[k,held,1],atol=1.e-11,rtol=1.e-12)
    for t in (stats.reshape(5,DRAWS+1,-1),outer.reshape(-1,2,outer.shape[-1])):
        cols=[2,3,4]if t.shape[1]>2 else [3,4,5]
        assert not np.any(np.ptp(t[:,:,cols],axis=1))
    curves=[]
    for design_name,b in [('all',head),('one',local)]:
        values,n=score(y,p,g,b)
        clean=values[0]
        assert clean[0]==clean[1]and clean[2]==.5
        for k,v in enumerate(values[1:]):
            curves.append(dict(task=r['task'],person=r['person'],design=design_name,draw=k,
                  pairs=n,clean=clean[0],contact=v[0],joint=v[1],probe=v[2],eeg_shift=v[0]-clean[0],
                  gain=v[1]-v[0],total=v[1]-clean[0]))
    a=stats.reshape(5,DRAWS+1,-1)
    count=dict(task=r['task'],person=r['person'],events=len(y),verified=len(y)*(DRAWS+1),
          main_clean_slots=int(a[:,0,2].sum()),changed_slots=int(a[:,1,5].sum()),
          clean_cross=int(a[:,0,6].sum()),matched_cross=a[:,1:,6].sum(0).mean(),
          identities=len(np.unique(stratum))*5*DRAWS,local_models=len(outer),main_models=len(coef)*5,
          main_max_lda=coef[:,:,-1].max(),local_max_lda=outer[:,-1].max())
    return curves,count


def run():
    for tag,path in [('data','keys'),('seal','scores')]:
        assert digest(list((OUT/path).glob('*.npz')))==pd.read_csv(ROOT/f'results/S536/{tag}.csv').iloc[0].to_dict()
    with ProcessPoolExecutor(3)as pool:a=list(pool.map(assess,design()))
    d=pd.DataFrame([v for t,_ in a for v in t])
    b=pd.DataFrame([q for _,q in a])
    d.to_csv(OUT/'aucs.csv',index=False);b.to_csv(OUT/'checks.csv',index=False)
    checks=b.groupby('task').agg(people=('person','size'),events=('events','sum'),verified=('verified','sum'),
      slots=('main_clean_slots','sum'),changed_slots=('changed_slots','sum'),matched_cross=('matched_cross','sum'),
      clean_cross=('clean_cross','sum'),main_fits=('main_models','sum'),local_fits=('local_models','sum'),
      max_main_error=('main_max_lda','max'),max_local_error=('local_max_lda','max'),
      stratum_count_checks=('identities','sum')).reset_index()
    tab(536,'matched',checks)
    reg=[];tests=[];paired=[]
    for (task,kind),z in d.groupby(['task','design']):
        c=z.groupby('person').mean(numeric_only=True)
        v=z.groupby('draw').mean(numeric_only=True)
        I=idx(task,[0]*len(c),seed=536)
        reg.append(dict(task=task,study=kind,people=len(c),draws=len(v),pairs=int(c.pairs.sum()),
                        **c[['clean','contact','joint','probe','eeg_shift','gain','total']].mean().to_dict(),
                        min_shift=v.eeg_shift.min(),max_shift=v.eeg_shift.max(),min_gain=v.gain.min(),max_gain=v.gain.max()))
        if kind=='all':
            prev=pd.read_csv(ROOT/'results/S535/models.csv')
            use=prev[(prev.task==task)&(prev['mode']=='purged')&(prev.method=='eeg')]
            assert abs(use.within.item()-c.clean.mean())<1.e-11
        for name in ('eeg_shift','gain','total'):
            w=c[name].to_numpy()
            pos,neg,p=sign_test(w)
            info=dict(task=task,study=kind,contrast=name,people=len(w),positive=pos,negative=neg,**interval(w,I))
            if kind=='all'and name!='total':tests.append(dict(**info,p=p))
            else:paired.append(info)
    for v,p in zip(tests,adjust([t['p']for t in tests])):v['holm']=p
    tab(536,'results',reg);tab(536,'paired',tests);tab(536,'secondary',paired)
    print(pd.DataFrame(reg).round(5).to_string(index=False))
    print(pd.DataFrame(tests).round(5).to_string(index=False))


if __name__=='__main__':run()
