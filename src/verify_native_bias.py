"""S535. Check blinded full-window calls against physical support, then score."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from first_order import ROOT,tab
from native_pair_bias import OUT,CASES,SPLITS,design,split,DESIGN
from pair_exclusion import overlap,forecast,totals,replay
from typing_packets import digest
from composition_scores import sign_test
from appliance_eeg import interval,idx
from script_transfer import adjust

HEADERS=['eeg']+[h+'_'+k for h in CASES for k in ('direct','chain','joint')]


def verify():
    for k in pd.read_csv(ROOT/'results/S535/inputs.csv').to_dict('records'):
        assert digest(list((OUT/k.pop('group')).glob('*.npz')))==k
    assert digest(list((OUT/'scores').glob('*.npz')))==pd.read_csv(ROOT/'results/S535/seal.csv').iloc[0].to_dict()


def pairs(y,p,g,z):
    """Pair-weighted AUC within decisions, plus same-fold pooled secondary."""
    hits=np.zeros((2,z.shape[1]));count=np.zeros(2,dtype=int)
    for f in np.unique(p):
        take=p==f
        a=z[take];b=y[take]
        l=b.sum()
        hits[0]+=rankdata(a,axis=0)[b].sum(0)-l*(l+1)*.5
        count[0]+=l*(len(a)-l)
        for h in np.unique(g[take]):
            c=g[take]==h
            pos=a[c&b];neg=a[c&~b]
            count[1]+=len(pos)*len(neg)
            first=pos[:,None,:];other=neg[None,:,:]
            hits[1]+=((first>other)+.5*(first==other)).sum((0,1))
    if count.min()<=0:raise ValueError('no pairs')
    return hits/count[:,None],count


def check_one(r):
    i=r['index'];tag=r['task'];person=r['person'];file=f'{i:03d}.npz'
    meta=dict(task=tag,person=person,index=i)
    with np.load(OUT/'learn'/file)as z:
        y=z['y'];part=z['part'];block=z['block'];x=z['x']
    with np.load(DESIGN/'physical'/file)as z:
        t=z['t'];rank=z['rank'];n=t.shape[1]
        np.testing.assert_array_equal(z['y'].ravel()[rank],y)
    g=rank//n
    with np.load(OUT/'purge'/file)as z:
        links=z['links'];l,h=links.T
        assert np.all(g[l]==g[h])and np.all((rank[h]-rank[l]>=1)&(rank[h]-rank[l]<=3))
        assert len(links)==len(np.unique(links,axis=0))==len(t)*(3*n-6)
        assert np.all(block[l]==block[h])
        true=set(map(tuple,np.c_[links,64*(rank[h]-rank[l])]))
    metrics=[];counts=[];support=[];curves=[]
    with np.load(OUT/'graph'/file)as e:
        for arm in CASES:
            expected=true if arm!='independent'else set()
            found=set(map(tuple,e[arm]))
            support.append(dict(**meta,arm=arm,events=len(y),physical=len(expected),matches=len(e[arm]),
                verified=len(expected&found),spurious=len(e[arm])-len(expected&found),absent=len(expected-found)))
    with np.load(OUT/'scores'/file)as z:
        for mode in SPLITS:
            p=block if mode=='component'else part
            preds=z[mode]
            train=z[mode+'_training']
            check=0;allowed=0;left=0
            for j,(f,te,tr)in enumerate(split(p,links,mode)):
                assert f==train[j,0]and te.sum()==train[j,2]and tr.sum()==train[j,1]
                np.testing.assert_allclose(x[te]@z[mode+'_fit'][j],preds[te,0],rtol=1.e-11,atol=1.e-11)
                check+=tr.sum();allowed+=(~te).sum()
                left+=int(np.sum(tr[l]&te[h])+np.sum(tr[h]&te[l]))
            if mode!='event':assert left==0
            counts.append(dict(**meta,mode=mode,slots=allowed,used=check,retention=check/allowed,cross=left,
               max_error=np.max(train[:,3]),beta=np.mean(train[:,4])))
            apt,c=pairs(y,p,g,preds)
            for j,method in enumerate(HEADERS):
                metrics.append(dict(**meta,mode=mode,method=method,pooled=apt[0,j],within=apt[1,j],pairs=c[1]))
            if mode=='event':prediction=preds.copy()
    # Independent verification of the full-window predictions on all original and 128 extra splits.
    order=np.argsort(rank)
    with np.load(DESIGN/'split'/file)as z:folds=z['parts']
    tally=np.zeros((129,3))
    predicted=np.zeros(2)
    correct=0;seen=0
    for j,row in enumerate(t):
        a=overlap(row,204)
        z=y[order].reshape(-1,n)[j]
        b=forecast(z,a)
        predicted+=np.array([b['direct'],b['chain']])
        p=folds[:,j,:]
        r0=replay(z,a,p)
        expected=prediction[order].reshape(len(t),n,-1)[j,:,1:3]
        correct+=np.sum(expected==r0[0]);seen+=expected.size
        wins,pair=totals(z,p,r0)
        tally+=np.column_stack([wins,pair])
    for label,v in [('original',tally[0]),('repeats',tally[1:].sum(0))]:
        d,c=v[:2]/v[2]
        curves.append(dict(**meta,setting=label,direct=d,chain=c,expected_direct=predicted[0]/len(t),
            expected_chain=predicted[1]/len(t),verified=correct,compared=seen))
    return metrics,counts,support,curves


def run():
    verify()
    with ProcessPoolExecutor(3)as pool:output=list(pool.map(check_one,design()))
    scores,counts,support,curves=[pd.DataFrame([g for u in z for g in u])for z in zip(*output)]
    for frame,name in zip((scores,counts,support,curves),['metrics','costs','edges','comparison']):
        frame.to_csv(OUT/(name+'.csv'),index=False)
    tab(535,'models',scores.groupby(['task','mode','method']).agg(people=('person','size'),pairs=('pairs','sum'),
                  within=('within','mean'),pooled=('pooled','mean')).reset_index())
    tab(535,'cost',counts.groupby(['task','mode']).agg(people=('person','size'),slots=('slots','sum'),used=('used','sum'),
             keep=('retention','mean'),cross_fold=('cross','sum'),max_lda_error=('max_error','max'),
             mean_beta=('beta','mean')).reset_index())
    tab(535,'graph',support.groupby(['task','arm']).sum(numeric_only=True).drop(columns=['person','index']).reset_index())
    eq=curves.groupby(['task','setting']).agg(expected_direct=('expected_direct','mean'),direct=('direct','mean'),
                expected_chain=('expected_chain','mean'),chain=('chain','mean'),verified=('verified','sum'),
                compared=('compared','sum')).reset_index()
    q=pd.read_csv(ROOT/'results/S534/forecast.csv').set_index('task')
    for r in eq.itertuples():
        assert abs(r.expected_direct-q.loc[r.task,'raw_direct'])<1.e-11 and abs(r.expected_chain-q.loc[r.task,'raw_chain'])<1.e-11
    tab(535,'physical',eq)
    tests=[];secondary=[]
    for tag,g in scores.groupby('task'):
        f=g[g['mode']=='event'].pivot(index='person',columns='method',values='within')
        I=idx(tag,[0]*len(f),seed=535)
        for name,v in [('direct',f.recorded_direct-.5),('joint_gain',f.recorded_joint-f.eeg)]:
            z=v.to_numpy();pos,neg,p=sign_test(z)
            tests.append(dict(task=tag,contrast=name,people=len(z),positive=pos,negative=neg,**interval(z,I),p=p))
        b=g[g.method=='eeg'].pivot(index='person',columns='mode',values='within')
        for name in ['component','purged']:
            z=(b.event-b[name]).to_numpy()
            secondary.append(dict(task=tag,contrast='event_minus_'+name,people=len(z),
                 positive=np.sum(z>0),negative=np.sum(z<0),**interval(z,I)))
    for v,p in zip(tests,adjust([t['p']for t in tests])):v['holm']=p
    tab(535,'paired',tests);tab(535,'eeg_only',secondary)
    print(pd.DataFrame(tests).round(5).to_string(index=False))
    print(pd.DataFrame(secondary).round(5).to_string(index=False))


if __name__=='__main__':run()
