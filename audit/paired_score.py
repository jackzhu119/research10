"""S661 linked only after independent replay of every frozen neural margin."""
import numpy as np,pandas as pd
from paired_network import plan,verify_plan,verify,seal,FITS,PEOPLE,ROOT,BASE,arrays,tab,save,SEEDS
from fold_exposure import combine
from impact_value import stats,finish

RESULT=BASE/'s661score'
ARMS=['protected','exposed','joint','quota']
SLICE=['full','cycle']
TESTS=['neural','oas']


def evaluate(y,mask,score):
    """Count every held positive-negative pair in one eligible character."""
    if y.shape!=mask.shape or score.shape!=(4,mask.sum()):raise ValueError('row mismatch')
    z=np.full((len(y),y.shape[1],len(ARMS)),np.nan)
    z[mask]=score.T
    u,v=np.nonzero(mask)
    assert not np.isnan(z[u,v]).any()
    out=np.zeros((len(y),2,1+len(ARMS)),np.int64)
    for i in range(len(y)):
        pos,neg=[np.flatnonzero(mask[i]&(y[i]==k))for k in (1,0)]
        if not len(pos)*len(neg):continue
        p=z[i,pos,None,:]
        q=z[i,None,neg,:].reshape(1,len(neg),len(ARMS))
        w=2*(p>q).astype(int)+(p==q)
        same=(pos[:,None]//13)==(neg[None,:]//13)
        out[i,0,0]=2*w.shape[0]*w.shape[1]
        out[i,0,1:]=w.sum((0,1))
        out[i,1,0]=2*same.sum()
        out[i,1,1:]=w[same].sum(0)
    assert np.array_equal(out[:,1,2],out[:,1,3])
    assert np.array_equal(out[:,1,0],2*out[:,1,4])
    assert (out[:,0,3]>=out[:,0,2]).all()
    return out


def person(i):
    reg=arrays(i,'assessment')
    z=plan(i)
    use,mask=z['use'],z['mask']
    y=reg['y'][reg['index']][use]
    train=z['train']
    rank=z['bank']
    assert not np.intersect1d(train,z['test']).size
    assert np.array_equal(z['test'],np.arange(reg['index'].size).reshape(reg['index'].shape)[use][mask])
    assert np.array_equal(rank,np.nonzero(mask)[0]%2)
    ix=np.arange(len(rank))
    diag=(rank,ix);off=(1-rank,ix)
    assert z['contact'][diag].all() and not z['contact'][off].any()
    hard=z['hard'][diag]
    assert not np.any(z['hard'][off]) and not np.any((hard!=0)&((hard>0)!=y[mask]))
    rows=[];record=[]
    for model in TESTS:
        for seed in (SEEDS if model=='neural'else[0]):
            folder=FITS/f'p{i:02d}'
            if model=='neural':
                v=[]
                for j in (0,1):
                    with np.load(folder/f'bank{j}_{seed}.npz')as a:
                        v.append(a['score'].astype(float))
                scores=np.stack(v)
            else:
                with np.load(folder/'oas.npz')as a:scores=a['score']
            assert scores.shape==(2,len(rank))and np.isfinite(scores).all()
            a=scores[diag];b=scores[off]
            panel=np.stack([b,a,combine(a,hard),hard])
            counts=evaluate(y,mask,panel)
            record.append(counts)
            sums=counts.sum(0)
            row=dict(person=i,model=model,seed=seed,queries=len(rank),forced=int(np.sum(hard!=0)),
                     pairs=sums[0,0]//2,cycles=sums[1,0]//2,characters=len(y),empty=int((counts[:,0,0]==0).sum()),
                     switch=np.mean((a>0)!=(b>0)),augmented_switch=np.mean((a>0)!=(panel[2]>0)))
            for k,r in zip(SLICE,sums):
                for key,val in zip(ARMS,r[1:]):row[k+'_'+key]=val/r[0]
            rows.append(row)
    save(RESULT/f'p{i:02d}.npz',counts=np.stack(record))
    return rows


def main():
    verify_plan();verify('assessment')
    assert seal()==pd.read_csv(ROOT/'results/S661/seal.csv').iloc[0].to_dict()
    replay=pd.read_csv(ROOT/'results/S661/replay.csv').iloc[0]
    assert replay.networks==102 and replay.flips==0 and replay.max_abs==0
    raw=pd.DataFrame([v for i in PEOPLE for v in person(i)])
    assert len(raw)==17*4
    t=raw.groupby(['person','model'],as_index=False).mean(numeric_only=True)
    save(RESULT/'person.npz',columns=np.array(raw.drop(columns='model').columns,dtype=str),
            values=raw.drop(columns='model').values)
    pri=[];level=[];extra=[];sampling=[]
    for model in TESTS:
        a=t[t.model==model]
        assert len(a)==17
        sampling.append(dict(model=model,people=len(a),queries=a.queries.sum(),forced=a.forced.sum(),
                     pairs=a.pairs.sum(),cycles=a.cycles.sum(),commands=a.characters.sum(),unpaired=a['empty'].sum(),
                     switch=a['switch'].mean(),augmented_switch=a.augmented_switch.mean()))
        for metric in SLICE:
            pre=metric+'_'
            for arm in ARMS:
                q=stats(a[pre+arm],661)
                level.append(dict(model=model,metric=metric,arm=arm,**{k:q[k]for k in ['n','mean','lo','hi']}))
            for x,y in [('exposed','protected'),('joint','exposed')]:
                r=a[pre+x];s=a[pre+y]
                z=stats(r-s,661)
                row=dict(model=model,metric=metric,left=x,right=y,first=r.mean(),second=s.mean(),**z)
                if metric=='full'and x=='exposed':pri.append(row)
                extra.append({k:v for k,v in row.items()if k!='p_sign'})
    per=[]
    for seed,b in raw[raw.model=='neural'].groupby('seed'):
        per.append(dict(seed=seed,people=len(b),protected=b.full_protected.mean(),exposed=b.full_exposed.mean(),
                        difference=(b.full_exposed-b.full_protected).mean(),augmented=b.full_joint.mean()))
    finish(661,pri)
    for k,t in [('levels',level),('sensitivity',extra),('sampling',sampling),('seeds',per)]:tab(661,k,t)


if __name__=='__main__':main()
