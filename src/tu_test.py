"""Prospective S295b held-participant online-episode evaluation."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from stats_common import describe,holm
from panel_native import ROOT
from tu_blind import available,decision,folders,ITEMS,online
from tu_panels import COUNT
from choice_support import centered
from speller_decode import train

def load_truth(base,tag):
    return pd.read_csv(base/f's295checks-{tag}/episodes.csv.gz').set_index(['person','stage','trial'])
def known(donors,t):
    A={}
    for i,d in donors.items():
        z=t.xs((i,0),level=['person','stage']).loc[list(d.ids)]
        keep=z.score.to_numpy()
        r=np.flatnonzero(keep)
        if len(r)<2:continue
        # Recenter after restricting for the supervised reference only.
        x=centered(d.x[r][:,:,d.live])
        y=centered(np.eye(x.shape[1])[z.choice.to_numpy(int)[keep]])
        A[i]=(x.reshape(-1,x.shape[-1]),np.repeat(y.ravel(),len(d.live)))
    return A
def train_ref(A,i):
    X,Y=zip(*(v for j,v in A.items()if j!=i),strict=True)
    return train(np.vstack(X),np.concatenate(Y)).w
def prior_scores(cues,k):
    t=cues.reset_index()
    held=t[(t.stage==1)&t.score]
    choices=held.groupby(['person','order']).choice.first().to_dict()
    counts=held.groupby('order').choice.value_counts()
    bank={a:np.bincount(v.choice,minlength=k)for a,v in held.groupby('order')}
    total={p:np.bincount(v.choice,minlength=k)for p,v in held.groupby('person')}
    full=sum(total.values())
    def mode(h):
        v=h==h.max();return v/v.sum()
    def evaluate(i,j,y):
        other=bank[j].copy();other[y]-=1
        assert choices[i,j]==y
        return dict(position=mode(other)[y],available=bool(other.sum()>0),observed=other[y]>0,
            other_frequency=mode(full-total[i])[y],oracle=mode(total[i])[y])
    return evaluate
def evaluate(base,tag,n):
    src=folders(base,tag)
    path=base/f's295fits-{tag}'/str(n)
    assert len(list(path.glob('scores-*.npz')))==len(src)
    meta=load_truth(base,tag)
    donors,q=available(src,n);A=known(donors,meta)
    rows=[];priors=[];notes=[]
    match=prior_scores(meta,ITEMS[tag])
    distributions={}
    for i,p in enumerate(src):
        w=train_ref(A,i)
        with np.load(path/f'blind-{i:02}.npz',allow_pickle=False)as z:
            c=z['covariance']
            for name in z.files:
                if name=='covariance':continue
                v=z[name]
                norm=np.sqrt((w@c@w)*(v@c@v))
                notes.append(dict(person=i,model=name,cosine=w@c@v/norm if norm>0 else np.nan))
        ids,x,_=online(p,n)
        with np.load(path/f'scores-{i:02}.npz',allow_pickle=False)as r:
            np.testing.assert_array_equal(ids,r['trials'])
            signals={k:(r[k],r['val_'+k])for k in r.files if not k.startswith('val_')and k!='trials'}
        signals['supervised']=decision(x,w)
        v=meta.xs((i,1),level=['person','stage']).loc[list(ids)]
        assert v.covered.all()
        valid=np.flatnonzero(v.score.to_numpy())
        if not len(valid):continue
        y=v.choice.to_numpy(int)[valid]
        distributions[i]=signals['cross'][0][valid],y
        for j,index in enumerate(valid):
            info=dict(person=i,order=int(v.order.iloc[index]),trial=int(ids[index]),reused=bool(v.reused.iloc[index]))
            prev=match(i,info['order'],y[j])
            priors.append(dict(**info,**prev))
            for label,(a,s)in signals.items():
                q=s[index];h=q[y[j]]
                rank=1+(q>h+1.e-12).sum()+.5*((abs(q-h)<=1.e-12).sum()-1)
                rows.append(dict(**info,observed=prev['observed'],model=label,hit=a[index,y[j]],rank=rank,
                    assigned=h,ties=(a[index]>0).sum()))
    if n==8:return pd.DataFrame(rows),pd.DataFrame(priors),pd.DataFrame(notes),distributions
    return pd.DataFrame(rows),pd.DataFrame(priors),pd.DataFrame(notes),None

def permute(bank):
    rng=np.random.default_rng(250295)
    m=max(len(y)for a,y in bank.values())
    # Shared randomized ordering of trial indices across records, using
    # each record's own string length and restricting to its valid trials.
    ref=np.mean([a[np.arange(len(y)),y].mean()for a,y in bank.values()])
    counts=[]
    for _ in range(100):
        u=rng.random((200,m))
        v=[]
        for a,y in bank.values():
            q=np.argsort(u[:,:len(y)],axis=1)
            v.append(a[np.arange(len(y)),y[q]].mean(1))
        counts.append(np.mean(v,axis=0))
    r=np.concatenate(counts)
    return dict(observed=ref,mean=r.mean(),high=np.quantile(r,.975),draws=len(r),above=int((r>=ref-1.e-12).sum()))
def results(base,tag):
    out=ROOT/'results/S295'/tag
    dest=base/f's295out-{tag}';dest.mkdir(exist_ok=True)
    allrows=[];notes=[]
    for n in (8,16):
        d,p,a,e=evaluate(base,tag,n)
        allrows.append(d.assign(channels=n));notes.append(a.assign(channels=n))
        if n==8:
            p.to_csv(dest/'priors.csv',index=False)
            pr=p.groupby('person')[['position','observed','available','other_frequency','oracle','reused']].mean()
            pr.mean().to_frame('participant_mean').to_csv(out/'prior.csv')
            pd.DataFrame([permute(e)]).to_csv(out/'same_string.csv',index=False)
    q=pd.concat(allrows,ignore_index=True);v=pd.concat(notes)
    q.to_csv(dest/'scores.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    v.to_csv(dest/'directions.csv',index=False)
    rows=[];keys=['channels','model']
    for label,f in [('all',q),('known_order',q[q.reused]),('new_order',q[~q.reused]),
                    ('same_position_seen',q[q.observed]),('new_position',q[~q.observed])]:
        if not len(f):continue
        h=f.groupby(keys+['person'])[['hit','rank','ties','assigned']].mean().groupby(keys).mean()
        rows.append(h.join(f.groupby(keys).agg(trials=('person','size'),n=('person','nunique'))).assign(part=label))
    m=pd.concat(rows);m.to_csv(out/'scores.csv')
    f=m[m.part=='all'].reset_index()
    print(tag,f.pivot(index='model',columns='channels',values='hit').round(4).to_string())
    per=q[q.channels==8].pivot_table(index='person',columns='model',values='hit')
    comp=[]
    for name in ('flat','pre','fixed'):
        z=describe(per.cross-(1./ITEMS[tag]if name=='flat'else per[name]))
        if not np.isfinite(z['p']):z['p']=1.
        comp.append(dict(tag=tag,contrast=name,**z))
    pd.DataFrame(comp).to_csv(out/'unadjusted.csv',index=False)
    v.groupby(keys).agg(cosine=('cosine','mean'),n=('cosine','size')).to_csv(out/'alignment.csv')
    path=base/f's295fits-{tag}'/'8'
    dis=pd.read_csv(path/'availability.csv')
    logs=pd.read_csv(path/'lines.csv')
    info=pd.read_csv(path/'em.csv')
    info.groupby('model').agg(records=('index','size'),converged=('converged','sum'),median_gap=('gap','median')).to_csv(out/'convergence.csv')
    pd.DataFrame([dict(eligible=dis.available.sum(),records=len(dis),min_gap=dis.min_ms.min(),
        min_triples=dis.triples.min(),mean_triples=dis.triples.mean(),median_weight=logs.max_weight.median(),
        max_weight=logs.max_weight.max())]).to_csv(out/'calibration.csv',index=False)
    files=[out.parent/k/'unadjusted.csv'for k in COUNT]
    if all(f.exists()for f in files):
        a=pd.concat([pd.read_csv(f)for f in files],ignore_index=True)
        assert len(a)==12
        for k in ['p','sign_p']:a['holm_'+k]=holm(a[k])
        a.to_csv(out.parent/'tests.csv',index=False)
        print(a[['tag','contrast','estimate','lo','hi','negative','positive','holm_p','holm_sign_p']].round(5).to_string(index=False))
if __name__=='__main__':results(Path(sys.argv[1]),sys.argv[2])
