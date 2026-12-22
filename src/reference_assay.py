"""S267. Task discrimination from a raw constant electrode after whole-montage CAR."""
from pathlib import Path
import sys,hashlib
import numpy as np,pandas as pd
from glove_motion import stream,triplets,movement,endpoints,PHASE,GESTURE,S,CONTRAST
from reference_transfer import moving_read,ROOT,corrected
BANDS=[(1,4),(4,8),(8,14),(14,32),(32,45),(45,95),(95,125),(1,100)]
LABEL=['d','t','a','b','g','hf','up','wide']
SENSORS=['FC1','FC1_CAR','mean','C3_CAR','active','spatial','all_CAR']
def powers(x,flat,fi,ci):
    # Eliminate DC exactly even for a digitally constant row.
    n=x.shape[1]
    assert n==1500 and flat[fi]
    w=np.fft.rfft(x-x[:,:1],axis=-1)*np.sqrt(2)/n
    p=w[~flat];u=p.mean(0);z=w-w.mean(0)
    a=len(p)/len(w)
    A=np.abs
    y=np.stack([A(w[fi])**2,A(z[fi])**2,A(u)**2,A(z[ci])**2,(A(p)**2).mean(0),
                 (A(p-u)**2).mean(0),(A(z)**2).mean(0)])
    np.testing.assert_allclose(y[0,1:],0.)
    np.testing.assert_allclose(y[1,1:],a*a*y[2,1:],atol=1.e-11)
    np.testing.assert_allclose(y[4,1:],(y[5]+y[2])[1:],atol=1.e-11)
    np.testing.assert_allclose(y[6,1:],a*(y[5]+(1-a)*y[2])[1:],atol=1.e-11)
    return np.stack([y[:,3*l:3*h].sum(1)for l,h in BANDS],axis=1)

def physical(cues,vs):
    if not vs:return np.nan,np.nan
    vals=[]
    for u,t,v in vs:
        a=[movement(u,t,v,h,S) for h in cues]
        if min(q[4][5]for q in a)==0:continue
        ps=[]
        for key in ['EI','ER']:
            k=CONTRAST[key]
            z=[(l,r,x[:,0]*s)for (l,r,x,_,_,_),s in zip(a,k,strict=True)if s]
            _,d=endpoints(*map(np.concatenate,zip(*z)),S)
            ps.append(d.min())
        vals.append(ps)
    if not vals:return np.nan,np.nan
    return np.mean(vals,axis=0)
def build(base):
    k=pd.read_csv(ROOT/'catalog/source_Moving_motion.csv')
    data=[];support=[]
    for pid in range(1,12):
        src=k[k.file.str.contains(f'Subj_{pid:02}_')].iloc[0]
        f=base/'ms'/src.dataset/src.file
        assert 'sha256:'+hashlib.sha256(f.read_bytes()).hexdigest()==src.identity
        x,names,flat,_,(at,dt,c)=moving_read(f)
        fi=names.index('FC1');ci=names.index('C3')
        codes=np.array([int(s.removeprefix('Trigger#'))for s in c])
        time=np.rint(at*500).astype('int64')
        vs=[stream(p)[:3]for p in sorted((base/'s266').glob(f'g{pid:02}?.npz'))]
        assert len(vs)==(0 if pid==9 else 2)
        for cycle,g,cues in triplets(time,codes):
            complete=cues[-1]+2500<=x.shape[1]
            key=dict(person=pid,cycle=cycle,gesture=g,glove=bool(vs))
            em,er=physical(cues*(S//500),vs)
            support.append(dict(**key,complete=complete,lowerEI=em,lowerER=er))
            if not complete:continue
            for phase,pos in zip(PHASE,cues,strict=True):
                a=powers(x[:,pos+1000:pos+2500],flat,fi,ci)
                for s,b in zip(SENSORS,a,strict=True):
                    data.append(dict(**key,phase=phase,sensor=s,**dict(zip(LABEL,b,strict=True))))
    return pd.DataFrame(data),pd.DataFrame(support)

def credit(train,y,test,target):
    """Train-only centroids. Equal division among exact minimizers."""
    mu=train.mean(0);s=train.std(0);s[s==0]=1.
    ref=np.stack([((train[y==k]-mu)/s).mean(0) for k in range(3)])
    if not np.isfinite(ref).all():raise ValueError('empty class')
    d=np.sum(((test[:,None]-mu)/s-ref)**2,axis=2)
    correct=d==d.min(1,keepdims=True)
    return correct[np.arange(len(test)),target]/correct.sum(1)
def predict(a):
    size=a.groupby(['person','cycle']).size()
    cycles=size[size==9].index
    for k in ['phase','execution','imagery']:
        b=a if k=='phase'else a[(a.phase==k)&a.set_index(['person','cycle']).index.isin(cycles)]
        P=b.person.values;C=b.cycle.values
        y=np.array([PHASE.index(u)for u in b.phase])if k=='phase'else np.array([GESTURE.index(u)for u in b.gesture])
        x=np.log1p(b[LABEL[:7]].to_numpy())
        for fold in ['cycle','person']:
            scores=np.full(len(x),np.nan)
            for p in np.unique(P):
                for j in ([None]if fold=='person'else np.unique(C[P==p])):
                    test=(P==p)if j is None else ((P==p)&(C==j))
                    train=~test if j is None else ((P==p)&(C!=j))
                    assert not np.any(train&test) and np.all(np.bincount(y[train])==np.sum(train)//3)
                    scores[test]=credit(x[train],y[train],x[test],y[test])
            assert np.isfinite(scores).all()
            for p in np.unique(P):
                yield dict(person=p,fold=fold,target=k,n=(P==p).sum(),accuracy=scores[P==p].mean())
def ranks(data):
    rows=[]
    for s,d in data.groupby('sensor'):
        for band in ['wide','b','hf']:
            w=d.pivot(index=['person','cycle','gesture','glove'],columns='phase',values=band)[PHASE]
            for key,c in CONTRAST.items():
                u=w.to_numpy()@c
                rows.append(w.index.to_frame(index=False).assign(sensor=s,band=band,contrast=key,
                      score=(np.sign(u)+1.)*.5))
    return pd.concat(rows,ignore_index=True)
def summarize(data,sup,d):
    out=ROOT/'results/S267';out.mkdir(exist_ok=True)
    a=ranks(data);primary=a[a.sensor=='FC1_CAR']
    keys=['sensor','band','contrast']
    both=a.set_index(['person','cycle','gesture','glove','contrast','band'])
    np.testing.assert_array_equal(both[both.sensor=='FC1_CAR'].score,both[both.sensor=='mean'].score)
    def grouped(h,label):
        p=h.groupby(keys+['person']).score.mean()
        w=p.groupby(keys)
        z=w.agg(['size','mean','median','min','max'])
        z['triplets']=h.groupby(keys).size()
        z['positive']=w.apply(lambda t:(t>.5).sum())
        z['negative']=w.apply(lambda t:(t<.5).sum())
        return z.reset_index().assign(subset=label)
    q=pd.concat([grouped(a,'all'),grouped(a[a.glove],'with_glove')],ignore_index=True)
    q.to_csv(out/'rank.csv',index=False)
    ch={' '.join(k):s.groupby('person').score.mean()-.5 for k,s in primary.groupby(['band','contrast'])}
    assert len(ch)==9
    r=corrected(ch);r.to_csv(out/'tests.csv',index=False)
    v=pd.DataFrame([dict(sensor=s,**z)for s,b in data.groupby('sensor') for z in predict(b)])
    v.to_csv(d/'cv.csv',index=False)
    f=v.groupby(['sensor','target','fold'])
    g=f.accuracy.agg(['size','mean','median','min','max'])
    g['trials']=f.n.sum();g['positive']=f.accuracy.apply(lambda s:(s>1/3+1.e-12).sum())
    g.to_csv(out/'cv.csv')
    rows=[]
    for phase in ['EI','ER']:
        sub=sup[sup.complete&sup.glove].copy()
        sub['verified']=sub['lower'+phase]>0
        h=primary[primary.contrast==phase].merge(sub,on=['person','cycle','gesture','glove'],validate='many_to_one')
        for (k,s),p in h.groupby(['band','verified']):
            rows.append(dict(contrast=phase,band=k,verified=s,triplets=len(p),people=p.person.nunique(),
                        nominal=p.score.mean(),equal_people=p.groupby('person').score.mean().mean()))
    pd.DataFrame(rows).to_csv(out/'physical.csv',index=False)
    z=sup.groupby(['glove','gesture']).agg(triplets=('person','size'),eeg=('complete','sum'),
          both_lower_positive=('lowerEI',lambda a:((a>0)&(sup.loc[a.index,'lowerER']>0)).sum()))
    z.to_csv(out/'support.csv')
    print(z)
    print(q[(q.subset=='all')&(q.sensor=='FC1_CAR')].round(5).to_string(index=False))
    print(r[['test','estimate','lo','hi','positive','negative','holm_p','holm_sign_p']].round(6).to_string(index=False))
    print(g['mean'].unstack(['fold','target']).round(5).to_string())
    print(pd.DataFrame(rows).round(5).to_string(index=False))
def main(base):
    d=base/'s267';d.mkdir(exist_ok=True)
    data,sup=build(base)
    data.to_csv(d/'features.csv',index=False);sup.to_csv(d/'support.csv',index=False)
    summarize(data,sup,d)
if __name__=='__main__':main(Path(sys.argv[1]))
