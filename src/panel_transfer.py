"""BNCI external scoring. Assignment histories enter only after forecasting."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from panel_fit import COMMON
from panel_native import hypotheses,masks,ROOT
from panel_windows import SITES
from spell_blind import make,source,project
from spell_blind_test import labels
from speller_decode import train
from stats_common import describe,holm

def reference(base):
    d=base/'s293fits'
    with np.load(d/'fit.npz',allow_pickle=False)as q:
        C=q['covariance'];u={k:q[k]for k in q.files if k!='covariance'}
    bk=make(base);y=labels(base,'spell17',bk)
    ids,tags,x=source(base,'spell17',bk,sites=COMMON)
    X=project(x,tags,bk)
    Y=np.concatenate([bk[k].code[:,y[i]]for i,k in zip(ids,tags,strict=True)])
    w=train(np.vstack(X),Y).w
    u['supervised']=w
    stats=[]
    for k,b in u.items():
        s=np.sqrt(w@C@w*(b@C@b))
        stats.append(dict(model=k,cosine=b@C@w/s if s>0 else np.nan))
    return u,pd.DataFrame(stats)

def center(X):
    return X-X.mean(-1,keepdims=True)

def records(base,sites):
    ix=[SITES.index(k)for k in sites]
    for f in sorted((base/'s293features').glob('*.npz')):
        group,i,j=f.stem.split('-')
        with np.load(f,allow_pickle=False)as a:
            assert list(a['channels'])==SITES
            assert not set(a.files).intersection({'target','y','chosen','hit','label'})
            for l,x in enumerate(a['physical']):
                def data(u):
                    z=u[...,ix].astype(float)
                    return center(z).reshape(len(x),-1)
                yield (group,int(i),int(j),l),x,data(a['post'][l]),data(a['pre'][l]),int(a['cycles'])
def residual(x,g):
    z=x.astype(float,copy=True)
    for j in np.unique(g):
        i=g==j;z[i]-=z[i].mean(0)
    return z
def layout(ids,mode='axis'):
    K=int(ids.max()+1)
    assert len(ids)%K==0
    g=np.arange(len(ids))//K
    if K==12 and mode=='axis':g=g*2+ids//6
    U=residual(masks(ids,K,mode),g)
    return U/np.linalg.norm(U,axis=0),g

def scores(ids,q,mode='axis'):
    A,g=layout(ids,mode)
    X=residual(q,g);n=np.linalg.norm(X,axis=0)
    s=A.T@X
    return np.divide(s,n,out=np.zeros_like(s),where=n>0)
def stats(s,k):
    tied=s>=s.max()-1.e-12
    return dict(hit=tied[k]/tied.sum(),rank=1+(s>s[k]+1.e-12).sum()+.5*((abs(s-s[k])<=1.e-12).sum()-1),
        ties=tied.sum(),score=s[k])

def forecast(base,filters):
    keys=list(filters)
    W=np.stack(list(filters.values())).T
    output={}
    for key,x,X,Z,r in records(base,COMMON):
        K=len(x)//r
        j=keys.index('rotation')
        v=X@W
        v[:,j]=np.roll(v[:,j].reshape(r,-1),K//2,axis=1).ravel()
        v[:,keys.index('pre')]=Z@filters['pre']
        output[key]=dict(x=x,K=K,full=scores(x,v),first=scores(x[:K],v[:K]),
            allpairs=scores(x,v,'unstructured')if K==12 else None,y=v[:,keys.index('full')])
    # Score every other signal for the same participant in task against
    # this record's true physical script, without inspecting any answers.
    for key,g in output.items():
        other=[k for k in output if k[:2]==key[:2]and k!=key]
        x=g['x']
        y=np.stack([output[k]['y']for k in other]).T
        g['other']=dict(zip(other,scores(x,y).T,strict=True))
    return keys,output

def evaluate(base,models):
    keys,pred=forecast(base,models)
    t=pd.read_csv(base/'s293a/trials.csv.gz')
    correct=t.set_index(['tag','person','run','trial']).target.to_dict()
    assert set(correct)==set(pred)and len(pred)==740
    rows=[]
    for k,item in pred.items():
        i=correct[k]
        tag,person,run,trial=k
        def put(name,model,s,**extra):
            rows.append(dict(tag=tag,person=person,run=run,trial=trial,stage=name,model=model,**s,**extra))
        for name in ['full','first','allpairs']:
            if item[name]is None:continue
            j=i
            if name=='allpairs':
                pair=hypotheses(12,'axis')[i]
                j=int(np.flatnonzero((hypotheses(12,'unstructured')==pair).all(1)).item())
            for label,val in zip(keys,item[name].T,strict=True):put(name,label,stats(val,j))
        for m,restrict0 in [('other',False),('different',True)]:
            q=[stats(v,i)for b,v in item['other'].items()if (not restrict0 or correct[b]!=i)]
            if q:put('full',m,pd.DataFrame(q).mean().to_dict(),matches=len(q))
    return pd.DataFrame(rows)
def report(d,out):
    q=d.groupby(['tag','stage','model','person'])[['hit','rank','score','ties']].mean()
    a=q.groupby(['tag','stage','model']).mean()
    a=a.join(d.groupby(['tag','stage','model']).agg(people=('person','nunique'),trials=('hit','size')))
    a.to_csv(out/'transfer.csv')
    print(a.reset_index().query("stage=='full'").pivot(index='model',columns='tag',values='hit').round(5).to_string())
    tests=[]
    for tag,v in d[d.stage=='full'].groupby('tag'):
        if tag=='char':continue
        t=v.pivot_table(index='person',columns='model',values='hit')
        for ref in ['flat','pre','other']:
            diff=t.full-(1/36 if ref=='flat'else t[ref])
            s=describe(diff)
            # No variance -> no positive t inference.
            if not np.isfinite(s['p']):s['p']=1.
            tests.append(dict(tag=tag,contrast=ref,**s))
    r=pd.DataFrame(tests)
    for k in ['p','sign_p']:r['holm_'+k]=holm(r[k])
    r.to_csv(out/'tests.csv',index=False)
    print(r[['tag','contrast','estimate','lo','hi','negative','positive','holm_p','holm_sign_p']].round(6).to_string(index=False))
def run(base):
    d=base/'s293out';d.mkdir(exist_ok=True)
    out=ROOT/'results/S293'
    w,z=reference(base)
    print(z.round(5).to_string(index=False))
    t=evaluate(base,w)
    t.to_csv(d/'scores.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    z.to_csv(out/'correlation.csv',index=False)
    (out/'calibration.csv').write_bytes((base/'s293fits/calibration.csv').read_bytes())
    report(t,out)
if __name__=='__main__':run(Path(sys.argv[1]))
