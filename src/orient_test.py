"""S291b EEG task evaluation of unlabelled moment fits."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from single_test import target,ground,trained,score,targetscores
from single_display import design,ROOT
from single_response import signal,CORE,VIS
from orient_fit import sample,MODELS,split
from stats_common import describe,holm

def score_all(base):
    d=base/'s291fits'
    fits={}
    for k in ('core','core_swap','pursue','pursue_swap'):
        with np.load(d/f'{k}.npz',allow_pickle=False)as z:
            fits[k]={u:z[u]for u in z.files}
    X=sample(base,VIS)
    f,g,t=split(X,VIS)
    for k in ('pursue','pursue_swap'):
        r=fits[k]
        assert set(f+g)==set(r['line'])|set(r['sign']) and list(r['test'])==t
        assert not(set(r['test']) & set(f+g))
    w=trained(base)[0]['supervised']
    outcomes={};profiles=[]
    for label,r in fits.items():
        C=r['covariance']
        for model in MODELS:
            v=r[model]
            den=np.sqrt(v@C@v*(w@C@w))
            profiles.append(dict(source=label,model=model,cosine_vs_core=float(v@C@w/den) if den>0 else np.nan))
    for name,x in X.items():
        W,B,M,U=design(x['letters'])
        post=M@signal(x['post']);pre=M@signal(x['pre'])
        for label,r in fits.items():
            if label.startswith('pursue')and name not in t:continue
            for key,v in [(k,r[k])for k in MODELS]+[('core_supervised',w)]:
                h=(pre if key=='pre'else post)@v
                outcomes[label,name,key]=targetscores(x['letters'],U,h),W
    held=ground(base,VIS)
    rows=[]
    for (src,rec,k),((s,q),W)in outcomes.items():
        actual=target(X[rec],held[rec][1])
        rows.append(dict(source=src,person=rec,model=k,**score(s,q,W,actual)))
    return pd.DataFrame(rows),pd.DataFrame(profiles)

def report(u,out):
    cols=['accuracy','joint','separate','rank','score','ties']
    key=['source','model']
    t=u.groupby(key)[cols].mean().join(u.groupby(key).agg(n=('person','size')))
    print(t.round(5).to_string())
    t.to_csv(out/'external.csv')
    tests=[]
    for src in ['core','pursue']:
        a=u[u.source==src].pivot(index='person',columns='model',values='accuracy')
        assert len(a)==(264 if src=='core'else 132)
        for method,ref in [('moment','flat'),('moment','fixed'),('moment','pre'),('vector','flat')]:
            diff=a[method]-(.2 if ref=='flat'else a[ref])
            tests.append(dict(source=src,method=method,reference=ref,**describe(diff)))
    z=pd.DataFrame(tests)
    for k in ('p','sign_p'):z['holm_'+k]=holm(z[k])
    z.to_csv(out/'tests.csv',index=False)
    print(z[['source','method','reference','estimate','lo','hi','positive','negative','holm_p','holm_sign_p']].round(5).to_string(index=False))
def run(base):
    out=ROOT/'results/S291'
    d,p=score_all(base)
    sub=base/'s291out';sub.mkdir(exist_ok=True)
    d.to_csv(sub/'scores.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    p.to_csv(out/'cosine.csv',index=False)
    for k in ['lines','moments']:
        (out/(k+'.csv')).write_bytes((base/'s291fits'/(k+'.csv')).read_bytes())
    report(d,out)
if __name__=='__main__':run(Path(sys.argv[1]))
