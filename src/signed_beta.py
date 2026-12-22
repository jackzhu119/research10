"""S220: dual interval log spectral contrast. Timing is fixed across cohorts.

For time w and hemisphere h let p(w,h) be power after spatial derivation.
In log space a fixed positive gain per side, or a common positive gain at
each time, contributes b(h) + a(w). The cross difference of log powers
annihilates either term. For two times and two sides this spans the entire
linear invariant space: each row sum and column sum has to vanish. This is
a statement about the derived series, not arbitrary electrode mixing.
"""
import numpy as np
import pandas as pd
from pathlib import Path
import sys
from multisite_source import sha
from stats_common import describe,holm
from rank_terms import auc
from eye_physiology import LEVELS

def powers(p):
    p=np.asarray(p,float)
    if p.shape[-2:]!=(4,2) or not np.isfinite(p).all() or p.min()<=0:raise ValueError
    return np.diff(np.log(p),axis=-1)[...,0]
def score(x):
    x=np.asarray(x,float)
    if x.ndim!=2 or x.shape[1]!=4 or not np.isfinite(x).all():raise ValueError
    a=x[:,:3].mean(axis=1);b=-x[:,3]
    return np.column_stack([a,b,a+b])

def checked(folder):
    for r in pd.read_csv(folder/'receipts.csv').itertuples():
        f=folder/r.file
        if sha(f)!=r.sha256 or f.stat().st_size!=r.bytes:raise ValueError('archive differs')
        with np.load(f) as v:yield r,v

def records(root):
    for r,v in checked(root/'s217'):
        if r.missing_time:continue
        np.testing.assert_array_equal(v['levels'],LEVELS)
        for tag,k in [('Eye',7),('Offset',6)]:
            yield tag+r.task,r.person,v['y'],v['beta'][:,[1,2,3,k]],0
    for r,v in checked(root/'s149/inputs'):
        for task in ['LR_ME','LR_MI']:
            m=v['task']==task
            yield 'Physio'+task[-2:],r.person,v['past'][m],v['contrast'][m,:,0],0
    for r,v in checked(root/'pause148'):
        np.testing.assert_array_equal(v['offset'][[1,2,3,5]],[.5,1.5,2.5,5.])
        np.testing.assert_array_equal(v['bands'][3],[13,30])
        sel=(v['split']=='test')&(v['y']<2)
        ix=[v['sensors'].tolist().index(k) for k in ['LAP3','LAP4']]
        use=sel&v['valid'][:,[1,2,3,5]].all(1)
        w=v['power'][use,:,:,3][:,[1,2,3,5]][:,:,ix]
        yield 'HGD',r.person,1-v['y'][use],powers(w),int(sel.sum()-use.sum())
    for st in ['Graz','Sun']:
        for r,v in checked(root/'new'/(st+'Inputs')):
            if r.day!=2:continue
            assert v['window']==5
            sel=(v['y']<2)
            use=sel&v['valid']
            yield st,r.person,v['y'][use],v['contrast'][use,:,0],int(sel.sum()-use.sum())

def unit(y,prob):
    assert set(y)=={0,1}
    pred=.5+.5*np.sign(prob);hit=np.where(y==1,pred,1-pred)
    r=hit[y==1].mean();l=hit[y==0].mean()
    return dict(BA=(l+r)/2,accuracy=hit.mean(),right=pred.mean(),sensitivity=r,specificity=l,AUC=auc(prob[y==1],prob[y==0]),
                ties=int((prob==0).sum()))

def summarize(stream):
    agg={}
    for task,i,y,x,missing in stream:
        agg.setdefault((task,i),[]).append((y,score(x),missing))
    for (task,i),b in sorted(agg.items()):
        y=np.concatenate([a for a,_,_ in b]);s=np.concatenate([a for _,a,_ in b])
        for k,m in enumerate(['active','late','difference']):
            yield dict(study=task,person=i,events=len(y),excluded=sum(z for _,_,z in b),method=m,**unit(y,s[:,k]))
def run(root,dest):
    private=root/'s220'
    for p in [private,dest]:p.mkdir(exist_ok=True,parents=True)
    t=pd.DataFrame(summarize(records(root)))
    t.to_csv(private/'person.csv',index=False)
    k=['study','method']
    s=t.groupby(k)[['BA','accuracy','right','sensitivity','specificity','AUC']].mean().join(
        t.groupby(k).agg(people=('person','nunique'),n=('events','sum'),missing=('excluded','sum'),ties=('ties','sum')))
    s.to_csv(dest/'single.csv')
    tests=[]
    for task,u in t.groupby('study'):
        for name in ['BA','AUC']:
            x=u.pivot(index='person',columns='method',values=name)
            for against,v in [('chance',.5),('active',x.active),('late',x.late)]:
                tests.append(dict(study=task,metric=name,against=against,primary=name=='BA' and not task.startswith('Offset'),
                    **describe(x.difference-v)))
    q=pd.DataFrame(tests);j=q.primary;assert j.sum()==21
    for col in ['p','sign_p']:q.loc[j,'holm_'+col]=holm(q.loc[j,col])
    q.to_csv(dest/'tests.csv',index=False)
    print(s[['BA','AUC']].unstack('method').round(4).to_string())
    print(q[j].pivot(index='study',columns='against',values=['holm_p','holm_sign_p']).round(5).to_string())
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
