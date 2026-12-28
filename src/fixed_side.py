"""S578. Evaluate a hand chosen with strictly separate labels, never used by the readout."""
import sys
import numpy as np
import pandas as pd
from rest_compare import MAIN, DEST, tab, ROOT, assess, holm, read, roster


def recall(y,s):
    if set(y)!={0,1}:raise ValueError('Need both hands')
    return np.stack([(s[:,y==0]<=0).mean(1),(s[:,y==1]>0).mean(1)],axis=1)


def weak(identify,truth,control,treated):
    choose=identify<=identify.min(1,keepdims=True)
    weights=choose/choose.sum(1,keepdims=True)
    vals=dict(left_selected=(weights[:,0]==1).sum(),right_selected=(weights[:,1]==1).sum(),
              ties=(weights[:,0]==.5).sum())
    for name,u in [('zero',control),('cal',treated)]:
        q=recall(truth,u)
        vals[name+'_weak']=np.sum(weights*q,axis=1).mean()
        vals[name+'_other']=np.sum((1-weights)*q,axis=1).mean()
        vals[name+'_ba']=q.mean()
        np.testing.assert_allclose(vals[name+'_ba'],.5*(vals[name+'_weak']+vals[name+'_other']),atol=1.e-12)
    return vals


def run(tag):
    summaries=[];tests=[]
    for name,keys in roster(tag):
        store=[]
        for i,k in enumerate(keys):
            y,d=read(k)
            for h in ('full','intact'):
                ref=d[h+'_rest']if h+'_rest'in d else d[h+'_pre']
                plans=[('prefix',y[d['prefix']],d[h][:,d['prefix']],~d['prefix'])]
                if '_test'in name:
                    yt,w=read(k.replace('-test','-train'))
                    plans.append(('offline',yt,w[h],np.ones(len(y),bool)))
                for label,look,source,valid in plans:
                    if len(np.unique(look))!=2:continue
                    z=d[h][:,valid]
                    m=weak(recall(look,source),y[valid],z,z-ref[:,None])
                    store.append(dict(i=i,head=h,identification=label,**m))
        out=pd.DataFrame(store)
        out.to_csv(DEST/f'weak-{name}.csv',index=False)
        for (h,when),g in out.groupby(['head','identification']):
            pre=dict(dataset=name,head=h,identification=when)
            counts={k:g[k].sum()for k in ('left_selected','right_selected','ties')}
            levels={k:g[k].mean()for k in g if k.startswith(('zero_','cal_'))}
            summaries.append(dict(**pre,n=len(g),missing=len(keys)-len(g),**counts,**levels))
            for r in ('weak','other','ba'):
                v=(g['cal_'+r]-g['zero_'+r]).to_numpy()
                tests.append(dict(**pre,side=r,**assess(v,578)))
    tab(578,'levels_'+tag,summaries)
    tab(578,'changes_'+tag,tests)


def conclude():
    a=pd.concat([pd.read_csv(ROOT/f'results/S578/changes_{tag}.csv')for tag in ('base','1')])
    b=a[a.dataset.isin(MAIN)&(a.identification=='prefix')&(a.side=='weak')].copy()
    assert len(b)==4
    b['holm']=holm(b.p_sign)
    tab(578,'primary',b)
    print(b.to_string(index=False))


if __name__=='__main__':
    if sys.argv[1]=='primary':conclude()
    else:run(sys.argv[1])
