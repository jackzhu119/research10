"""S692. Each of the four training sets evaluated on both unchanged tests."""
import numpy as np,pandas as pd
from scipy.stats import rankdata
from timing_fit import (SPLIT,TRAIN,READ,REPS,confirm,record,path,sessions,BASE,ROOT,KINDS,
                         save,seal,tab,ProcessPoolExecutor)
from impact_value import stats,finish


def session(key):
    g,i,s=key
    with np.load(path(SPLIT,*key))as a:q=a['query']
    with np.load(path(TRAIN,*key))as a:x=a['scores']
    assert x.shape==(REPS,2,4,*q.shape[1:])
    # The first ID of U is the single target. Check the individual outcome linkage.
    r=record(*key)
    y=r['y'][q]
    assert (y[...,0]==1).all()and not y[...,1:].any()
    pair=2*(x[...,0,None]>x[...,1:]).astype(np.int8)+(x[...,0,None]==x[...,1:])
    independent=rankdata(x,axis=-1,method='average')[...,0]-1
    np.testing.assert_array_equal(2*independent,pair.sum(-1))
    assert not np.any(~np.isfinite(x))
    rows=[]
    for h,head in enumerate(KINDS):
        p=pair[:,h]
        # iteration x queried repetition x character x nontarget
        near=np.stack([p[:,0,0],p[:,1,1]],axis=1)
        far=np.stack([p[:,1,0],p[:,0,1]],axis=1)
        control=np.stack([p[:,2,0],p[:,3,1]],axis=1)
        opposite=np.stack([p[:,3,0],p[:,2,1]],axis=1)
        assert near.shape==far.shape==control.shape==opposite.shape
        a=near-far;b=control-opposite
        np.testing.assert_allclose(.5*a.mean(),.25*(p[:,0,0]-p[:,1,0]+p[:,1,1]-p[:,0,1]).mean())
        rows.append(dict(dataset=g,model=head,person=i,session=s,mode=r['n'],commands=len(r['target']),
                pairs=near.size,near=.5*near.mean(),far=.5*far.mean(),displaced=.5*control.mean(),
                distant_displaced=.5*opposite.mean(),proximity=.5*a.mean(),placebo=.5*b.mean(),
                excess=.5*(a-b).mean(),first=.5*a[:,0].mean(),second=.5*a[:,1].mean(),
                improved=int((a>0).sum()),worse=int((a<0).sum()),ties=int((p==1).sum())))
    return rows


def main():
    confirm()
    READ.mkdir(exist_ok=True)
    with ProcessPoolExecutor(3)as pool:t=pd.DataFrame([r for a in pool.map(session,list(sessions()))for r in a])
    t.to_csv(READ/'sessions.csv',index=False,float_format='%.17g')
    assert t.pairs.sum()==2*pd.read_csv(ROOT/'results/S692/coverage.csv').pairs.sum()
    assert abs(t.proximity-t.placebo-t.excess).max()<1.e-14
    assert abs(t.proximity-(t['first']+t['second'])/2).max()<1.e-14
    cols=['near','far','displaced','distant_displaced','proximity','placebo','excess','first','second']
    p=[];agg=[];layouts=[]
    for (g,m),z in t.groupby(['dataset','model']):
        person=z.groupby('person')[cols].mean()
        info=dict(dataset=g,model=m)
        for name in ['proximity','excess']:
            p.append(dict(**info,metric=name,**stats(person[name],692)))
        agg.append(dict(**info,n=len(person),commands=z.commands.sum(),pairs=z.pairs.sum(),
                 **person.mean().to_dict(),improved=z.improved.sum(),worse=z.worse.sum(),ties=z.ties.sum()))
        for n,q in z.groupby('mode'):
            layouts.append(dict(**info,mode=n,people=q.person.nunique(),**q[cols].mean().to_dict()))
    assert len(p)==12
    tab(692,'levels',agg);tab(692,'modes',layouts)
    finish(692,p)
    print(pd.read_csv(ROOT/'results/S692/primary.csv').round(6).to_string(index=False))
    print(pd.DataFrame(agg)[['dataset','model','near','far','proximity','placebo','excess','improved','worse']].round(6).to_string(index=False))


if __name__=='__main__':main()
