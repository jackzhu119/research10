"""S152. Transport a marker of past movement across cue transitions.

Conditional resampling is an offline diagnostic. The score is evaluated
once per old cue before any restriction to left/right endpoints. The
previous and the next AUC generally use *different* subsets of donors.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from pause_transfer import models,prior
from multisite_source import sha
from mi_four_eval import loads
from rank_terms import auc
from stats_common import describe,holm

def mixture(old,new,z):
    """Independent empirical draws from each previous-class distribution.

    Returns AUC for the new label, assuming only the old class matters,
    evaluated on the observed label transitions. Include repeated draws.
    """
    if not (len(old)==len(new)==len(z)) or not np.isfinite(z).all():raise ValueError
    keys=np.unique(old)
    h=np.stack([np.bincount(np.searchsorted(keys,old[new==j]),minlength=len(keys)) for j in (0,1)])
    if min(h.sum(1))==0:return np.nan
    left,right=h/h.sum(1,keepdims=True)
    a=np.full((len(keys),len(keys)),.5)
    for i,k in enumerate(keys):
        for j in range(i):
            a[i,j]=auc(z[old==k],z[old==keys[j]])
            a[j,i]=1-a[i,j]
    return right@a@left

def old_new(old,new,z):
    old=np.asarray(old);new=np.asarray(new);z=np.asarray(z)
    both=lambda x:(x==0).any() and (x==1).any()
    recovery=100*auc(-z[old==1],-z[old==0]) if both(old) else np.nan
    actual=100*auc(z[new==1],z[new==0]) if both(new) else np.nan
    theory=100*mixture(old,new,z)
    if set(old)=={0,1} and both(new):
        # Closed form when the donor is binary.
        delta=old[new==0].mean()-old[new==1].mean()
        np.testing.assert_allclose(theory,50+delta*(recovery-50),rtol=0,atol=1.e-10)
    return dict(recovery=recovery,actual=actual,donor=theory,residual=actual-theory,
            n=len(z),n_old=int((old<2).sum()),n_next=int((new<2).sum()),
            same=int((old==new).sum()))

def controls(folder,bank):
    for key in ['EyeME','Graz']:
        base=folder/(key+'Inputs')
        table=pd.read_csv(base/'receipts.csv')
        for p,g in table.groupby('person'):
            buf=[]
            for r in g.itertuples():
                f=base/r.file
                if sha(f)!=r.sha256:raise ValueError
                with np.load(f) as v:
                    assert v['valid'][:-1].all() and np.diff(v['cue']).min()>=7*v['rate']
                    n=len(v['y'])-1;sign=prior(v['delay'][:-1],bank).mean(0)
                    flags=v['flags'] if 'flags' in v else np.zeros(n+1,bool)
                    # ME041bis is missing the first donor, so original trial 2 became row 1.
                    positions=np.arange(1,n+1)+int(r.images_bad>0)
                    buf.append(pd.DataFrame(dict(old=v['y'][:-1],new=v['y'][1:],
                       parity=positions%2,beta=v['contrast'][:-1,-1,0],transfer=sign,
                       active=-v['contrast'][:-1,:3,0].mean(1),clean=~(flags[1:]|flags[:-1]),
                       concordant=not r.images_bad)))
            x=pd.concat(buf)
            if key=='EyeME':
                if x.concordant.any():yield key,'main',p,x[x.concordant]
                yield key,'all',p,x
            else:
                yield key,'main',p,x
                yield key,'clean',p,x[x.clean]

def positive(folder,bank):
    for p,v in loads(folder):
        for name in ['LR_ME','LR_MI']:
            i=v['task']==name
            yield name,'control',p,pd.DataFrame(dict(old=v['past'][i],new=v['next'][i],
                     parity=v['position'][i]%2,beta=v['contrast'][i,-1,0],
                     active=-v['contrast'][i,:3,0].mean(1),transfer=prior(v['cov'][i],bank).mean(0)))

def outcomes(stream):
    for study,subset,p,x in stream:
        for position,b in [('all',x),('first',x[x.parity==1]),('shifted',x[x.parity==0])]:
            for method in ['beta','active','transfer']:
                u=old_new(*(b[k].to_numpy() for k in ('old','new',method)))
                yield dict(study=study,subset=subset,person=p,position=position,method=method,**u)

def summarize(t,dest):
    by=['study','subset','method'];tests=[]
    for (study,subset,method),g in t.groupby(by):
        def part(a):return g[g.position==a].set_index('person')
        all_rows=part('all');f=part('first');s=part('shifted')
        metrics={'recover':all_rows.recovery-50,'forecast':f.actual-50,'shift_gain':f.actual-s.actual,'residual':f.residual,
                 'forecast_all':all_rows.actual-50,'residual_all':all_rows.residual,
                 'recover_first':f.recovery-50,'recover_shift':s.recovery-50,'shift':s.actual-50}
        for m,v in metrics.items():
            a=v.dropna().to_numpy()
            if len(a)<2:continue
            primary=subset=='main' and method=='beta' and m in ('recover','forecast','shift_gain','residual')
            tests.append(dict(study=study,subset=subset,method=method,metric=m,primary=primary,
                   excluded=len(v)-len(a),**describe(a)))
    d=pd.DataFrame(tests)
    assert sum(d.primary)==8
    d.loc[d.primary,'holm']=holm(d.loc[d.primary,'p'])
    d.to_csv(dest/'effects.csv',index=False)
    summary=t.groupby(by+['position']).agg(people=('person','size'),known_old=('recovery','count'),
          known_next=('actual','count'),edges=('n','sum'),lr_old=('n_old','sum'),lr_next=('n_next','sum'),
          same=('same','sum'),recovery=('recovery','mean'),forecast=('actual','mean'),
          expected=('donor','mean'),residual=('residual','mean'))
    summary.to_csv(dest/'scores.csv')
    print(summary.reset_index().query("method=='beta' and position=='first'").round(3).to_string(index=False))
    print(d[d.primary][['study','metric','n','estimate','lo','hi','positive','holm']].round(5).to_string(index=False))
    for name in ['LR_ME','LR_MI']:
        q=d[(d.study==name)&(d.method=='beta')&(d.metric=='forecast')].estimate.item()
        np.testing.assert_allclose(q,{'LR_ME':21.51,'LR_MI':11.85}[name],atol=.01)
def run(data,physio,model,folder,dest):
    bank=models(model)
    t=pd.DataFrame([*outcomes(controls(data,bank)),*outcomes(positive(physio,bank))])
    folder.mkdir(exist_ok=True,parents=True)
    t.to_csv(folder/'person.csv',index=False)
    summarize(t,dest)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
