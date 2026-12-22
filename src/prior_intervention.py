"""S194. Transform only the training schedules. Compare a nuisance mixture to
an average of independent prediction runs. They are different operations."""
from pathlib import Path
from itertools import permutations
import sys
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from stats_common import describe,holm
from path_forecast import online,previous
from quota import winners,normalize
from order_generalize import read
from tag_evidence import OMIT

def transform(lib,k,kind):
    if kind=='name':
        g=np.array(list(permutations(range(k))))
        return g[:,lib],(g!=np.arange(k)).all(1)
    if kind=='phase':
        p=np.arange(lib.shape[1])
        return lib[:,(p[None]+p[:,None])%len(p)].transpose(1,0,2),None
    raise ValueError

def many(x,prior,bank):
    """Batch all transformed libraries. Shapes are [intervention,run,time,class]."""
    b,n,k=x.shape
    h,p,t=bank.shape
    if n!=t:raise ValueError
    q=prior['past']+previous(prior['F'])[:,:,None]
    r=np.arange(b)[None,:,None,None];j=np.arange(n)[None,None,:,None]
    # Score at t has no effect on the mixture at the same t before X_t.
    terms=x[r,j,bank.transpose(0,2,1)[:,None]]
    weights=np.zeros_like(terms)
    weights[:,:,1:]=np.cumsum(terms[:,:,:-1],2)
    grouped=np.stack([logsumexp(weights,b=(bank==i).transpose(0,2,1)[:,None],axis=-1)
                      for i in range(k)],axis=3)-np.log(p)
    def combine(U,votes):
        a=normalize(np.logaddexp(q[None],U))
        slot=.5*(np.exp(prior['slot'])[None]+votes[:,None])
        a[:,:,0]=np.log(slot[:,:,0])
        m=normalize(a+x[None])
        return dict(past=a,now=m,slot=np.log(slot))
    count=np.eye(k)[bank].sum(1)
    return combine(grouped,count/p),combine(logsumexp(grouped,axis=0,keepdims=True)-np.log(h),
         count.sum(0,keepdims=True)/(h*p))

def recorded(y,pred):
    def at(a):
        return np.take_along_axis(a,y[None,:,:,None],axis=3)[...,0]
    u={k:at(winners(z)) for k,z in pred.items()}
    u['old']=at(pred['past'])+np.log(pred['past'].shape[-1])
    u['total']=at(pred['now'])+np.log(pred['now'].shape[-1])
    u['current']=u['total']-u['old']
    return u

def data(root):
    blocks=read(root/'FineInputs');n=(5,)*4
    for mode in [1,2]:
        for p in range(1,31):
            if p in OMIT:continue
            with np.load(root/f's193/primary-{mode}-{p:02}.npz') as z:
                ix=slice(8,12)
                x=z['raw'][ix]*z['scale'];lib=z['archive']
                assert np.array_equal(lib,np.stack([d['y'] for (_,q,a,r),d in sorted(blocks.items())
                     if q!=p and q not in OMIT and d['mode']==mode]))
                test=[blocks['Fine',p,1,r] for r in z['test_runs']]
                np.testing.assert_array_equal(x,np.stack([t['posterior_action_joint'] for t in test])*z['scale'])
                q={k:z['quota_'+k][ix] for k in ['F','slot','now','past']}
                ref={k:z['mixture_'+k][ix] for k in ['slot','now','past']}
            names=np.array([2,0,3,1])
            test_names=online(x[:,:,np.argsort(names)],n,names[lib])['mixture']
            for k,v in ref.items():np.testing.assert_allclose(v,test_names[k][:,:,names],atol=1.e-10)
            preds={}
            for kind in ['name','phase']:
                banks,derange=transform(lib,4,kind)
                var,avg=many(x,q,banks)
                for k in ref:np.testing.assert_allclose(var[k][0],ref[k],atol=1.e-10)
                preds[kind+'_changed']={k:a[1:] for k,a in var.items()}
                preds[kind+'_unknown']=avg
                if derange is not None:preds['deranged']={k:a[derange] for k,a in var.items()}
            preds['aligned']={k:a[None] for k,a in ref.items()}
            preds['quota']={k:q[k][None] for k in ref}
            y=np.stack([d['y'] for d in test])
            for method,pred in preds.items():
                metrics=recorded(y,pred)
                yield pd.DataFrame(dict(mode=mode,person=p,method=method,
                    states=len(metrics['past']),within_mode=np.repeat(np.arange(1,5),20),
                    position=np.tile(np.arange(1,21),4),**{k:a.mean(0).ravel() for k,a in metrics.items()}))

def run(root,log,dest):
    for f in [log,dest]:f.mkdir(parents=True,exist_ok=True)
    t=pd.concat(data(root),ignore_index=True)
    t.to_csv(log/'scores.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    measures=['slot','past','now','old','total','current']
    d=t.groupby(['mode','method','person'])[measures].mean()
    s=d.groupby(['mode','method']).mean()
    ref=pd.read_csv(Path(__file__).resolve().parents[1]/'results/S193/scores.csv').query(
       'sample=="primary" and region=="posterior" and window=="action" and method=="mixture"').set_index('mode')
    np.testing.assert_allclose(s.xs('aligned',level='method').values,ref[measures].values,atol=1.e-10)
    s.to_csv(dest/'summary.csv')
    t.groupby(['mode','method','position'])[measures].mean().to_csv(dest/'position.csv')
    rows=[]
    for mode in [1,2]:
        m=d.loc[mode].past.unstack('method')
        for name in ['name_changed','phase_changed']:
            rows.append(dict(mode=mode,against=name,**describe(m.aligned-m[name])))
    e=pd.DataFrame(rows)
    for k in ['p','sign_p']:e['holm_'+k]=holm(e[k])
    e.to_csv(dest/'effects.csv',index=False)
    print(s.round(5).to_string());print(e[['mode','against','estimate','lo','hi','positive','holm_p','holm_sign_p']].to_string(index=False))
if __name__=='__main__':run(*map(Path,sys.argv[1:4]))
