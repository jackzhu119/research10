"""S553. Copy-prompt controls on real BCIAUT held blocks. No pilot donors."""
import numpy as np
import pandas as pd
from first_order import BASE,ROOT,tab
from bciaut_blind import name,reference
from bciaut_scores import OUT as SCORES
from verify_bciaut_scores import verify,order_objects,correct
from appliance_eeg import idx,interval

OUT=BASE/'s553out'


def read():
    orders=[];targets=[];scores=[]
    for p in range(2,16):
        for v in range(1,8):
            f=name(p,v)
            d=reference(f,'test')
            with np.load(SCORES/'scores'/f)as z:
                t=z['official'][:,0]
            ordered=order_objects(t[:,None],d['flash'])[:,:,:,0]
            orders.append(d['flash'].reshape(50,-1,8)[:,0,:])
            targets.append(d['object'])
            scores.append(np.stack([ordered[:,0],ordered.sum(1)]))
    order=np.array(orders).reshape(14,7,50,8)
    obj=np.array(targets).reshape(14,7,50)
    first=(order==obj[:,:,:,None]).argmax(3)
    return order,obj,first,np.array(scores).reshape(14,7,2,50,8)


def counts(examples):
    return (examples[:,:,None]==np.arange(8)).sum(0)


def rate(score,z):
    return correct(score[:,:,None],z)[:,0]


def assess(order,obj,first,w):
    out=[]
    for p,v in np.ndindex(14,7):
        y=obj[p,v]
        for kind,label in [('object',obj),('position',first)]:
            for source,data in [('peers',label[np.arange(14)!=p,v]),('history',label[p,:v])]:
                h=counts(data)
                for j,exposure in enumerate(['first','all']):
                    vote=w[p,v,j]
                    u=rate(vote,y)
                    results=[]
                    for raw in (h,np.roll(h,1,axis=0)):
                        prior=np.log(.5+raw)
                        if kind=='position':
                            prior=np.take_along_axis(prior,np.argsort(order[p,v],axis=1),axis=1)
                        a=rate(prior,y)
                        b=rate(vote+prior,y)
                        results.append([a.mean(),b.mean()])
                    (a,b),(c,d)=results
                    out.append(dict(person=p,visit=v,exposure=exposure,source=source,kind=kind,rows=len(y),eeg=u.mean(),
                         prior=a,shifted=c,design_delta=a-c,combined=b,gain=b-u.mean(),over_shift=b-d))
    return pd.DataFrame(out)


def repeated(inputs):
    z=inputs.reshape(98,-1)
    same=(z[:,None]==z[None,:]).all(axis=2)
    x=np.arange(98)
    eq=np.triu(same,1)
    sameperson=x[:,None]//7==x[None,:]//7
    samevisit=x[:,None]%7==x[None,:]%7
    return dict(visits=len(z),distinct=np.unique(z,axis=0).shape[0],matched_visit_pairs=eq.sum(),
           longitudinal=(eq&sameperson).sum(),peer_visit=(eq&samevisit).sum())


def run():
    verify()
    o,t,h,w=read()
    a=assess(o,t,h,w)
    OUT.mkdir(exist_ok=True)
    a.to_csv(OUT/'visits.csv',index=False)
    entries=[]
    for key,d in [('object',t),('position',h),('first_stimuli',o)]:
        entries.append(dict(kind=key,**repeated(d)))
    tab(553,'duplicates',entries)
    b=o.reshape(98,50,8)
    eq=(b[:,None]==b[None,:]).all(3)
    i,j=np.triu_indices(len(b),1)
    tab(553,'orders',[dict(visit_pairs=len(i),blocks=eq.shape[2],equal=eq[i,j].sum(),
       distinct_rotations=np.unique(b.reshape(-1,8),axis=0).shape[0],expected_if_uniform=len(i)*50/40320)])
    summary=[]
    for (expo,kind,source),d in a.groupby(['exposure','kind','source']):
        table=d.groupby('person')[['eeg','prior','shifted','design_delta','combined','gain','over_shift']].mean()
        rec=dict(exposure=expo,prior_type=kind,source=source,people=len(table),visits=len(d),rows=d.rows.sum())
        boot=idx(expo,[0]*len(table),seed=553)
        for k in table:
            x=interval(table[k].to_numpy(),boot)
            rec[k]=x['estimate']
            if k in ('design_delta','gain','over_shift'):
                rec[k+'_lower']=x['ci025'];rec[k+'_upper']=x['ci975']
        summary.append(rec)
    tab(553,'check',summary)
    print(pd.DataFrame(summary)[['exposure','source','prior_type','eeg','prior','design_delta','combined','gain']].round(6).to_string(index=False))


if __name__=='__main__':run()
