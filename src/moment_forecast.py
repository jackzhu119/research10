"""S77. Forecasting in four frames of reference, crossing the zero and the SD."""
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from boundary_forecast import BASE
from repr_blocks import READERS,jobs
from null_projection import split
from memory_boundary import law
from clock_exit import models
from softmax import Logistic,metrics
from stats_common import describe,holm

OLD=['Pilot','Recent','Frozen']
METHODS=['Matched','Reflected',*OLD,*[k+s for k in OLD for s in ['_new_zero','_new_sd']]]

def cross(values,exact,alternatives):
    mu,sd=exact
    def z(m,s):
        if np.any(s<=0):raise ValueError('Need strictly positive scale')
        return np.arcsinh((values-m)/s)
    r={'Matched':z(mu,sd),'Reflected':z(2*alternatives['Recent'][0]-mu,sd)}
    for k,(m,s) in alternatives.items():
        r.update({k:z(m,s),k+'_new_zero':z(mu,s),k+'_new_sd':z(m,sd)})
    return r

def features(a,pre,rule,run,horizontal):
    ix,mom=models(a,{'exact':rule,'P':('carry','P',1500)},run)
    def read(key):
        m,v=mom[key][:,0].T
        return m,np.sqrt(v-m*m)
    m,s=read('exact')
    warm=np.concatenate([x for j,x in zip(a.run,a.x,strict=True) if j==1])
    m0=warm.mean();s0=warm.std()
    alt={'Pilot':(m0,s0),'Recent':read('P'),'Frozen':(m[0],s[0])}
    z=cross(pre[ix,2,0],(m,s),alt)
    sign=3-2*a.command[ix]
    prev=np.r_[0,3-2*a.command[ix[:-1]]]
    t=dict(horizontal=horizontal,right_up=sign,slot=np.arange(len(ix))+1,prev=sign*prev,
        prev_length=np.r_[0,a.n[ix[:-1]]]/a.cap,level=(m0-m)/s0,
        difference=(alt['Recent'][0]-m)/s,**{k:sign*v for k,v in z.items()})
    return ix,pd.DataFrame(t)

def collect(job):
    base,ds,p,train=job
    frames=[]
    for b in READERS[ds](base,p):
        if b.dim==2 or (ds=='Stieger' and (b.visit<=4)!=train):continue
        rep,rule=law(b)
        a=b.project(rep);pre=b.early(rep)
        for run in [2,3]:
            ix,t=features(a,pre,rule,run,int(b.axis=='LR'))
            edge=b.actual[ix];assert (edge>=0).all()
            t['label']=np.where(edge==0,0,np.where(edge==b.command[ix],1,2))
            t['signed']=np.where(edge==0,0,3-2*edge)
            frames.append(t.assign(person=b.person,dataset='training' if train else ds,task=b.task,run=run))
    return pd.concat(frames,ignore_index=True)

def design(t,k):
    if k=='Control':return t[BASE].values
    return np.column_stack([t[BASE].values,t[k].values,abs(t[k].values)])

def evaluate(t):
    tr=t[(t.run==3)&(t.dataset=='training')]
    te=t[(t.run==3)&(t.dataset!='training')]
    assert tr.person.nunique()==21 and len(tr)==8400
    assert len(te)==28700+7499+7000
    w=1/tr.groupby('person').person.transform('size').values
    models={k:Logistic().fit(design(tr,k),tr.label.values,w) for k in METHODS+['Control']}
    records=[]
    for mode in ['refit','same_head']:
        for key in METHODS+(['Control'] if mode=='refit' else []):
            m=models[key if mode=='refit' else 'Matched']
            scores=metrics(m.logprob(design(te,key)),te.label.values)
            for col in ['loss','brier']:scores[col]*=1000
            records.append(te[['dataset','person','task']].assign(mode=mode,model=key,**scores))
    return pd.concat(records,ignore_index=True)

def decompose(z,k):
    a=z[k];b=z['Matched'];c=z[k+'_new_zero'];d=z[k+'_new_sd']
    zero=.5*((a-c)+(d-b));scale=.5*((a-d)+(c-b))
    np.testing.assert_allclose(zero+scale,a-b,atol=1.e-12)
    return {'zero':zero,'scale':scale,'interaction':c+d-a-b}

def summarize(d):
    out=[];avg=[]
    for (ds,mode),t in d.groupby(['dataset','mode']):
        for metric in ['loss','brier','accuracy']:
            z=t.groupby(['person','model'])[metric].mean().unstack()
            info=dict(dataset=ds,mode=mode,measure=metric)
            for k in z:
                avg.append(dict(**info,model=k,people=len(z),mean=z[k].mean(),median=z[k].median()))
                if k=='Matched':continue
                values={'total':z[k]-z.Matched}
                if k in OLD:values.update(decompose(z,k))
                for name,v in values.items():
                    primary=metric=='loss' and mode=='refit' and name=='total' and k in ['Recent','Frozen']
                    out.append(dict(**info,comparator=k,term=name,primary=primary,
                               **describe(v*(-1 if metric=='accuracy' else 1))))
    o=pd.DataFrame(out);assert o.primary.sum()==6
    o.loc[o.primary,'holm']=holm(o.loc[o.primary,'p'])
    return o,pd.DataFrame(avg)

def diagnose(t):
    out=[]
    for (ds,r),g in t.groupby(['dataset','run']):
        for col in ['level','difference']:
            a=g[col];y=g.signed;x=g.right_up
            # The same signed history in native and request-centered coordinates.
            for k,z in [('sd2',a*a),('side',a*y),('cue',a*x),('toward_hit',a*x*(g.label==1)),
                        ('toward_error',a*x*(g.label==2)),('toward_timeout',a*x*(g.label==0))]:
                out.append(dict(dataset=ds,run=r,events=len(g),type=col,outcome=k,**describe(z.groupby(g.person).mean())))
    return pd.DataFrame(out)

def run(base,dest,n):
    train,test=split()
    inputs=[(*j,j[1]=='Stieger' and j[2] in train) for j in jobs(base) if j[1]!='Wang']
    with ProcessPoolExecutor(max_workers=n) as pool:r=pd.concat(pool.map(collect,inputs),ignore_index=True)
    assert set(r[r.dataset=='training'].person)==set(train)
    assert set(r[r.dataset=='Stieger'].person)==set(test)
    diag=diagnose(r);effects,means=summarize(evaluate(r))
    dest.mkdir(exist_ok=True,parents=True)
    for name,t in [('diagnostics',diag),('changes',effects),('metrics',means)]:
        t.to_csv(dest/(name+'.csv'),index=False)
    q=effects.query("mode=='refit' and measure=='loss' and comparator in ['Recent','Frozen','Pilot','Reflected','Control'] and term!='interaction'")
    print(q[['dataset','comparator','term','estimate','lo','hi','positive','holm']].round(4).to_string(index=False))
    print(diag.query("outcome in ['sd2','side','cue'] and type=='level'").pivot(index=['dataset','run'],columns='outcome',values='estimate').round(5))
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
