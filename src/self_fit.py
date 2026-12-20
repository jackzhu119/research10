"""Fit without outcome labels, then score against the held-out five categories."""
from pathlib import Path
from multiprocessing import Pool
import sys
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from stats_common import describe,holm
from trial_risk import CLASSES,CATEGORY,FEATURES,FiveWay,TableCandidate,load_coefficients,probabilities
from stream_input import heldout,stieger,known,packet,STRICT,split
from softmax import Logistic,metrics

METHODS=[*FEATURES,'Supervised','Measured']

def observe(a,y,n,start):
    """Source-fit and transfer streams cannot see the outcome vector or assignment tags."""
    cal=start+25
    model=FiveWay([packet(a,y,n,i) for i in range(start)],[packet(a,y,n,i) for i in range(start,cal)])
    records=[]
    for j in range(cal,len(y)):
        rows=model.inputs(y[j],a[j,STRICT])
        recovered=model.complete(*packet(a,y,n,j))
        for features,u in zip(rows,recovered,strict=True):
            records.append(dict(**features,index=j,reconstructed=CATEGORY[y[j]-1,u],mass=1/len(rows)))
    return records

def measured(item):
    tags,a,y,u,n,start=item
    state=TableCandidate(*known(tags),[packet(a,y,n,i) for i in range(start)])
    out={}
    for j in range(start,len(y)):
        if j>=start+25:out[j]=state.full_features(y[j],a[j,STRICT],j-start-24)
        cy,amp=packet(a,y,n,j)
        state._commit(cy,u[j],amp@state.mat)
    return out

def block(item):
    tags,a,y,u,n,start=item
    trial=observe(a,y,n,start)
    # The auxiliary table and scoring labels are assembled after all blind rows.
    truth=measured(item)
    for rec in trial:
        i=rec['index']
        rec.update(tags)
        rec['actual']=CATEGORY[y[i]-1,u[i]]
        rec['command']=y[i]
        rec.update({'measured_'+k:v for k,v in truth[i].items()})
    return trial

def assemble(out):
    df=pd.DataFrame([r for rows in out for r in rows])
    keys=['dataset','person','visit','task','block','index']
    g=df.groupby(keys,sort=False)
    df['id']=g.ngroup()
    assert (g.mass.sum()==1).all() and g.actual.nunique().max()==1
    assert np.isfinite(df.select_dtypes('number').values).all()
    return df

def train(x,response,weights):
    return Logistic().fit(x,response,weights=weights)

def parameters(a,b,dest):
    products={};coef=[]
    w=a.mass/a.groupby('person').mass.transform('sum')
    bw=b.mass.to_numpy()
    for name in METHODS:
        base=name if name in FEATURES else 'Full'
        fields=FEATURES[base]
        columns=['measured_'+c for c in fields] if name=='Measured' else fields
        y=a.actual if name in ('Measured','Supervised') else a.reconstructed
        model=train(a[columns].values,y.values,w.values)
        assert np.array_equal(model.classes,np.arange(5))
        p=np.exp(model.logprob(b[columns].values))
        z=np.zeros((b.id.max()+1,len(CLASSES)))
        np.add.at(z,b.id.values,p*bw[:,None])
        products[name]=z
        for j,k in enumerate(['intercept']+fields):
            coef.append(dict(model=name,feature=k,mean=0. if not j else model.mean[j-1],
                         scale=1. if not j else model.scale[j-1],max_gradient=model.maxgrad,**dict(zip(CLASSES,model.B[j]))))
    path=dest/'coefficients.csv'
    pd.DataFrame(coef).to_csv(path,index=False)
    standalone=load_coefficients(path)
    p=np.array([probabilities(r,standalone) for r in b[FEATURES['Full']].to_dict('records')])
    z=np.zeros_like(products['Full'])
    np.add.at(z,b.id.values,p*bw[:,None])
    np.testing.assert_allclose(z,products['Full'],atol=1e-13,rtol=1e-12)
    return products

def measure(p,y):
    lp=np.log(p);m=metrics(lp,y)
    i=np.arange(len(y))
    reached=y>0
    orth=y>=3;para=reached&~orth
    lr=logsumexp(lp[:,1:],axis=1)
    la=logsumexp(lp[:,1:3],axis=1)
    lo=logsumexp(lp[:,3:],axis=1)
    cap=np.where(reached,-lr,-lp[:,0])
    axis=np.where(reached,lr-np.where(orth,lo,la),0.)
    same=np.where(para,la-lp[i,y],0.)
    side=np.where(orth,lo-lp[i,y],0.)
    np.testing.assert_allclose(cap+axis+same+side,m['loss'],atol=1e-12,rtol=1e-12)
    hit=np.where(y==1,-lp[:,1],-logsumexp(lp[:,[0,2,3,4]],axis=1))
    sign=np.where(orth,50+50*np.sign((y-3.5)*(lp[:,4]-lp[:,3])),np.nan)
    return dict(loss=1000*m['loss'],brier=1000*m['brier'],accuracy=m['accuracy'],hit_loss=1000*hit,
                timeout=1000*cap,axis=1000*axis,same=1000*same,side=1000*side,
                sign_loss=1000*np.where(orth,side,np.nan),sign_accuracy=sign,
                **{'estimated_'+s:100*p[:,j] for j,s in enumerate(CLASSES)})

def score(df,predictions):
    target=df.drop_duplicates('id').reset_index(drop=True)
    assert np.array_equal(target.id,np.arange(len(target)))
    y=target.actual.to_numpy()
    cols=['dataset','person','task','visit','block','slot','same_axis','command','actual','id']
    out=target[cols].copy()
    out['subset']=np.select([out.slot==1,out.same_axis==1],['start','repeat'],default='changed')
    out['recovery']=(df.reconstructed==df.actual).mul(df.mass).groupby(df.id).sum()*100
    obs=pd.DataFrame({'observed_'+name:100*(y==j) for j,name in enumerate(CLASSES)})
    return pd.concat([out,obs,*[pd.DataFrame({name+'_'+k:v for k,v in measure(p,y).items()}) for name,p in predictions.items()]],axis=1)

def groups(d):
    for ds,q in d.groupby('dataset'):
        yield dict(dataset=ds,task='all',subset='all'),q
        if ds=='Forenzo':
            for task,z in q.groupby('task'):yield dict(dataset=ds,task=task,subset='all'),z
        for k,z in q.groupby('subset'):yield dict(dataset=ds,task='all',subset=k),z

def summarize(d,dest):
    results=[];contrasts=[];counts=[];calibration=[]
    for key,q in groups(d):
        g=q.groupby('person').mean(numeric_only=True)
        counts.append(dict(**key,n=len(g),events=len(q),recovery=g.recovery.mean(),
                           **{k:sum(q.actual==i) for i,k in enumerate(CLASSES)}))
        main=key['subset']=='all' and key['task']=='all'
        for k in CLASSES:
            for name in METHODS:
                t=g['observed_'+k];p=g[name+'_estimated_'+k]
                calibration.append(dict(**key,model=name,outcome=k,n=len(g),observed=t.mean(),
                                    predicted=p.mean(),bias=(p-t).mean(),person_mae=(p-t).abs().mean()))
        for metric in ['loss','brier','accuracy','hit_loss','timeout','axis','same','side','sign_loss','sign_accuracy']:
            z=pd.DataFrame({name:g[name+'_'+metric] for name in METHODS})
            for col,s in z.items():
                results.append(dict(**key,metric=metric,model=col,n=s.count(),mean=s.mean(),sd=s.std(),median=s.median()))
                if col=='Full' or (not main and metric not in ('loss','hit_loss','sign_accuracy')):continue
                delta=(s-z.Full).dropna()*(-1 if 'accuracy' in metric else 1)
                primary=main and key['dataset']!='later' and metric=='loss' and col in ('Timing','History','TimingEEG','Parallel')
                contrasts.append(dict(**key,metric=metric,model='Full',base=col,primary=primary,**describe(delta)))
    c=pd.DataFrame(contrasts)
    assert c.primary.sum()==8
    c.loc[c.primary,'holm']=holm(c.loc[c.primary,'p'])
    for f,records in [('changes',c),('scores',results),('coverage',counts),('calibration',calibration)]:
        pd.DataFrame(records).to_csv(dest/(f+'.csv'),index=False)
    s=c[(c.task=='all')&(c.subset=='all')&(c.metric=='loss')]
    print(s[['dataset','base','estimate','lo','hi','positive','holm']].round(5).to_string(index=False))

def run(base,dest,workers=1):
    dest.mkdir(exist_ok=True,parents=True)
    train_people,test_people=split()
    with Pool(workers) as pool:
        a=assemble(pool.imap(block,stieger(base,train_people,range(1,5),True)))
        b=assemble(pool.imap(block,heldout(base)))
    assert a.id.nunique()==4200 and b.id.nunique()==31775
    assert not set(a.person)&set(b[b.dataset!='Forenzo'].person)
    summary=score(a,{})
    _,q=next(groups(summary))
    d=dict(people=len(train_people),events=len(q),recovery=q.groupby('person').recovery.mean().mean())
    for j,k in enumerate(CLASSES):
        d[k]=int(sum(q.actual==j));d['reconstructed_'+k]=a.mass[a.reconstructed==j].sum()
    pd.DataFrame([d]).to_csv(dest/'training.csv',index=False)
    predictions=parameters(a,b,dest)
    summarize(score(b,predictions),dest)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else 1)
