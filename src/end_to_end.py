"""S46. Two independent implementations of learned-law feature construction and scoring."""
from pathlib import Path
import json,sys
from multiprocessing import Pool
from functools import partial
import numpy as np
import pandas as pd
from scipy.special import softmax
from controller import Replay
from trial_risk import CATEGORY,FEATURES,CLASSES,TableCandidate
from softmax import Logistic
from stream_input import STRICT,STEP,split,ROOT,stieger,forenzo
from inverse_data import process
from inverse_projection import project,score
from mixed_evaluation import combine
from stop_mixture import refit,name_models
from profile_audit import by_native
from forecast_stream import ForecastStream,CHANNELS,load
from self_fit import measure
from stats_common import describe,holm

HEADS=['Prompt','Timing','History','TimingEEG','Full']

def law(w,r,mode):
    source=abs(r).argmax(axis=0)
    refs=['H','H'] if mode=='H' else ['H','V']
    return dict(weight=(r.T@w).tolist(),references=[refs[k] for k in source])

def learned_models(base,pool):
    authors=pd.read_csv(ROOT/'results/S42/weights.csv')
    a=authors[(authors.dataset=='Stieger')&authors.selected].sort_values('axis')
    assert len(a)==2 and a.source_axis.tolist()==['x','y'] and a.fit.unique().tolist()==['H']
    models={'source':[law(a[list(CHANNELS)].values,np.eye(2),'H')]}
    estimates=pd.read_csv(ROOT/'results/S44/weights.csv')
    blocks=[(None,d) for _,d in pool.imap(process,enumerate(forenzo(base)))]
    for j,group in enumerate(['primary','reverse']):
        z=estimates[estimates.split==group]
        assert z.ties.eq(1).all() and z.source_axis.equals(z.axis)
        models[group]=[law(g.sort_values('axis')[list(CHANNELS)].values,np.eye(2),'own') for _,g in z.groupby('cluster')]
        seed=440000+j*10000
        _,d,_=combine(blocks,np.random.default_rng(seed),j==0)
        design=d.design('own')
        w=refit((design,seed+3000,None))
        names=name_models(design,d.cmd,[w],np.zeros(len(np.unique(d.block)),int))[0]
        assert len(names)==1
        models['one_'+group]=[law(w,names[0],'own')]
    return models

class Learned(TableCandidate):
    def __init__(self,obj,a,y,n,start):
        self.channels=6
        self.mat=np.array(obj['weight']).T
        self.refs=obj['references']
        self.memory=Replay(2)
        self.table=np.zeros((4,5));self.counts=np.zeros((2,4))
        self.initial=None;self.prev=None
        for i in range(start):
            self.memory.observe(y[i],a[i,STEP:STEP+n[i]]@self.mat)
        self._refresh()
    def _commit(self,y,u,x):
        a,b=(x.mean(0)-self.mu)/self.sd
        self.uncapped=int(np.argmax([a,-a,b,-b])+1)
        super()._commit(y,u,x)
    def _refresh(self):
        z=self.memory.references()
        r=np.stack([z[k][:,j] for j,k in enumerate(self.refs)],axis=1)
        self.mu=r[0];self.sd=np.sqrt(r[1]-r[0]**2)

def representation(a,y,n,start,models,witness=None):
    """Return inferred labels and availability-restricted features, with no metadata or u."""
    test=start+25
    states=[Learned(t,a,y,n,start) for t in models]
    distances=[]
    for state in states:
        radius=[]
        for i in range(start,test):
            x=a[i,STEP:STEP+n[i]]
            if n[i]<151:
                d=(x.sum(0)@state.mat-len(x)*state.mu)/state.sd
                radius.append(np.max(abs(d)))
            state.complete(y[i],x)
        r=np.array(radius)
        ii,jj=np.triu_indices(len(r),1)
        den=r[ii]+r[jj]
        frac=np.divide(r[ii]-r[jj],den,out=np.zeros(len(ii)),where=den>0)
        distances.append(float(np.mean(frac**2)) if len(ii) else 0.)
    indices=np.where(np.array(distances)==min(distances))[0]
    # All observed calibration blocks have a unique winner. Reject rather than break an unexpected tie here.
    assert len(indices)==1
    model=states[indices[0]]
    result=[];reconstructed=[]
    for j in range(test,len(y)):
        result.append(model.full_features(y[j],a[j,STRICT],j-test+1))
        recovered=model.complete(y[j],a[j,STEP:STEP+n[j]])
        reconstructed.append(CATEGORY[y[j]-1,recovered])
        if witness is not None:witness.append(model.uncapped)
    return pd.DataFrame(result),np.asarray(reconstructed),distances,indices[0]

def source_fit_row(item,family):
    meta,a,y,_,n,start=item
    d,proxy,_,_=representation(a,y,n,start,family)
    d['proxy']=proxy;d['person']=meta['person']
    return d

def fit(a):
    w=1/a.groupby('person').person.transform('size')
    heads={}
    for name in HEADS:
        fields=FEATURES[name]
        m=Logistic().fit(a[fields].values,a.proxy.values,w.values)
        assert np.array_equal(m.classes,np.arange(5))
        heads[name]=dict(features=fields,mean=m.mean.tolist(),scale=m.scale.tolist(),coefficients=m.B.tolist(),gradient=m.maxgrad)
    return heads

def apply(d,head):
    z=(d[head['features']].to_numpy()-head['mean'])/head['scale']
    return softmax(np.column_stack([np.ones(len(z)),z])@head['coefficients'],axis=1)

def check_stream(a,y,n,start,group,bundle):
    def packet(i):return y[i],a[i,STEP:STEP+n[i]]
    m=ForecastStream(bundle,group,[packet(i) for i in range(start)],[packet(i) for i in range(start,start+25)])
    predictions=[];actions=[]
    for j in range(start+25,len(y)):
        p=m.predict(y[j],a[j,STRICT])
        predictions.append(list(p.values()))
        pred=m.finish(packet(j)[1])
        actions.append(CATEGORY[y[j]-1,np.argmax(pred)])
    return np.array(predictions),np.array(actions),m.losses,m.selected

def evaluate(job,bundle,heads):
    group,item=job
    meta,a,y,u,n,start=item
    laws=bundle['families']
    recap=[]
    d,proxy,cost,idx=representation(a,y,n,start,laws[group],recap)
    forecasts={k:apply(d,h) for k,h in heads.items()}
    if group!='source':
        for name,family in [('Single','one_'+group),('Unadapted','source')]:
            dx,_,_,_=representation(a,y,n,start,laws[family])
            forecasts[name]=apply(dx,heads['Full'])
    p,decision,loss,winner=check_stream(a,y,n,start,group,bundle)
    np.testing.assert_allclose(forecasts['Full'],p,atol=5e-12,rtol=1e-11)
    np.testing.assert_array_equal(proxy,decision)
    np.testing.assert_allclose(loss,cost,atol=1e-10,rtol=1e-10)
    assert list(winner)==[idx]
    # Outcomes and task labels first enter retrospective scoring.
    truth=CATEGORY[y[-25:]-1,u[-25:]]
    stats=dict(person=meta['person'],task=meta['task'],group=group,cohort=meta['dataset'])
    stats.update(uncapped=sum((truth>0)&(u[-25:]==recap)),events=len(truth),reached=sum(truth>0),recovered=sum((truth==proxy)&(truth>0)),
                 probability_error=float(np.max(abs(forecasts['Full']-p))),cost_error=max(abs(loss-cost)))
    data=pd.DataFrame(dict(person=meta['person'],task=meta['task'],group=group,cohort=meta['dataset'],
         outcome=truth,slot=np.arange(25)+1,chosen=idx))
    observations=pd.DataFrame({'observed_'+y:100*(truth==i) for i,y in enumerate(CLASSES)})
    out=pd.concat([data,observations,*[pd.DataFrame({m+'_'+k:v for k,v in measure(p,truth).items()})
               for m,p in forecasts.items()]],axis=1)
    return stats,out

def evaluation_data(base):
    for item in stieger(base,split()[1],range(1,5),True):yield 'source',item
    for info,item in by_native(base,ROOT/'results/S27/source.csv'):
        if not info['kept']:item[0]['dataset']='anomalies'
        yield ('primary' if info['person']%2==0 else 'reverse'),item

def summarize(d,check,dest):
    coverage=[];scores=[];calibration=[];changes=[]
    for (ds,g),q in check.groupby(['cohort','group']):
        by=q.groupby('person')[['reached','uncapped']].sum()
        pct=100*(by.uncapped/by.reached).mean()
        if ds=='early':
            prior=pd.read_csv(ROOT/'results/S42/scores.csv').query('dataset=="Stieger" and model=="Selected" and metric=="reached"')
            np.testing.assert_allclose(pct,prior.iloc[0]['mean'],atol=1e-9)
        elif ds=='Forenzo':
            prior=pd.read_csv(ROOT/'results/S44/scores.csv').query('split==@g and method=="Mixture" and metric=="reached" and task=="all"')
            np.testing.assert_allclose(pct,prior.iloc[0]['mean'],atol=1e-9)
        coverage.append(dict(dataset=ds,group=g,people=q.person.nunique(),blocks=len(q),events=q.events.sum(),recheck_pct=pct,
             reached=q.reached.sum(),recovered=q.recovered.sum(),max_probability_difference=q.probability_error.max(),
             max_calibration_difference=q.cost_error.max()))
    assert len(d[d.cohort=='early'])==8200 and len(d[d.cohort=='Forenzo'])==9225 and len(d[d.cohort=='anomalies'])==150
    for ds,table in d.groupby('cohort'):
        methods=HEADS+(['Single','Unadapted'] if ds!='early' else [])
        for group,q in list(table.groupby('group'))+([('both',table)] if ds=='Forenzo' else []):
            for task,r in [('all',q)]+(list(q.groupby('task')) if ds=='Forenzo' and group=='both' else []):
                key=dict(dataset=ds,split=group,task=task)
                g=r.groupby('person').mean(numeric_only=True)
                for k in CLASSES:
                    a=g['observed_'+k];b=g['Full_estimated_'+k]
                    calibration.append(dict(**key,outcome=k,n=len(g),observations=len(r),observed=a.mean(),
                                            predicted=b.mean(),person_mae=(a-b).abs().mean()))
                for metric in ['loss','brier','hit_loss','accuracy','timeout','axis','same','side','sign_accuracy','sign_loss']:
                    z=pd.DataFrame({k:g[k+'_'+metric] for k in methods})
                    for name,s in z.items():
                        scores.append(dict(**key,method=name,metric=metric,events=len(r),n=s.count(),mean=s.mean(),sd=s.std()))
                        if ds=='anomalies' or name=='Full' or (task!='all' and metric!='loss'):continue
                        delta=(s-z.Full).dropna()*(-1 if 'accuracy' in metric else 1)
                        primary=(group in ('primary','source') and metric=='loss' and task=='all' and
                                 name in ('Timing','History','TimingEEG','Single'))
                        changes.append(dict(**key,metric=metric,model='Full',base=name,primary=primary,**describe(delta)))
    x=pd.DataFrame(changes)
    assert x.primary.sum()==7
    x.loc[x.primary,'holm']=holm(x.loc[x.primary,'p'])
    for name,rows in [('coverage',coverage),('scores',scores),('changes',x),('calibration',calibration)]:
        pd.DataFrame(rows).to_csv(dest/(name+'.csv'),index=False)
    print(x[x.primary][['dataset','split','base','estimate','lo','hi','positive','holm']].round(6).to_string(index=False))
    print(pd.DataFrame(scores).query('metric=="loss" and task=="all"').pivot(index=['dataset','split'],columns='method',values='mean').round(3).to_string())

def run(base,dest,jobs):
    dest.mkdir(exist_ok=True,parents=True)
    with Pool(jobs) as pool:
        laws=learned_models(base,pool)
        src=stieger(base,split()[0],range(1,5),True)
        a=pd.concat(pool.imap(partial(source_fit_row,family=laws['source']),src),ignore_index=True)
        assert len(a)==4200 and a.person.nunique()==21
        heads=fit(a)
        bundle=dict(schema=1,classes=list(CLASSES),channels=list(CHANNELS),families=laws,head=heads['Full'])
        path=dest/'models.json'
        path.write_text(json.dumps(bundle,indent=2,allow_nan=False)+'\n')
        (dest/'comparators.json').write_text(json.dumps(heads,indent=2,allow_nan=False)+'\n')
        restored=load(path)
        checks=[];frames=[]
        for log,forecast in pool.imap(partial(evaluate,bundle=restored,heads=heads),evaluation_data(base)):
            checks.append(log);frames.append(forecast)
    summarize(pd.concat(frames,ignore_index=True),pd.DataFrame(checks),dest)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else 1)
