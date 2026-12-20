"""S79. One order-selected sparse bundle for an anonymous multi-study stream."""
import json,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from end_to_end import apply,fit,check_stream,representation
from forecast_stream import CHANNELS,load
from wide_data import LABELS,stg_blocks,fer_blocks,ROOT
from stream_input import split,STEP,STRICT,stieger,forenzo
from trial_risk import CLASSES,CATEGORY
from self_fit import measure
from stats_common import describe,holm

def compress(s):
    assert set(s.method)=={'Selected','Single'}
    if not (s.ties==1).all():raise ValueError('Only uniquely oriented laws in this bundle')
    use=[x for x in LABELS if (s[x]!=0).any()]
    if set(use)!=set(CHANNELS):raise ValueError('Discovered support differs from the portable six')
    result={}
    for key,d in s.groupby('method'):
        family=[]
        for _,g in d.groupby('cluster'):
            q=g.sort_values('axis')
            assert q.axis.tolist()==['x','y'] and q.ref.nunique()==1
            ref=q.ref.iloc[0]
            if ref not in ('H','V','own'):raise ValueError('History not supported')
            r={'H':'HH','V':'VV','own':'HV'}[ref]
            family.append(dict(weight=q[list(CHANNELS)].values.astype(int).tolist(),
                            references=[r['xy'.index(k)] for k in q.source_axis]))
        result[key]=family
    return result

def bundle():
    w=pd.read_csv(ROOT/'results/S78/weights.csv')
    # Exclude all retrospective matching and evaluation fields.
    cols=['method','cluster','ties','ref','axis','source_axis']+LABELS
    return compress(w.loc[w.case=='combined',cols])

def source_rows(base):
    # Locate the corresponding native six-column block by its acquisition keys.
    first,last=split()
    for train,people in [(True,first),(False,last)]:
        for b in stg_blocks(base,people):
            yield train,('MI',100+b.person,b.visit,b.block),b
    for t in ['MI','OSA','MIOSA','MIOSA1','MIOSA2']:
        for b in fer_blocks(base,range(1,26),t):
            yield bool(b.person%2),(t,b.person,b.visit,b.block),b

def inputs(base,train):
    index=[LABELS.index(k) for k in CHANNELS]
    for is_train,key,b in source_rows(base):
        if train!=is_train:continue
        a=np.full((len(b.command),STEP+151,len(index)),np.nan)
        a[:,STRICT]=b.pre[:,2,:,1][:,None,index]
        for i,q in enumerate(b.steps):a[i,STEP:STEP+len(q)]=q[:,index]
        yield key,a,b.command,b.actual,b.n,len(b.n)-50

def calculate(job):
    row,laws=job
    key,a,y,u,n,start=row
    # The feature calls receive neither a cohort key nor the observed outcome.
    raw=[]
    for q in ['Selected','Single']:
        edges=[]
        d,proxy,loss,idx=representation(a,y,n,start,laws[q],edges)
        raw.append((d.assign(person=key[1],proxy=proxy),np.array(edges),loss,idx))
    return key,y,u,n,start,raw

def original(base):
    def identifier(meta):
        return meta['task'],meta['person']+(0 if meta['dataset']=='Forenzo' else 100),meta['visit'],meta['block']
    for meta,a,y,u,n,start in stieger(base,split()[1],range(1,5),True):
        yield identifier(meta),a,y,u,n,start
    for meta,a,y,u,n,start in forenzo(base):
        if meta['person']%2==0:yield identifier(meta),a,y,u,n,start

def register(job):
    row,b=job
    key,a,y,u,n,start=row
    probability,decision,loss,which=check_stream(a,y,n,start,'Selected',b)
    return key,(probability,decision,np.asarray(loss),which,y,u,n,start)

def truth(y,u):return CATEGORY[y[-25:]-1,u[-25:]]

def parameters(out,laws,dest):
    a,b=[],[];targets=[]
    for _,y,u,n,start,records in out:
        a.append(records[0][0]);b.append(records[1][0]);targets.append(truth(y,u))
    sel=pd.concat(a,ignore_index=True);one=pd.concat(b,ignore_index=True)
    assert len(sel)==len(one)==9000 and sel.person.nunique()==34
    heads=fit(sel)
    heads['Single']=fit(one)['Full']
    heads['Supervised']=fit(sel.assign(proxy=np.concatenate(targets)))['Full']
    portable=dict(schema=1,classes=list(CLASSES),channels=list(CHANNELS),families={'Selected':laws['Selected']},head=heads['Full'])
    path=dest/'models.json';path.write_text(json.dumps(portable,indent=2,allow_nan=False)+'\n')
    (dest/'controls.json').write_text(json.dumps(dict(heads=heads,single=laws['Single']),indent=2,allow_nan=False)+'\n')
    return load(path),heads

def evaluate(rows,heads,lookup):
    logs=[];frames=[]
    for key,y,u,n,start,rec in rows:
        d,edges,loss,idx=rec[0];e=rec[1][0]
        prob={k:apply(e if k=='Single' else d,h) for k,h in heads.items()}
        prob['SingleAtTest']=apply(e,heads['Full'])
        v,decision,risk,winner,y0,u0,n0,warm=lookup.pop(key)
        assert start==warm
        for x,z in zip([y,u,n],[y0,u0,n0],strict=True):np.testing.assert_array_equal(x,z)
        tags=dict(cohort='Stieger' if key[1]>100 else 'Forenzo',person=key[1],task=key[0])
        target=truth(y,u)
        hit=(u[-25:]>0)
        logs.append(dict(**tags,matched=int(list(winner)==[idx]),prob_error=abs(v-prob['Full']).max(),
                         score_error=abs(risk-loss).max(),changed=sum(decision!=d.proxy.values),
                         correct=sum(hit&(u[-25:]==edges)),reached=sum(hit),cap=sum(n[-25:]==151),
                         cap_reached=sum(hit&(n[-25:]==151)),uncapped_timeout=sum((~hit)&(n[-25:]<151))))
        f=pd.DataFrame(dict(**tags,actual=target,slot=np.arange(1,26)))
        prob['Standalone']=v
        frames.append(pd.concat([f,*[pd.DataFrame({k+'_'+s:c for s,c in measure(p,target).items()})
                                for k,p in prob.items()]],axis=1))
    assert not lookup
    return pd.DataFrame(logs),pd.concat(frames,ignore_index=True),list(prob)

def summarize(logs,f,methods):
    cases=[];scores=[];changes=[];cal=[]
    assert len(f)==12625 and len(logs)==505 and f.person.nunique()==53
    old=pd.read_csv(ROOT/'results/S78/scores.csv')
    old=old.query("method=='Selected' and group=='all' and case=='combined' and measure=='reached'").iloc[0]
    both=logs.groupby('person')[['correct','reached']].sum()
    np.testing.assert_allclose(100*(both.correct/both.reached).mean(),old['mean'],atol=1.e-10)
    for ds,g in logs.groupby('cohort'):
        a=g.groupby('person')[['correct','reached']].sum()
        cases.append(dict(cohort=ds,blocks=len(g),people=len(a),events=25*len(g),reached=g.reached.sum(),
               cap=g.cap.sum(),cap_reached=g.cap_reached.sum(),uncapped_timeout=g.uncapped_timeout.sum(),
               reached_match=100*(a.correct/a.reached).mean(),block_disagreement=len(g)-g.matched.sum(),
               proxy_change=g.changed.sum(),max_probability_error=g.prob_error.max(),max_stop_cost_error=g.score_error.max()))
    for ds,q in f.groupby('cohort'):
        for task,x in [('all',q)]+(list(q.groupby('task')) if ds=='Forenzo' else []):
            info=dict(cohort=ds,group=task,events=len(x))
            z=x.groupby('person').mean(numeric_only=True)
            for j,c in enumerate(CLASSES):
                true=100*x.actual.eq(j).groupby(x.person).mean()
                for method in ['Full','Supervised','Single','Timing']:
                    pred=z[method+'_estimated_'+c]
                    cal.append(dict(**info,outcome=c,method=method,observed=true.mean(),predicted=pred.mean(),
                                    person_mae=(pred-true).abs().mean(),bias=(pred-true).mean()))
            for metric in ['loss','accuracy','brier','hit_loss','timeout','axis','side','same','sign_accuracy','sign_loss']:
                v=pd.DataFrame({method:z[method+'_'+metric] for method in methods})
                for model,s in v.items():
                    scores.append(dict(**info,metric=metric,model=model,people=s.count(),mean=s.mean(),sd=s.std()))
                    if model in ('Full','Standalone') or task!='all':continue
                    d=(s-v.Full).dropna()*(-1 if 'accuracy' in metric else 1)
                    primary=metric=='loss' and model in ['Timing','TimingEEG','History','Single']
                    changes.append(dict(**info,metric=metric,alternative=model,primary=primary,**describe(d)))
    result=pd.DataFrame(changes)
    assert result.primary.sum()==8
    result.loc[result.primary,'holm']=holm(result.loc[result.primary,'p'])
    return dict(validation=pd.DataFrame(cases),metrics=pd.DataFrame(scores),changes=result,calibration=pd.DataFrame(cal))

def run(base,dest,threads):
    dest.mkdir(exist_ok=True,parents=True)
    laws=bundle()
    with ProcessPoolExecutor(max_workers=threads) as pool:
        training=pool.map(calculate,((r,laws) for r in inputs(base,True)))
        portable,heads=parameters(training,laws,dest)
        checks=dict(pool.map(register,((r,portable) for r in original(base))))
        testing=pool.map(calculate,((r,laws) for r in inputs(base,False)))
        res=summarize(*evaluate(testing,heads,checks))
    for k,v in res.items():v.to_csv(dest/(k+'.csv'),index=False)
    print(res['validation'].to_string(index=False))
    print(res['metrics'].query("group=='all' and metric in ['loss','accuracy']").pivot(
       index=['cohort','metric'],columns='model',values='mean').round(4).to_string())
    print(res['changes'].query("metric=='loss'")[['cohort','alternative','estimate','lo','hi','positive','holm']].round(6).to_string(index=False))
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
