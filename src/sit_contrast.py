"""S203. Complementary low and high spectral patterns and detection-order agreement."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from fixed_sitstand import accuracy,describe,holm

def read(path):
    with np.load(path/'spectra.npz') as d:
        t=pd.DataFrame(d['rows'],columns=['person','phase','posture','motor','run','slot'])
        for c in t:
            if c!='phase':t[c]=t[c].astype(int)
        z=pd.DataFrame(d['values'],columns=pd.MultiIndex.from_arrays(d['columns'].T))
    for s in ['figure','prepare','action','onset','second','third']:
        c=z[s]-(z['fix1']+z['fix2'])/2
        t[s+'_L']=-c['alpha','row_C']
        t[s+'_H']=c['high','row_P']
    return t

def logistic(x,y):
    x=np.asarray(x);s=x.std(0);mu=x.mean(0)
    if not (s>0).all():raise ValueError
    weight=len(y)/(2*np.bincount(y)[y])
    model=LogisticRegression(C=1.,max_iter=1000,tol=1.e-10).fit((x-mu)/s,y,sample_weight=weight)
    w=model.coef_[0]/s;b=model.intercept_[0]-mu@w
    np.testing.assert_allclose(model.decision_function((x-mu)/s),x@w+b,atol=1.e-10)
    return w,b

def concordance(margin,event):
    # A larger margin for the requested action should precede a smaller time.
    u=np.asarray(margin);v=np.asarray(event)
    i,j=np.where(v[:,None]<v)
    if not len(i):return np.nan
    return np.mean(.5+.5*np.sign(u[i]-u[j]))

def predict(t,source):
    keys=['person','posture']
    states=[];records=[]
    for (who,p),g in t.groupby(keys):
        d=g[g.phase=='online'].copy()
        assert (d.motor.sum(),len(d))==(15,30)
        for name in ['L','H','LH']:
            use=['action_'+v for v in name]
            d[name+'_fixed']=d[use].sum(axis=1)
            for rel,scenario in enumerate(['same','opposite']):
                train=t[(t.person==who)&(t.posture==(p^rel))&(t.phase=='offline')]
                w,b=logistic(train[use].to_numpy(),train.motor.to_numpy())
                d[name+'_'+scenario]=d[use]@w+b
                states.append(dict(person=who,training_posture=p^rel,posture=p,model=name,b=b,**dict(zip(name,w))))
        records.append(d)
    scores=pd.read_csv(source/'scores.csv.gz').query("window=='action'").copy()
    scores['time']=np.where(scores.online>0,scores.output-scores['sample'],np.inf)
    keys+=['run','slot','motor']
    a=pd.concat(records).merge(scores[keys+['score','time']],on=keys,validate='one_to_one',how='left')
    assert len(a)==1920 and a['score'].notna().all()
    return a,pd.DataFrame(states)

def summarize(a,dest):
    keys=['posture','person']
    m=a['motor'].to_numpy()
    values=[];test=[]
    for name in [x+'_'+z for x in ['L','H','LH'] for z in ['fixed','same','opposite']]+['score']:
        v=a[name].to_numpy()
        q=a[keys+['time','motor']].copy()
        q['margin']=(2*m-1)*v
        q['acc']=accuracy(m,v)
        if not name.endswith('_fixed'):q['gain']=np.log(2)-np.logaddexp(0.,-q.margin)
        else:q['gain']=np.nan
        u=q.groupby(keys)[['acc','gain']].mean()
        c=q.groupby(keys+['motor']).apply(lambda g:concordance(g.margin,g.time),include_groups=False)
        u['time_concordance']=c.groupby(keys).mean()
        u['method']=name;values.append(u.reset_index())
    x=pd.concat(values)
    s=x.groupby(['posture','method'])[['acc','gain','time_concordance']].mean()
    s.to_csv(dest/'summary.csv')
    for h,g in x.groupby('posture'):
        acc=g.pivot(index='person',columns='method',values='acc')
        gain=g.pivot(index='person',columns='method',values='gain')
        for k in ['L','H','LH']:
            test.append(dict(posture=h,contrast=k+'_fixed',**describe(acc[k+'_fixed']-.5)))
        for k in ['L','H']:
            test.append(dict(posture=h,contrast='full_minus_'+k,**describe(gain.LH_same-gain[k+'_same'])))
    r=pd.DataFrame(test)
    for k in ['p','sign_p']:r['holm_'+k]=holm(r[k])
    r.to_csv(dest/'effects.csv',index=False)
    view=[]
    for group,d in a.groupby('posture'):
        for stage in ['figure','prepare','onset','second','third','action']:
            l=d[stage+'_L'];h=d[stage+'_H']
            view.append(dict(posture=group,stage=stage,low=accuracy(d.motor,l).mean(),high=accuracy(d.motor,h).mean(),
                   combined=accuracy(d.motor,l+h).mean()))
    pd.DataFrame(view).to_csv(dest/'stages.csv',index=False)
    print(s.round(4).to_string())
    print(r[['posture','contrast','estimate','lo','hi','positive','holm_p','holm_sign_p']].round(6).to_string(index=False))

def main(folder,previous,log,dest):
    for d in [log,dest]:d.mkdir(exist_ok=True,parents=True)
    a,w=predict(read(folder),previous)
    a.to_csv(log/'held.csv',index=False);w.to_csv(log/'weights.csv',index=False)
    summarize(a,dest)
if __name__=='__main__':main(*map(Path,sys.argv[1:5]))
