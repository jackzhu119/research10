"""S167. Entire time course for the locked Shin held block."""
from cue_clock import TIMES,clock_tests
from separated_replay import control,save_model,train,sequential,write,outcomes
from stats_common import describe,holm
from multisite_source import sha
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys,numpy as np,pandas as pd

def predict(task):
    base=Path(task[0]);folder=Path(task[1]);p,f,target=task[2:]
    z={}
    with np.load(f) as x:v={k:x[k] for k in x.files}
    y=np.r_[v['d0_y'],v['d2_y']]
    for k,t in enumerate(TIMES):
        for signal,tag in [('eeg','features'),('aux','aux')]:
            a,b=[v[f'd{i}_'+tag][k] for i in (0,2)]
            u=v['d4_'+tag][k];x=np.concatenate([a,b])
            key=f'{signal}{t}_'
            if signal=='eeg':
                fit=train(x,y,2);save_model(z,key,fit)
                r=fit.a*fit.predict(u);g=fit.a*fit.G
            else:
                r,g,w=control(x,y,u)
                z.update({key+q:h for q,h in w.items()})
            z[key+'score']=r
            z[key+'unary']=sequential(r,g,np.arange(len(u)))['unary']
    z.update(y=v['d4_y'],y_train=y)
    with np.load(target) as earlier:
        np.testing.assert_array_equal(z['y'],earlier['y'])
        for sig,pref in [('eeg',''),('aux','aux_')]:
            np.testing.assert_allclose(z[sig+'-1_unary'],earlier[pref+'pre_unary'],atol=1.e-8,rtol=1.e-8)
    return dict(person=p,**write(folder,f'time-{p:02}',z))

def evaluate(folder,dest,clock):
    records=[]
    for q in pd.read_csv(folder/'receipts.csv').itertuples():
        f=folder/q.file;assert sha(f)==q.sha256
        with np.load(f) as z:
            y=z['y']
            for sig in ('eeg','aux'):
                for t in TIMES:
                    m=outcomes(y,z[f'{sig}{t}_unary'])
                    for label,ix in [('all',slice(None)),('first',slice(0,None,2)),('second',slice(1,None,2))]:
                        records.append(dict(person=q.person,signal=sig,time=t,scope=label,**{k:u[ix].mean() for k,u in m.items()}))
    t=pd.DataFrame(records);t.to_csv(folder/'time.csv',index=False)
    s=t.groupby(['signal','time','scope'])[['accuracy','log_score','brier']].mean()
    s.to_csv(dest/'time.csv')
    checks=list(clock_tests(clock))
    for (sig,label),g in t.groupby(['signal','scope']):
        u=g.pivot(index='person',columns='time',values='accuracy')
        for effect,x,main in [('migration',u[-1]-u[-3],label in ('all','first')),('before',u[-3]-50,label=='all'),
                              ('last',u[-1]-50,False)]:
            checks.append(dict(task='MI',signal=sig,endpoint=effect+'_'+label,primary=sig=='eeg' and main,**describe(x)))
    a=pd.DataFrame(checks);q=a.primary
    assert q.sum()==5
    a.loc[q,'holm']=holm(a.p.fillna(a.sign_p)[q]);a.loc[q,'sign_holm']=holm(a.sign_p[q])
    a.to_csv(dest/'effects.csv',index=False)
    print(a[q][['task','endpoint','estimate','lo','hi','positive','negative','holm','sign_holm']].round(5).to_string(index=False))
    print(s.accuracy.unstack(['scope','signal']).round(2).to_string())

def run(base,folder,dest):
    clock=base/'clock167';earlier=base/'s166'
    folder.mkdir(exist_ok=True,parents=True)
    rows=pd.read_csv(earlier/'receipts.csv').query('study=="ShinA"').set_index('person')
    args=[]
    for r in pd.read_csv(clock/'receipts.csv').itertuples():
        old=rows.loc[r.person];f=clock/r.file
        assert sha(f)==r.sha256 and sha(earlier/old.file)==old.sha256
        args.append((base,folder,r.person,f,earlier/old.file))
    assert len(args)==29
    with ProcessPoolExecutor(3) as ex:results=list(ex.map(predict,args))
    pd.DataFrame(results).to_csv(folder/'receipts.csv',index=False)
    evaluate(folder,dest,clock)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
