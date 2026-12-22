"""S244 score all issued probabilities. Prior waits count in the timing loss."""
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from mark_clock import ROOT,BINS,CLOCK,METHODS,data,base_learning,calibrate,onset,log_mass
from thapa_history import corrected
from choice_logit import tie_score

PAIRS=[('HQAK','H'),('HQAKC','HQAK'),('HQAKV','HQAK')]
FAMILY=[(k,a,b)for k in ['time','mark','total']for a,b in PAIRS]+[('risk',a,b)for a,b in PAIRS[:2]]

def grade(v,time,mark,risk):
    y=v.y.to_numpy(int);k=onset(v)
    a=np.arange(len(y))
    mass,tail=log_mass(time,mark)
    event=mass[a,k,:,y]
    i=np.arange(BINS)[None,:]
    timing=(time[...,0]*(i<k[:,None])[...,None]).sum(1)+time[a,k,:,1]
    markscore=mark[a,k,:,y]
    np.testing.assert_allclose(event,timing+markscore,atol=1e-11)
    forecast=risk[a,:,:,y]
    markhit=tie_score(mark[a,k],y[:,None])
    eventual=tie_score(risk,y[:,None,None])
    covered=i<=k[:,None]
    def average(z):
        return (z*covered[...,None]).sum(1)/(1+k[:,None])
    stats=dict(time=timing,mark=markscore,total=event,risk=average(forecast),
               mark_accuracy=markhit,risk_accuracy=average(eventual))
    # The forced zero-lead endpoint is never chosen by maximizing performance.
    return k,stats,(covered,forecast,eventual)

def person_rows(v,pred,lag):
    k,stats,landmark=grade(v,**pred)
    covered,forecast,eventual=landmark
    rows=[];details=[]
    for pid in v.person.unique():
        ix=(v.person==pid).values
        for name,b in [('all',ix),('automatic',ix&v.manual.eq(0).values),
                       ('available',ix&(k>=lag)),('late',ix&(k>=2))]:
            if not b.any():continue
            m={key:vals[b].mean(axis=0)for key,vals in stats.items()}
            m['risk_pooled']=forecast[b][covered[b]].mean(axis=0)
            for j,method in enumerate(METHODS):
                rows.append(dict(person=pid,lag=lag,subset=name,method=method,n=b.sum(),positions=covered[b].sum(),
                    **{key:val[j]for key,val in m.items()}))
        for t in range(BINS):
            eligible=ix&covered[:,t]
            if not eligible.any():continue
            hits=eventual[eligible,t].mean(0);scores=forecast[eligible,t].mean(0)
            for j,method in enumerate(METHODS):
                details.append(dict(lag=lag,t=CLOCK[t],method=method,person=pid,n=eligible.sum(),events=(k[eligible]==t).sum(),
                            accuracy=hits[j],nats=scores[j]))
    return pd.DataFrame(rows),pd.DataFrame(details)

def effects(h):
    changes={}
    for metric,a,b in FAMILY:
        p=h.pivot(index='person',columns='method',values=metric)
        changes[metric+' '+a+'-'+b]=p[a]-p[b]
    return corrected(changes)
def fit_lag(lag):
    tensors,reps=base_learning(u,x,lag)
    se,models=calibrate(u,tensors)
    di=private/f'lag{lag}.npz'
    v=u[u.day>1]
    np.savez_compressed(di,index=v.native,methods=METHODS,clock=CLOCK,**se)
    h,a=person_rows(v,se,lag)
    return reps,models.assign(lag=lag),h,a
def main(base):
    global u,x,private
    u,x=data(base)
    private=base/'s244';private.mkdir(exist_ok=True)
    out=ROOT/'results/S244';out.mkdir(exist_ok=True)
    # Limit concurrent fits while sharing the read-only measurements on Linux.
    import multiprocessing as mp
    with ProcessPoolExecutor(3,mp_context=mp.get_context('fork'))as pool:parts=list(pool.map(fit_lag,range(3)))
    reps,models,h,a=[pd.concat(v,ignore_index=True)for v in zip(*parts)]
    h.to_csv(private/'people.csv',index=False);a.to_csv(private/'positions.csv',index=False)
    models.to_csv(private/'calibration.csv',index=False)
    models.groupby(['lag','task','method']).agg(count=('person','size'),max_excess=('gap','max'),min_inputs=('n','min')).to_csv(out/'calibration.csv')
    reps.groupby(['lag','split','sensor']).agg(folds=('train','size'),missing_event=('missing_time','sum'),
           missing_target=('missing_mark','sum'),missing_eventual=('missing_risk','sum')).to_csv(out/'base_cv.csv')
    b=a.groupby(['lag','t','method']).agg(people=('person','size'),n=('n','sum'),events=('events','sum'),
               nats=('nats','mean'),accuracy=('accuracy','mean'))
    b.to_csv(out/'clock.csv')
    g=h.groupby(['lag','subset','method'])
    v=g[['time','mark','total','risk','mark_accuracy','risk_accuracy','risk_pooled']].mean()
    v['people']=g.n.size();v['n']=g.n.sum();v['positions']=g.positions.sum()
    v.to_csv(out/'summary.csv')
    tests=effects(h[(h.lag==0)&(h.subset=='all')])
    tests.to_csv(out/'tests.csv',index=False)
    sec=pd.concat([effects(w).assign(lag=k,subset=m)for (k,m),w in h.groupby(['lag','subset'])if not (k==0 and m=='all')])
    sec.to_csv(out/'sensitivity.csv',index=False)
    print(v.loc[0,'all'].round(5).to_string())
    print(tests[['test','estimate','lo','hi','positive','holm_p','holm_sign_p']].round(6).to_string(index=False))
    print(sec[sec.subset.eq('all')].pivot(index='test',columns='lag',values='estimate').round(6).to_string())
if __name__=='__main__':main(Path(sys.argv[1]))
