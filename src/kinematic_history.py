"""No continuous data or current command in S269 prediction."""
from pathlib import Path
import sys
import numpy as np,pandas as pd
from kinematic_design import timing,DUR,ROOT
from repeated_matching import Filter,reverse,response
MODES=['uniform','timer','direction','local','joint','first_out','previous_pairs','oracle']
def probs(f,k,slot,inward):
    if k=='uniform':return np.full((4,4),1/16.)
    p=f.forecast(slot)
    if k=='direction':p=p.T
    if inward:p=p[:,[2,3,0,1]]
    if k=='timer' and np.max(np.abs(p.sum(0)-.25))>1.e-14:raise ArithmeticError
    if k=='direction' and np.max(np.abs(p.sum(1)-.25))>1.e-14:raise ArithmeticError
    return p
def update(f,k,slot,inward,rep,interval,detected,feedback,*,truth=None):
    if k=='uniform':return
    if k=='first_out' and (rep!=0 or inward):return
    if k in ['oracle','direction']:
        j,d=truth
        if inward:d=reverse(d)
        if k=='direction':f.observe(slot,d,15)
        else:f.observe(slot,j,1<<d)
        return
    # Timing uses separately recorded cue start and stop, not condition duration.
    cell=list(DUR).index(timing([interval])[0])
    mask=15 if k=='timer'else response(detected,feedback,inward)
    f.observe(slot,cell,mask)
def run(t):
    y=[];counts=[];position=[];forecasts=[]
    for (pid,g),s in t.groupby(['person','block']):
        alg={k:Filter(balance=k!='local')for k in MODES}
        last=None
        for i in s.itertuples():
            if last is not None and last.end>=i.cue:raise ValueError('unfinished')
            rep=i.run%3;slot=i.slot;back=i.inward
            if not back:
                if slot==0 and rep:
                    for key in ['joint','first_out','timer','oracle','direction']:
                        counts.append(dict(person=pid,block=g,pass_complete=rep,method=key,remaining=alg[key].count()))
                pending=(slot,rep,i.interval,i.detector,i.feedback)
            p=np.stack([probs(alg[k],k,slot,back) for k in MODES])
            # Seal all forecasts before consuming even the timing of this cue.
            forecasts.append(p)
            j=list(DUR).index(i.condition);d=i.dir-1
            y.append((j,d))
            position.append(dict(person=pid,block=g,rep=rep,slot=slot,inward=back))
            for key in MODES:
                if key=='previous_pairs':
                    if back or i.timeout:
                        h,r,a,b,c=pending
                        update(alg[key],key,h,False,r,a,b,c)
                        if not back:continue
                    else:continue
                truth=(j,d) if key in ['oracle','direction']else None
                update(alg[key],key,slot,back,rep,i.interval,i.detector,i.feedback,truth=truth)
            last=i
        for key in ['joint','first_out','timer','oracle','direction']:
            counts.append(dict(person=pid,block=g,pass_complete=3,method=key,remaining=alg[key].count()))
    return np.stack(forecasts),np.array(y),pd.DataFrame(position),pd.DataFrame(counts)
def scores(a,y):
    true=a[np.arange(len(a)),y]
    if np.any(true<=0):raise ArithmeticError('observed code ruled out')
    tie=np.abs(a-a.max(1,keepdims=True))<=8*np.finfo(float).eps
    ok=tie[np.arange(len(a)),y]/tie.sum(1)
    return dict(accuracy=ok,possible=(a>0).sum(1),singleton=((a>0).sum(1)==1),
            wrong=(((a>0).sum(1)==1)&(true==0)),bits=-np.log2(true))
def main(base):
    t=pd.read_csv(base/'s268/legs.csv')
    z=t[t.inward==0].code.to_numpy().reshape(20,10,3,16)
    assert (z==z[:,:,:1]).all()
    p,y,w,r=run(t)
    np.testing.assert_allclose(p.sum(axis=(2,3)),1.,atol=1.e-14)
    assert (w[['person','block','slot','inward']]==t[['person','block','slot','inward']]).all().all()
    out=ROOT/'results/S269';out.mkdir(exist_ok=True);d=base/'s269';d.mkdir(exist_ok=True)
    np.savez_compressed(d/'probabilities.npz',p=p,y=y,methods=MODES)
    w.to_csv(d/'query.csv',index=False);r.to_csv(d/'counts.csv',index=False)
    s=r.groupby(['method','pass_complete']).remaining.agg(['size','mean','max','min',lambda x:(x==1).sum()])
    s=s.rename(columns={'<lambda_0>':'unique'})
    s.to_csv(out/'completions.csv')
    rows=[]
    for k,method in enumerate(MODES):
        a=p[:,k]
        for target,v,true in [('full',a.reshape(len(a),16),4*y[:,0]+y[:,1]),('timing',a.sum(2),y[:,0]),
                             ('direction',a.sum(1),y[:,1])]:
            vals=pd.DataFrame(scores(v,true))
            vals['rep']=w.rep;vals['inward']=w.inward;vals['person']=w.person;vals['method']=method;vals['target']=target
            rows.append(vals)
    b=pd.concat(rows,ignore_index=True)
    def grouped(df,j):
        t=['target','method']+j
        g=df.groupby(t+['person'])
        c=g[['accuracy','bits','possible']].mean()
        h=c.groupby(t)
        z=h.mean()
        z['best']=h.accuracy.max();z['worst']=h.accuracy.min();z['people']=h.accuracy.size()
        z['legs']=df.groupby(t).size();z['singletons']=df.groupby(t).singleton.sum()
        z['wrong_singletons']=df.groupby(t).wrong.sum()
        z['pooled_accuracy']=df.groupby(t).accuracy.mean()
        return z,c
    o,c=grouped(b,[]);v,u=grouped(b,['rep','inward'])
    c.to_csv(d/'people.csv');u.to_csv(d/'by_pass.csv')
    o.to_csv(out/'scores.csv');v.to_csv(out/'by_pass.csv')
    print(s.to_string());print(o.round(6).to_string())
    print(v.loc[('full','joint')].round(6).to_string())
if __name__=='__main__':main(Path(sys.argv[1]))
