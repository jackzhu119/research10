"""S23. Predict both axes from the same EEG and the completed trial history.
No current task direction, previous result code or kinematic signal enters buffers.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import sys
from stats_common import describe,holm
from reconstruct import cache_record,components,FIRST,LAST
from null_projection import split
from collections import deque
LENGTH=750

class References:
    def __init__(self):
        self.ring={j:np.empty((0,2)) for j in range(1,5)}
        self.all=np.empty((0,2))
    def observe(self,y,sig):
        assert y in self.ring and sig.shape[1]==2 and np.isfinite(sig).all()
        self.ring[y]=np.concatenate([self.ring[y],sig])[-LENGTH:].copy()
        self.all=np.concatenate([self.all,sig])[-2*LENGTH:].copy()
    def snapshot(self):
        assert all(len(h)>0 for h in self.ring.values())
        def cuts(x):
            return np.stack((x.mean(0),np.mean(x*x,axis=0)))
        per=np.stack([cuts(x) for x in self.ring.values()])
        h,v=per[:2].mean(0),per[2:].mean(0)
        a=np.column_stack([h[:,0],v[:,1]])
        o=np.column_stack([v[:,0],h[:,1]])
        stats={'A':a,'O':o,'F':per.mean(0),'P':cuts(self.all)}
        return {k:(x[0],np.sqrt(x[1]-x[0]**2)) for k,x in stats.items()}
def calibrate(q,vel):
    slope=[];scale=[];offset=[]
    for j in range(2):
        x=q[:25,:,j];y=vel[:25,:,j];ok=np.isfinite(x)&np.isfinite(y)
        def center(x):return (x-(np.where(ok,x,0).sum(1)/np.maximum(ok.sum(1),1))[:,None])[ok]
        a,b=center(x),center(y)
        g=a@b/(a@a)
        slope.append(g);scale.append(x[ok].std());offset.append(np.mean(y[ok]-g*x[ok]))
    return np.array(slope),np.array(scale),np.array(offset)

def chronological(k,raw,vel):
    assert len(k)==75 and np.all(np.diff(k[:,0])==1)
    assert np.all(np.unique(k[:,2],return_counts=True)[1]==25)
    g,sd,b=calibrate(raw,vel)
    state=References()
    for i in range(75):
        n=k[i,6]//40
        x=raw[i,:n]
        if i>=25:
            refs=state.snapshot()
            pred={}
            for key,(m,s) in refs.items():
                pred[key]=g*(x-m)
                pred[key+'s']=pred[key]*sd/s
            pred['static']=g*x+b
            yield i,pred,refs,g,sd
        state.observe(k[i,4],x)

def trial_rows(k,q,z,p,v):
    m=k[:,1]==3
    k=k[m]
    x=components(q[m],'amplitude')[:,1-FIRST:]
    vel=np.diff(z[m],axis=1)*4095
    rows=[]
    for block in (0,1):
        sl=slice(block*75,(block+1)*75)
        t=k[sl];sig=x[sl];y=vel[sl]
        for i,forecast,refs,g,scale in chronological(t,sig,y):
            # Evaluation only, after both axes' forecasts are available.
            goal,edge=t[i,4:6]
            prior_goal,prior_edge=t[i-1,4:6]
            assert (t[i,2]==t[i-1,2])==(i%25!=0)
            for axis,(pos,neg) in enumerate([(1,2),(3,4)]):
                requested=goal in (pos,neg)
                def sign(edge):return int(edge==pos)-int(edge==neg)
                d=float(refs['F'][0][axis]-refs['A'][0][axis])
                truth=y[i,:len(forecast['A']),axis]
                m=np.isfinite(truth);a=m&(np.arange(len(m))<25)
                row=dict(person=p,visit=v,block=block,run=t[i,2],slot=i%25,run_order=i//25,axis='xy'[axis],
                         requested=requested,goal=goal,U=sign(edge),target_sign=sign(goal),D=d,scaled=d/scale[axis],
                         previous=prior_goal if i%25 else -1,previous_requested=prior_goal in (pos,neg),
                         previous_w=sign(prior_edge),steps=int(a.sum()),all_steps=int(m.sum()),artifact=int(t[i,7]))
                if a.any():
                    row.update(movement=truth[a].mean(),distance=truth[a].sum())
                    for key,arr in forecast.items():
                        errors=arr[:,axis]-truth
                        row['prefix_'+key]=errors[a].mean()**2
                        row['full_'+key]=np.square(errors[m]).sum()
                rows.append(row)
    return rows
def gather(base,people,visits):
    data=[]
    for v in visits:
        for p in people:
            k,q,z=cache_record(base,p,v)
            data.extend(trial_rows(k,q,z,p,v))
    a=pd.DataFrame(data)
    assert len(a)==len(people)*len(visits)*200 and np.isfinite(a.D).all()
    return a

def compare(d,mode):
    # Downstream audit only. No endpoint or goal updates a reference here.
    same=['person','visit','run','axis']
    value='U'
    if mode=='active_control':
        d=d[d.requested];value='target_sign'
    else:
        d=d[~d.requested]
        same+=['goal']
    if mode=='sign_only':d=d[d.U!=0]
    if mode=='prior_target' or mode=='prior_W':
        d=d[d.slot>0]
        same+=['previous']
        if mode=='prior_W':
            d=d[~d.previous_requested]
            same+=['previous_w']
    if mode=='same_half':d=d.assign(latter=d.slot>=12);same+=['latter']
    if mode=='displacement':value='distance'
    if mode=='velocity':value='movement'
    a=d[same+['D',value]].merge(d[same+['D',value]],on=same,suffixes=('','_b'))
    z=a.loc[a[value]>a[value+'_b']].copy()
    z['d']=50*np.sign(z.D-z.D_b)
    return z.groupby('person').d.mean(),len(z)
def evaluate(data,out,expected=None):
    estimates=[];support=[]
    for ax,d in data.groupby('axis'):
        for label,x in [('all',d),('active',d[d.requested]),('unrequested',d[~d.requested]),('run2',d[d.run_order==1]),('run3',d[d.run_order==2])]+[(f'v{v}',h) for v,h in d.groupby('visit')]:
            a=x[x.steps>0]
            support.append(dict(axis=ax,view=label,n=a.person.nunique(),events=len(x),scored=len(a),off_count=int((~x.requested&x.U.ne(0)).sum())))
            p=a.groupby('person').sum(numeric_only=True)
            for meas in ['prefix','full']:
                for first,second in [('A','F'),('A','O'),('A','P'),('A','static'),('As','Fs'),('As','Os'),('As','Ps'),('As','A'),('F','static')]:
                    stat=100*(1-p[meas+'_'+first]/p[meas+'_'+second])
                    primary=label=='all' and meas=='prefix' and first=='A' and second in ('F','O')
                    estimates.append(dict(axis=ax,view=label,metric=meas+'_'+first+'_vs_'+second,primary=primary,pairs=np.nan,**describe(stat)))
                    if label=='all' and meas=='prefix' and (first,second)==('F','static') and expected is not None:
                        r=expected[(expected.axis==ax)&(expected.dim=='2d')&(expected.subset=='all')&(expected.metric=='prefix_balanced_vs_static')]
                        np.testing.assert_allclose(stat.mean(),r.estimate.item(),atol=1e-9)
        for mode in ['edge','sign_only','displacement','velocity','prior_target','prior_W','same_half','active_control']:
            scores,n=compare(d,mode)
            estimates.append(dict(axis=ax,view='future',metric=mode,primary=mode=='edge',pairs=n,**describe(scores)))
    e=pd.DataFrame(estimates)
    assert e.primary.sum()==6
    e.loc[e.primary,'holm']=holm(e.loc[e.primary,'p'])
    out.mkdir(parents=True,exist_ok=True)
    e.to_csv(out/'estimates.csv',index=False)
    pd.DataFrame(support).to_csv(out/'support.csv',index=False)
    print(e.loc[e.primary|(e.view=='future')&e.metric.isin(['active_control','prior_W','velocity'])|((e.view=='all')&e.metric.isin(['prefix_A_vs_P','prefix_As_vs_A'])),['axis','metric','n','estimate','lo','hi','positive','holm']].round(5).to_string(index=False))

if __name__=='__main__':
    base=Path(sys.argv[1]);out=Path(sys.argv[2])
    data=gather(base,split()[1],[6,7])
    data.to_csv(base/'analysis/routes67.csv',index=False,float_format='%.17g')
    evaluate(data,out,pd.read_csv(out.parent/'S22/estimates.csv'))
