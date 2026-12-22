"""S201. One fixed decision on every held attempt, including missed detections."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.covariance import oas
from scipy.linalg import helmert
from tag_evidence import av_cov,filtering
from mi_four import fit
from sitstand import load,describe,holm

# name, reference sample field, start relative to reference, duration
WINDOWS=[('pre','observe',-500,500),('view','observe',25,450),
         ('transition','sample',-250,500),('early','sample',0,250),('action','sample',125,500)]
def extract(raw,begin,length,hz=250,band=(8.,30.)):
    j=np.asarray(begin)[:,None]+np.arange(-hz,length)
    if j.min()<0 or j.max()>=raw.shape[1]:raise ValueError('Outside recording')
    data=raw[:,j].transpose(1,0,2)
    y=filtering(filtering(data,hz,(1.,40.)),hz,band)[:,:,hz:]
    v=av_cov(y)
    ref=oas((helmert(y.shape[1])@y[0]).T)[0]
    np.testing.assert_allclose(v[0],ref/np.trace(ref),atol=1.e-10)
    return v

def windows(raw,events):
    for key,ref,relative,n in WINDOWS:
        start=events[ref].to_numpy()+relative
        end=start+n
        if (start-250<events.start).any() or (end>events.rest).any() or ((events.output>=0)&(end>events.output)).any():
            raise ValueError('Insufficient samples before stop')
        if key=='pre' and not (end==events.observe).all():raise ValueError('pre')
        if key=='view' and not (end<=events['sample']).all():raise ValueError('view')
        yield key,extract(raw,start,n),start,n

def accuracy(y,z):
    return .5+.5*np.sign((2*y-1)*z)

def predict(C,events):
    online=events.phase.to_numpy()=='online'
    p=events.posture.to_numpy()
    result=np.full((len(C),2),np.nan);params={}
    for posture in (0,1):
        cal=(p==posture)&~online
        model=fit(C[cal],events.loc[cal,'motor'].to_numpy(int),k=2)
        for name,value in vars(model).items():params[f'train{posture}_'+name]=value
        for other in (0,1):
            j=(p==(posture^other))&online
            u=model.predict(C[j]);result[j,other]=u[:,1]-u[:,0]
    if not np.isfinite(result[online]).all():raise ValueError
    return result[online],params

def audit(raw,events,path):
    e=events[events.action>0].reset_index(drop=True)
    online=e.phase=='online'
    state={k:e[k].to_numpy(int) for k in ('motor','slot','posture','run')}
    state['online']=online.to_numpy()
    frames=[]
    for name,c,start,length in windows(raw,e):
        logits,params=predict(c,e)
        for k,v in dict(cov=c,start=start,n=length,logits=logits,**params).items():
            state[name+'_'+k]=v
        q=e[online].copy().sort_values(['run','slot'])
        assert (q.index==e.index[online]).all()
        assert len(q)==60
        q['window']=name
        q['score']=logits[:,0];q['opposite_score']=logits[:,1]
        q['lag_score']=-q.groupby('posture').score.shift().fillna(0.)
        for k,col in [('acc','score'),('other','opposite_score'),('lag','lag_score')]:
            q[k]=accuracy(q.motor,q[col])
        q['detected']=q.online>0
        q['slack']=(np.where(q.detected,q.output,q.rest)-start[online]-length)/250
        q['observed_s']=q.observe_duration.round().astype(int)
        frames.append(q)
    np.savez_compressed(path,**state)
    return pd.concat(frames,ignore_index=True)

def evaluate(s,dest):
    key=['posture','window']
    cols=['acc','other','lag','detected']
    per=s.groupby(key+['person'])[cols].mean()
    stats=per.groupby(key).mean().join(s.groupby(key).agg(people=('person','nunique'),trials=('person','size'),min_gap_s=('slack','min')))
    stats.to_csv(dest/'fixed.csv')
    s.groupby(key+['detected']).agg(people=('person','nunique'),n=('acc','size'),accuracy=('acc','mean'),
        motor=('motor','mean'),transfer=('other','mean')).to_csv(dest/'coverage.csv')
    s.groupby(key+['observed_s']).agg(people=('person','nunique'),n=('acc','size'),accuracy=('acc','mean'),
        motor=('motor','mean'),transfer=('other','mean')).to_csv(dest/'offsets.csv')
    effects=[]
    for k in [0,1]:
        a=per.loc[(k,'action')]
        for name,r in dict(action=a.acc-.5,pre=a.acc-per.loc[(k,'pre')].acc,
                           lag=a.acc-a.lag,other=a.other-.5).items():
            effects.append(dict(posture=k,contrast=name,**describe(r)))
    b=pd.DataFrame(effects)
    for c in ['p','sign_p']:b['holm_'+c]=holm(b[c])
    b.to_csv(dest/'effects.csv',index=False)
    print(stats.round(5).to_string())
    print(b[['posture','contrast','estimate','lo','hi','positive','holm_p','holm_sign_p']].round(6).to_string(index=False))

def main(root,design,log,dest):
    for p in [log,dest]:p.mkdir(exist_ok=True,parents=True)
    all_scores=[]
    for i in range(1,33):
        a,e,n=load(root,design,i)
        all_scores.append(audit(a,e,log/f'Sit-{i:02}.npz'))
    v=pd.concat(all_scores,ignore_index=True)
    v.to_csv(log/'scores.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    assert len(v)==1920*5 and (v.slack>=0).all()
    evaluate(v,dest)
if __name__=='__main__':main(*map(Path,sys.argv[1:5]))
