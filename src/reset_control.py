"""S218-219. Test the implication of ten-item list resets on independent sensors."""
import sys
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from stats_common import describe,holm
from rank_terms import auc
from multisite_source import sha

def sign_vote(x):
    x=np.asarray(x,float)
    if not np.isfinite(x).all():raise ValueError('Unknown score')
    return np.sign(x)

def forecast(v,period=10,offset=0):
    """The score at t has support strictly before t, including across fake boundaries."""
    v=np.asarray(v,float)
    if v.ndim!=1 or not np.isfinite(v).all() or not 0<=offset<period:raise ValueError
    ix=np.arange(len(v))
    begin=np.maximum(0,ix-(ix-offset)%period)
    return np.array([-v[l:h].sum() for l,h in zip(begin,ix)])

def assess(v,y):return .5*(1+sign_vote(v)*y)
def path(y):
    y=np.asarray(y,int)
    if y.ndim!=1 or not set(y)=={-1,1} or len(y)%10 or (y.reshape(-1,10).sum(1)!=0).any():raise ValueError('unbalanced')
    m=np.arange(len(y))%10
    # Conditional signed mean in a uniform permutation. Read labels for diagnosis only.
    ref=forecast(y)/(10-m)
    assert np.all(abs(ref)<=1)
    return m+1,ref

def reference():
    v=np.full((252,10),-1)
    for j,ii in enumerate(combinations(range(10),5)):v[j,list(ii)]=1
    p=np.array([path(t)[1] for t in v])
    for j in range(10):
        for a in np.unique(p[:,j]):np.testing.assert_allclose(v[p[:,j]==a,j].mean(),a,atol=1.e-14)
    expected=(1+abs(p))/2
    q=(1+p)/2
    h=-np.where(q>0,q,0)*np.log2(np.where(q>0,q,1))-np.where(q<1,1-q,0)*np.log2(np.where(q<1,1-q,1))
    np.testing.assert_allclose(h.mean(0).sum(),np.log2(252),atol=1.e-12)
    return pd.DataFrame(dict(slot=np.arange(1,11),oracle=expected.mean(0),deterministic=(abs(p)==1).mean(0),
          conditional_bits=h.mean(0)))

def control(st,i,d,y,g,strict,full):
    pre,active,post,last,second=g.T
    out=[]
    for w,raw in [('active',active-pre),('last',last-pre),('post',post-pre),('second',second-pre),('absolute',active),('pre',pre)]:
        good=np.isfinite(raw)
        for mode in ['zeros','complete']:
            if mode=='complete':v=raw[good];a=y[good]
            else:v=np.where(good,raw,0);a=y
            out.append(dict(task=st,person=i,day=d,strict=strict,full=full,window=w,mode=mode,
                 n=len(a),available=int(good.sum()),auc=auc(v[a==1],v[a==-1]) if set(a)=={-1,1} else np.nan,
                 hit=assess(v,a).mean() if len(v) else np.nan))
    return out

def data(root):
    loc=root/'s218';signals=root/'s217'
    gaze=pd.read_csv(loc/'receipts.csv').sort_values(['task','person','day'])
    eeg=pd.read_csv(signals/'receipts.csv').set_index('file')
    rows=[];current=[];bound=[];checks=[];shifts=[]
    for r in gaze.itertuples():
        assert sha(loc/r.file)==r.sha256 and sha(signals/r.file)==eeg.loc[r.file,'sha256']
        with np.load(loc/r.file) as g,np.load(signals/r.file) as v,np.load(root/'s216'/r.file) as z:
            y=v['y']*2-1
            np.testing.assert_array_equal(v['y'],z['y'])
            # EEG pulse support and visual window must end before the next fixation.
            assert ((z['off'][:-1]+1000)<=z['fix'][1:]).all()
            assert ((z['cue'][:-1]+2500)<z['fix'][1:]).all()
            full=r.full and not r.padded
            current+=control(r.task,r.person,r.day,y,g['value'][:,:,0],r.strict,full)
            if r.n!=40:continue
            records=dict(task=r.task,person=r.person,day=r.day,strict=r.strict,full=full,padded=r.padded)
            slot,mu=path(y);end=slot==10
            np.testing.assert_array_equal(mu[end],y[end])
            sensor={}
            for key,j in [('gaze',0),('both',2)]:
                delta=g['value'][:,1,j]-g['value'][:,0,j]
                sensor[key]=np.where(np.isfinite(delta),delta,0.)
            k=v['levels'].tolist().index('off')
            sensor['beta']=-v['beta'][:,k];sensor['hgd']=-v['hgd'][:,k]
            np.testing.assert_allclose(v['beta'][:,k],v['beta'][:,6])
            if r.day>1:
                with np.load(root/'s217scores'/f'{r.task}-{r.person:02}-task.npz') as prev:
                    name=r.day-2
                    np.testing.assert_array_equal(y,prev[f'y{name}']*2-1)
                    sensor['S182']=np.diff(prev[f'cal_{name}_unary'],axis=1).ravel()
            for key,s in {**sensor,'oracle':y}.items():
                for form,vote in [('vote',sign_vote(s)),('raw',s)]:
                    if key=='oracle' and form=='raw':continue
                    score=forecast(vote);decision=sign_vote(score)
                    test=assess(score,y);ref=(1+decision*mu)/2
                    np.testing.assert_allclose(test[end],ref[end],rtol=0,atol=0)
                    idx=np.where(end)[0][:-1]
                    tag=dict(**records,sensor=key,form=form)
                    bound.append(dict(**tag,last=test[idx].mean(),stale=assess(score[idx],y[idx+1]).mean(),
                        drop=(test[idx]-assess(score[idx],y[idx+1])).mean(),same=(y[idx]==y[idx+1]).mean()))
                    rows.append(pd.DataFrame(dict(**tag,slot=slot,number=np.arange(1,41),mu=mu,sign=y,past=score,
                        current=assess(s,y),hit=test,expected=ref,excess=test-ref,abstain=(decision==0),
                        no_reset=assess(forecast(vote,40),y),wrong=assess(forecast(vote,10,5),y),
                        known=(abs(mu)==1))))
            signs=y.reshape(4,10)
            for off in range(10):
                x=y[off:];x=x[:len(x)//10*10].reshape(-1,10)
                shifts.append(dict(**records,shift=off,balanced=int((x.sum(1)==0).sum()),n=len(x)))
    return pd.concat(rows,ignore_index=True),pd.DataFrame(current),pd.DataFrame(bound),pd.DataFrame(shifts)

def run(root,dest):
    private=root/'s219'
    for p in [private,dest]:p.mkdir(exist_ok=True,parents=True)
    ref=reference();ref.to_csv(dest/'oracle.csv',index=False)
    a,c,b,shifts=data(root)
    a.to_csv(private/'trials.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    for name,d in [('boundary',b),('gaze',c),('shifts',shifts)]:d.to_csv(private/(name+'.csv'),index=False)
    shifts.groupby(['task','shift'])[['balanced','n']].sum().to_csv(dest/'shifted.csv')
    def combined(x):return pd.concat([x.assign(subset='all'),x[x.full].assign(subset='full'),x[x.strict].assign(subset='strict')])
    w=combined(c);keys=['task','subset','window','mode']
    g=w.groupby(keys+['person'])[['hit','auc']].mean().groupby(keys).mean().join(w.groupby(keys).agg(
       people=('person','nunique'),with_auc=('auc','count'),runs=('file','size') if 'file'in w else ('person','size'),events=('n','sum'),available=('available','sum')))
    g.to_csv(dest.parent/'S218/gaze.csv')
    print(g.reset_index().query('window=="active" and mode=="zeros"').round(5).to_string(index=False))
    def expand(x):
        primary=(x.strict&x.sensor.isin(['gaze','both']))|(~x.padded&~x.sensor.isin(['gaze','both']))
        return pd.concat([combined(x),x[primary].assign(subset='primary')],ignore_index=True)
    q=expand(a);d=expand(b)
    keys=['task','subset','sensor','form']
    val=['hit','expected','excess','abstain','no_reset','wrong','current','known']
    def summarize(q,k,cols):
        allp=q.groupby(k+['person'])[cols].mean()
        return allp.groupby(k).mean().join(q.groupby(k).agg(people=('person','nunique'),n=('person','size')))
    for suffix in [[],['slot']]:
        t=summarize(q,keys+suffix,val)
        t.to_csv(dest/('position.csv' if suffix else 'average.csv'))
    summarize(d,keys,['last','stale','drop','same']).to_csv(dest/'boundary.csv')
    scores=[]
    for (task,key),row in q.query('subset=="primary" and form=="vote" and sensor in ("gaze","beta")').groupby(['task','sensor']):
        last=d.query('task==@task and sensor==@key and form=="vote" and subset=="primary"')
        tests={'average':row.groupby('person').hit.mean()-.5,'last':row[row.slot==10].groupby('person').hit.mean()-.5,
             'drop':last.groupby('person')['drop'].mean(),'stale':last.groupby('person').stale.mean()-.5,
             'excess':row[~row.known].groupby('person').excess.mean(),'second':row[row.slot==2].groupby('person').hit.mean()-.5,
             'vs40':row.groupby('person').hit.mean()-row.groupby('person').no_reset.mean(),
             'vs_wrong':row.groupby('person').hit.mean()-row.groupby('person').wrong.mean()}
        for j,(k,v) in enumerate(tests.items()):scores.append(dict(task=task,sensor=key,test=k,primary=j<3,**describe(v)))
    df=pd.DataFrame(scores);p=df.primary;assert p.sum()==12
    for m in ['p','sign_p']:df.loc[p,'holm_'+m]=holm(df.loc[p,m])
    df.to_csv(dest/'effects.csv',index=False)
    print(df[p][['task','sensor','test','n','estimate','lo','hi','positive','holm_p','holm_sign_p']].round(5).to_string(index=False))
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
