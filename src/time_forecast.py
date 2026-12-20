"""S34. Frozen event and EEG forecasts for off-axis errors.
The completed packet goes to observe() only after the current features are emitted.
"""
from pathlib import Path
import json,sys
import pandas as pd
import numpy as np
from scipy.special import logsumexp
from public_files import ROOT
from null_projection import split
from replay import Replay
from reconstruct import FIRST
from stats_common import describe,holm
from softmax import Logistic,metrics
from transport_replay import MAPS,ledger

PERIODS={'A':(-3960,-3000),'B':(-2960,-2000),'C':(-1960,-1000),'D':(-960,0)}
VIEWS={k:np.arange((a+160)//40,b//40+1)-FIRST for k,(a,b) in PERIODS.items()}
assert all(len(w)==21 for w in VIEWS.values())
SCHED=['ss','sn','ns','run3','slot','init_plus','init_minus','init_timeout']
HIST=['past_plus','past_minus','past_timeout','prev_plus','prev_minus','prev_timeout','parallel','duration']
def four(code):return [code+'_'+s for s in ('idle','abs_idle','active','abs_active')]
SETS={'S':SCHED,'H':SCHED+HIST,'P':SCHED+HIST+four('previous')}
SETS['A']=SETS['P']+four('A')
SETS['B']=SETS['P']+four('B')
SETS['C']=SETS['B']+four('C')
SETS['D']=SETS['C']+four('D')
SETS['D_only']=SETS['H']+four('D')
SETS['D_without_history']=SCHED+four('C')+four('D')
COMPARISONS=[('S','H'),('P','B'),('B','D'),('H','P'),('P','A'),('B','C'),('C','D'),
             ('H','D'),('H','D_only'),('D_only','D'),('D_without_history','D')]
def direction(u):
    return 0 if u==0 else 1 if u%2 else -1
def off(y,u):
    return direction(u) if u and (u<=2)!=(y<=2) else 0

def stg(base,people,visits):
    for p in people:
        for v in visits:
            f=base/'spectral'/f'V{v:02d}/S{p:02d}.npz'
            if not f.exists():raise FileNotFoundError(f)
            with np.load(f) as a:
                key=a['keys'];idx=np.where(key[:,1]==3)[0]
                assert int(a['first'])==FIRST and len(idx)==150
                amp=np.sqrt(a['power'][idx]);key=key[idx]
            x=amp@np.array(MAPS['MI'])[:,:2].T
            for b,ix in enumerate(np.split(np.arange(150),2),1):
                k=key[ix];assert np.all(np.diff(k[:,0])==1)
                assert np.all(k[:,2]-k[0,2]==np.arange(75)//25)
                tags=dict(person=p,visit=v,block=b,task='MI',dataset='Stieger')
                yield tags,x[ix],k[:,4],k[:,5],k[:,6]//40,25,'H'

def fer(base,remap=None):
    src,meta=ledger(ROOT/'results/S27/source.csv')
    usable=meta[(meta.axis=='2D')&(meta.status=='usable')]
    for e in usable.itertuples():
        g=src[(src.person==e.person)&(src.session==e.visit)&(src.axis=='2D')&(src.task==e.task)].sort_values('native_run')
        assert len(g)==3
        parts=[];cmd=[];edges=[];steps=[]
        for f in g.itertuples():
            path=base/'ferspec'/f'P{e.person:02d}'/(Path(f.source).stem+'.npz')
            rec=json.loads(path.with_suffix('.json').read_text())
            assert rec['sha256']==f.sha256
            with np.load(path) as a:
                assert a['first']==FIRST and a['task']==e.task
                amp=np.sqrt(a['power'])
                sensor='sum' if e.task=='MIOSA' else e.task
                if remap:sensor=remap.get(e.task,sensor)
                x=amp@np.array(MAPS[sensor]).T
                parts.append(np.pad(x,((0,0),(0,152-FIRST-x.shape[1]),(0,0)),constant_values=np.nan))
                cmd.append(a['command']);edges.append(a['edge']);steps.append(a['duration']//40)
        assert len(parts[1])==len(parts[2])==25
        tags=dict(person=e.person,visit=e.visit,block=1,task=e.task,dataset='Forenzo')
        yield tags,np.concatenate(parts),np.concatenate(cmd),np.concatenate(edges),np.concatenate(steps),len(parts[0]),'own'

class Sequence:
    def __init__(self,mode):
        self.mode=mode;self.replay=Replay(2)
        self.counts=np.zeros((2,4))
        self.previous=None
        self.first=None
    def ref(self):
        r=self.replay.references()[self.mode]
        return r[0],np.sqrt(r[1]-r[0]*r[0])
    def features(self,pre,y,run,slot):
        if self.first is None:self.first=self.counts.copy()
        if slot==1:return None
        py,pu,pn,pz=self.previous
        if (py<=2)!=(y<=2):return None
        idle=int(y<=2);active=1-idle
        mu,sd=self.ref()
        before=off(py,pu)
        first=self.first[idle,:3]/self.first[idle,3]
        now=self.counts[idle,:3]/self.counts[idle,3]
        record=dict(ss=int(py%2 and y%2),sn=int(py%2 and y%2==0),ns=int(py%2==0 and y%2),run3=int(run==3),slot=slot,
            prev_plus=int(before==1),prev_minus=int(before==-1),prev_timeout=int(pu==0),
            parallel=direction(pu)*direction(y) if not before else 0,duration=pn/151)
        for source,values in [('init',first),('past',now)]:
            for label,value in zip(('plus','minus','timeout'),values):record[source+'_'+label]=value
        def inject(k,x):
            a,b=np.arcsinh(x[[idle,active]])
            b*=direction(y)
            record.update(zip(four(k),[a,abs(a),b,abs(b)]))
        inject('previous',pz)
        for name,idx in VIEWS.items():inject(name,(pre[idx].mean(0)-mu)/sd)
        return record
    def observe(self,y,u,x,warmup):
        idle=int(y<=2);w=off(y,u)
        self.counts[idle]+=np.array([w==1,w==-1,u==0,1])
        if not warmup:
            m,s=self.ref()
            self.previous=(y,u,len(x),(x.mean(0)-m)/s)
        self.replay.observe(y,x)

def one_block(item,sequence=Sequence):
    tags,raw,cmd,edges,n,start,mode=item
    tracker=sequence(mode);results=[]
    for j,y in enumerate(cmd):
        warm=j<start
        if not warm:
            slot=1+(j-start)%25;run=2+(j-start)//25
            z=tracker.features(raw[j,:1-FIRST],y,run,slot)
            if z is not None:
                results.append(dict(**tags,command=y,run=run,slot_index=slot,axis='y' if y<=2 else 'x',**z,
                                    W=off(y,edges[j])))
        tracker.observe(y,edges[j],raw[j,1-FIRST:1-FIRST+n[j]],warm)
    return results

def data(stream):
    d=pd.DataFrame([x for item in stream for x in one_block(item)])
    k=sorted(set(sum(SETS.values(),[])))
    assert np.isfinite(d[k].values).all() and (d.slot_index>1).all()
    return d

def outcomes(lp,w):
    m=metrics(lp,w+1)
    y=w!=0
    marginal=logsumexp(lp[:,[0,2]],axis=1)
    occ=np.where(y,-marginal,-lp[:,1])
    direct=m['loss']-occ
    assert np.allclose(direct[~y],0,atol=1e-12)
    direct[~y]=0
    return dict(loss=1000*m['loss'],occurrence=1000*occ,direction=1000*direct,brier=1000*m['brier'],
                accuracy=m['accuracy'],sign_accuracy=np.where(y,50+50*np.sign(w*(lp[:,2]-lp[:,0])),np.nan),
                sign_loss=np.where(y,1000*direct,np.nan))

def predict(train,test,dest,sets=SETS):
    diagnostic=[];fit=[]
    for axis,g in train.groupby('axis'):
        x=g.copy()
        ids=test.index[test.axis==axis]
        sample=test.loc[ids]
        weight=1/x.groupby('person').person.transform('size').values
        for name,fields in sets.items():
            model=Logistic().fit(x[fields].values,x.W.values+1,weights=weight)
            assert np.array_equal(model.classes,np.arange(3))
            lp=model.logprob(sample[fields].values)
            a=outcomes(lp,sample.W.values)
            fit.append(pd.DataFrame({name+'_'+key:value for key,value in a.items()},index=ids))
            for j,k in enumerate(['intercept']+fields):
                diagnostic.append(dict(axis=axis,model=name,feature=k,mean=0. if j==0 else model.mean[j-1],scale=1. if j==0 else model.scale[j-1],
                                   negative=model.B[j,0],other=model.B[j,1],positive=model.B[j,2],max_gradient=model.maxgrad))
    pd.DataFrame(diagnostic).to_csv(dest/'coefficients.csv',index=False)
    q=pd.concat(fit,axis=1)
    # Axis-specific fits have disjoint rows. Fold the identical model column names.
    q=q.T.groupby(level=0).sum(min_count=1).T.sort_index()
    assert q.index.equals(test.index) and q[[k+'_loss' for k in sets]].notna().all().all()
    return pd.concat([test[['dataset','person','task','axis','visit','W']],q],axis=1)

def analyze(d,out):
    scores=[];comparisons=[];support=[]
    for dataset,table in d.groupby('dataset'):
        arms=[('all',table)]+([] if dataset=='Stieger' else list(table.groupby('task')))
        for task,z in arms:
            for axis,q in [('both',z)]+list(z.groupby('axis')):
                key=dict(dataset=dataset,task=task,axis=axis)
                support.append(dict(**key,people=q.person.nunique(),pairs=len(q),negative=int(sum(q.W<0)),positive=int(sum(q.W>0)),other=int(sum(q.W==0))))
                root=axis=='both' and ((dataset=='Stieger' and task=='all') or (dataset=='Forenzo' and task=='MI'))
                a=q.groupby('person').mean(numeric_only=True)
                for metric in ['loss','occurrence','direction','brier','sign_accuracy','accuracy','sign_loss']:
                    val=pd.DataFrame({k:a[k+'_'+metric] for k in SETS})
                    for k in SETS:
                        t=val[k].dropna()
                        scores.append(dict(**key,metric=metric,model=k,n=len(t),mean=t.mean(),sd=t.std(),median=t.median(),minimum=t.min(),maximum=t.max()))
                    if not root and metric not in ('loss','direction','occurrence'):continue
                    for prev,now in COMPARISONS:
                        dx=(val[prev]-val[now]).dropna()*(1 if 'accuracy' not in metric else -1)
                        main=root and metric=='loss' and (prev,now) in [('S','H'),('P','B'),('B','D')]
                        comparisons.append(dict(**key,metric=metric,base=prev,model=now,primary=main,**describe(dx)))
    b=pd.DataFrame(comparisons)
    assert b.primary.sum()==6
    b.loc[b.primary,'holm']=holm(b[b.primary].p)
    b.to_csv(out/'changes.csv',index=False)
    pd.DataFrame(support).to_csv(out/'coverage.csv',index=False)
    a=pd.DataFrame(scores)
    a.to_csv(out/'scores.csv',index=False)
    print(b[b.primary][['dataset','task','base','model','n','estimate','lo','hi','positive','holm']].round(5).to_string(index=False))
    t=b[(b.axis=='both')&(b.metric=='loss')]
    print(t.pivot(index=['dataset','task'],columns=['base','model'],values='estimate').round(2).to_string())
def run(base,out):
    out.mkdir(exist_ok=True,parents=True)
    a,b=split()
    train=data(stg(base,a,range(1,5)))
    valid=data(stg(base,b,range(5,12)))
    other=data(fer(base))
    assert set(train.person).isdisjoint(valid.person) and len(other)==6647
    test=pd.concat([valid,other],ignore_index=True)
    m=train.groupby(['axis','W']).agg(n=('W','size'),people=('person','nunique'))
    m.to_csv(out/'training.csv')
    result=predict(train,test,out)
    analyze(result,out)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
