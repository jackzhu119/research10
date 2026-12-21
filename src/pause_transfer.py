"""S149. Direct PhysioNet transfers. Predict next scheduled class from the pause.

The values in the label column are for evaluation only. Estimator inputs
are one preceding event onset and its fixed window, excluding all samples
after onset + 6 s. Eligibility, run type, and order are checked separately.
"""
from pathlib import Path
import zipfile,sys,hashlib
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
from physio_clock import edf
from multisite_source import columns,WIDE,ROOT,sha
from movement_source import verify
from mi_four import covs,Calibrated
from wide_source import filtering
from order_evidence import performance,decisions
from stats_common import describe,holm
from rank_terms import auc

LEADS=WIDE+['C5','C6','FCZ']
TASKS=('LR_ME','LR_MI','BF_ME','BF_MI')
WINDOWS=(.5,1.5,2.5,5.)

def anatomical(x,fs):
    """Compute both contrasts using a fixed neighborhood and physical time grid."""
    x=np.asarray(x,float)
    if x.ndim!=3 or x.shape[1:]!=(len(LEADS),fs) or not np.isfinite(x).all():raise ValueError
    def local(z,adj):return x[:,LEADS.index(z)]-x[:,columns(LEADS,adj.split())].mean(1)
    lap=np.stack([local('C3','FC3 C1 C5 CP3'),local('C4','FC4 C2 C6 CP4'),local('CZ','C1 C2 FCZ CPZ')],axis=1)
    w=(lap-lap.mean(2,keepdims=True))*np.hanning(fs+1)[:-1]
    q=(abs(np.fft.rfft(w,axis=2))[:,:,13:31]**2).sum(2)
    if (q<=0).any():raise ValueError('Missing beta support')
    l,r,z=np.log(q).T
    return np.stack([r-l,.5*(r+l)-z],axis=1)

def extract(x,fs,t0):
    if x.shape[0]!=len(LEADS):raise ValueError
    output=[]
    for w in WINDOWS:
        idx=t0[:,None]+int(w*fs)+np.arange(fs)
        if idx.min()<0 or idx.max()>=x.shape[1]:raise ValueError
        epoch=x[:,idx].transpose(1,0,2).astype(float)
        output.append(anatomical(epoch,fs))
    c=covs(filtering(epoch[:,:14],fs,(8.,30.)))
    return np.stack(output,axis=1),c

def models(folder):
    m=[]
    for r in pd.read_csv(folder/'receipts.csv').itertuples():
        f=folder/r.file
        if sha(f)!=r.sha256 or f.stat().st_size!=r.bytes:raise ValueError
        with np.load(f) as u:
            np.testing.assert_array_equal(u['eeg_5_P'],np.eye(14,19))
            m.append(Calibrated(*(u['eeg_5_'+k] for k in ('r','w','b'))))
    if len(m)!=14:raise ValueError
    return m

def prior(c,models):
    # HGD right=0,left=1. A larger prior left score predicts next right.
    s=np.stack([m.predict(c) for m in models])
    return s[:,:,1]-s[:,:,0]

def participant(job):
    p,source,index,folder=job
    outcomes=[];runs=[];buffers={};record=[]
    with zipfile.ZipFile(source) as z:
        for r in range(3,15):
            k=f'S{p:03}R{r:02}.edf'
            f=zipfile.Path(z,f'files/S{p:03}/'+k)
            if hashlib.sha256(f.read_bytes()).hexdigest()!=index[k]:raise ValueError('Source digest '+k)
            x,names,c,h=edf(f)
            task=TASKS[(r-3)%4];idx=np.flatnonzero(c.code>0)
            assert np.all(np.diff(idx)==2)
            y=c.code[idx].astype(int)-1;time=c.start[idx];fs=c.fs
            pair=np.arange(0,len(y)-1,2)
            delay=np.diff(time)/fs-6.
            middle=(c.start[idx[:-1]+1]-time[:-1])/fs
            ok=(delay>=1.)&(middle<=5.)
            runs.append(dict(task=task,person=p,fs=fs,files=1,trials=len(idx),donors=len(idx)-1,
                  pairs=len(pair),bad=int((y[pair]==y[pair+1]).sum()),tail=len(idx)%2,
                  nominal=int(ok.sum()),after=int((middle>5.).sum()),late=int((delay<1.).sum()),
                  shortest_lead=delay.min(),latest_rest=middle.max()))
            if fs==128:continue
            if fs!=160 or not ok.all() or (y[pair]==y[pair+1]).any():raise ValueError('Timing exception')
            a,b=extract(x[columns(names,LEADS)],fs,time[:-1])
            for name,val in dict(run=np.full(len(a),r),task=np.full(len(a),task),past=y[:-1],next=y[1:],
                   time=time[:-1],next_time=time[1:],position=np.arange(1,len(y)),contrast=a,cov=b).items():
                buffers.setdefault(name,[]).append(val)
    if not buffers:
        if not all(g['fs']==128 for g in runs):raise ValueError
        return runs,None
    v={k:np.concatenate(a) for k,a in buffers.items()}
    f=folder/f'S{p:03}.npz'
    np.savez_compressed(f,**v)
    return runs,dict(file=f.name,person=p,bytes=f.stat().st_size,sha256=sha(f))

def acquire(source,ledger,folder,dest):
    folder.mkdir(exist_ok=True,parents=True);dest.mkdir(exist_ok=True,parents=True)
    index=verify(source,ledger).original.to_dict()
    other=pd.read_csv(ROOT/'results/S129/source.csv')
    index.update({Path(r.source).name:r.sha256 for r in other.itertuples()})
    with ProcessPoolExecutor(3) as ex:
        runs,rec=zip(*ex.map(participant,[(p,source,index,folder) for p in range(1,110)]))
    frame=pd.DataFrame(sum(runs,[]));g=frame.groupby(['task','fs'])
    h=g[['files','trials','donors','pairs','bad','tail','nominal','after','late']].sum()
    h['people']=g.person.nunique();h['min_lead']=g.shortest_lead.min();h['max_rest']=g.latest_rest.max()
    h.to_csv(dest/'coverage.csv');print(h.round(5).to_string())
    d=pd.DataFrame([r for r in rec if r]);assert len(d)==106
    d.to_csv(folder/'receipts.csv',index=False)

def unit(p,v,bank,folder):
    rows=[]
    lr=np.char.startswith(v['task'],'LR')
    z=np.full((len(bank),len(lr)),np.nan)
    z[:,lr]=prior(v['cov'][lr],bank)
    y=v['next'];past=v['past']
    for task in TASKS:
        k=int(task.startswith('BF'))
        scores=v['contrast'][:,:,k]
        methods=dict(beta=scores[:,-1],active=-scores[:,:3].mean(1))
        if not k:methods['transfer']=z.mean(0)
        for name,value in methods.items():
            for label,part in [('second',v['position']%2==1),('shifted',v['position']%2==0)]:
                sel=(v['task']==task)&part
                h=value[sel];q=y[sel];u=past[sel]
                assert np.isfinite(h).all()
                if label=='second':np.testing.assert_array_equal(q,1-u)
                rate=100*auc(h[q==1],h[q==0]) if set(q)=={0,1} else np.nan
                shift=h[u==1].mean()-h[u==0].mean() if set(u)=={0,1} else np.nan
                rows.append(dict(task=task,person=p,method=name,scope=label,auc=rate,past_signed_difference=shift,
                                 **performance(q,decisions(h))))
    f=folder/f'S{p:03}.npz'
    np.savez_compressed(f,previous_left=z)
    return rows,dict(file=f.name,person=p,bytes=f.stat().st_size,sha256=sha(f))

def summarize(t,dest):
    g=t.groupby(['task','method','scope'])
    s=g[['accuracy','ba','auc','right_pct','past_signed_difference']].mean()
    s['events']=g.events.sum();s['people']=g.person.nunique();s['defined']=g.auc.count()
    s.to_csv(dest/'scores.csv')
    print(s[['auc','ba','accuracy','past_signed_difference','events','defined']].round(3).to_string())
    rows=[]
    for (task,name),v in t.groupby(['task','method']):
        for metric in ['auc','ba','accuracy']:
            a=v.pivot(index='person',columns='scope',values=metric)
            for label,h in [('chance',a.second-50),('shifted',a.second-a['shifted'])]:
                rows.append(dict(task=task,method=name,metric=metric,control=label,primary=(name=='beta' and metric=='auc'),
                                 **describe(h.dropna())))
    r=pd.DataFrame(rows);k=r.primary;assert k.sum()==8
    r.loc[k,'holm']=holm(r[k].p)
    r.to_csv(dest/'effects.csv',index=False)
    print(r[k][['task','control','n','estimate','lo','hi','positive','negative','holm','sign_p']].round(6).to_string(index=False))

def evaluate(base,teachers,folder,dest):
    bank=models(teachers);folder.mkdir(exist_ok=True,parents=True)
    a=[];receipts=[]
    for r in pd.read_csv(base/'receipts.csv').itertuples():
        f=base/r.file
        if sha(f)!=r.sha256 or f.stat().st_size!=r.bytes:raise ValueError
        with np.load(f,allow_pickle=False) as u:v={k:u[k] for k in u.files}
        rows,ref=unit(r.person,v,bank,folder)
        a+=rows;receipts.append(ref)
    pd.DataFrame(receipts).to_csv(folder/'receipts.csv',index=False)
    summarize(pd.DataFrame(a),dest)
if __name__=='__main__':
    {'extract':acquire,'score':evaluate}[sys.argv[1]](*map(Path,sys.argv[2:]))
