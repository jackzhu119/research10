"""S449/S450. Verify source fields, extract endpoint latencies with no response flags."""
from pathlib import Path
import hashlib,sys,re,io,zipfile
import numpy as np
import pandas as pd
from scipy.io import loadmat
from first_order import BASE
from marker_views import SOURCE,HOME,schedule,safe14,names
from rotation_decomposition import save

STORE=BASE/'s449views'
FS=512

def blind_stop(t,jr,ends):
    """Keep a flash-to-stop interval iff exactly the first stop follows before another flash."""
    ticks=t[jr]
    j=np.searchsorted(ends,ticks[:,-1],side='right')
    stop=np.r_[ends,-1][j]
    valid=(stop>ticks[:,-1])&(np.searchsorted(t,stop)==jr[:,-1]+1)
    assert len(np.unique(stop[valid]))==valid.sum()
    stop[~valid]=-1
    return dict(ticks=ticks,stop=stop,has_stop=valid,terminal=np.where(valid,(stop-ticks[:,-1])/FS,0.))

def verify(obj,view):
    if not view:return
    ii=view['ordinal']
    assert np.array_equal(obj['clean'][ii],view['clean'])
    assert np.array_equal(obj['labels'][ii],view['labels'])
    assert np.array_equal(np.diff(obj['ticks'][ii])/FS,view['gaps'])
    if 'stop'in view:assert np.array_equal(obj['stop'][ii],view['stop'])

def vr_table(A,batch,key,view):
    from expanded_views import physical_groups
    if A.shape[0]<A.shape[1]:A=A.T
    v=np.where(np.isfinite(A[:,17]),A[:,17],0).astype(int)
    start=np.flatnonzero(v==100)
    end=np.flatnonzero(v==102)
    t=np.flatnonzero(np.isin(v//20,[1,2,3,4])&(v%20<6))
    groups,sections=physical_groups(t,start,end)
    jr=np.array([item[0]for item in groups],int).reshape(-1,12)
    u=blind_stop(t,jr,end)
    assert u['has_stop'].all()
    u.update(block=np.array([item[1]for item in groups]),rep=np.array([item[2]for item in groups]),
             clean=safe14(v[t])[jr],labels=(A[t,18]==1)[jr])
    verify(u,view)
    d=STORE/'vr'/batch
    d.mkdir(parents=True,exist_ok=True)
    save(d/(key+'.npz'),**u)

def convert(j):
    g='bi2014'
    batch='%02d'%j
    target=STORE/g/batch
    target.mkdir(exist_ok=True,parents=True)
    receipt=target/'checks.csv'
    if receipt.is_file():return
    rec=[]
    from schedule_source import items
    meta=items(g)
    for p in sorted((SOURCE/g/batch).glob('*.zip')):
        with p.open('rb')as f:assert 'md5:'+hashlib.file_digest(f,'md5').hexdigest()==meta[p.name]['checksum']
        who=int(re.search(r'subject_(\d+)',p.name)[1])
        with zipfile.ZipFile(p)as pack:
            (n,phase),=list(names(g,pack))
            A=loadmat(io.BytesIO(pack.read(n)))['samples']
            assert A.shape[1]==19
            v=A[:,-2].astype(int)
            t,jr,ids,info=schedule(g,v,FS)
            end=np.flatnonzero(v==102)
            blind=blind_stop(t,jr,end)
            assert np.array_equal(v,A[:,-2])
            # Independent representation read from the companion file.
            C,=[n for n in pack.namelist()if n.endswith('.csv')and '__MAC'not in n]
            with pack.open(C)as f:
                c=pd.read_csv(f,header=None,usecols=[0,1,8,16,17,18]).to_numpy()
            assert c.shape==(len(A),6)
        comp=A[:,[0,1,8,16]]
        err=np.abs(c[:,:4]-comp)
        cm=np.sum(c[:,4]!=v); cf=np.sum(c[:,5]!=A[:,-1])
        cvalid=(c[:,4]>=20)&(c[:,4]<100)
        # responses available only after all timestamp and grouping logic
        y=A[t,-1]==2
        blind.update(clean=ids[jr],labels=y[jr])
        code='%02d-00'%who
        with np.load(HOME/g/batch/(code+'.npz'))as z:
            verify(blind,z)
            keep=z['ordinal']
        assert np.array_equal(blind['ticks'],t[jr])
        on=np.flatnonzero(v>0)
        eeg=np.ascontiguousarray(A[:,1:17])
        # Check exact common full vectors at every event. No stream is relabelled.
        save(target/(code+'.npz'),**blind,ordinal=keep,raw=t,rawmask=ids,rawlabel=y,
             rawcsv=np.flatnonzero(cvalid),rawcsvstatus=c[cvalid,5],rawcsvcode=c[cvalid,4],
             volts=eeg[t],nonzero=on,events=v[on],flag=A[t,-1],eeg_sign=hashlib.sha256(eeg).hexdigest())
        rec.append(dict(person=who,n=len(A),groups=len(jr),supported=len(keep),onsets=len(t),
                 has_stop=blind['has_stop'].sum(),stops=len(end),bad_code=np.sum((v[t]>=60)!=y),
                 csvmarker=cm,csvstatus=cf,csvnotrounded=int(np.sum(~np.isclose(comp,c[:,:4],rtol=.0000501,atol=1e-13))),
                 csvmaxrel=np.max(err/np.maximum(1,np.abs(comp))),
                 repeated_time=np.sum(np.diff(A[:,0])<=0),prefix_missed=int(np.sum(np.diff(t)<=0))))
    q=pd.DataFrame(rec)
    assert len(q)==4
    q.to_csv(receipt.with_suffix('.part'),index=False)
    receipt.with_suffix('.part').replace(receipt)
    print(j,q[['groups','has_stop','stops','csvmarker','csvstatus','bad_code','csvnotrounded']].sum().to_dict(),flush=True)

if __name__=='__main__':
    for j in sys.argv[1:]:convert(int(j))
