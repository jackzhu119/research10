"""S772: separate calibration, timing, choice and key streams in volatile memory."""
import libarchive,io
from pathlib import Path
import numpy as np,pandas as pd
from hashlib import sha256,file_digest
from scipy.io import loadmat
from first_order import ROOT,BASE,tab
from dry_source import P,NAME,N,MD5
from rotation_decomposition import save
from typing_packets import digest
from evidence_rotation import split_max
from dry_code import fit,scores

RAW='a718c8334cb3e0d0079e1587dd7dcc367c88d17dd1cf443ced5fa260adbcf228'
KINDS=['singleepoch','twoepochs','threeepochs','dynamic']
MODELS=['order','eeg','joint','unprojected','first_to_all']
OUT=BASE/'s772sealed'
KEY=BASE/'s772answers'
TRACE=BASE/'s772check'
CH='PO3 FZ PO4 T7 C3 CZ CPZ T8 CP? CPZ CP4 POZ O1 PZ O2'.split()


def source():
    f=P/NAME
    assert f.stat().st_size==N
    with f.open('rb')as t:assert file_digest(t,'sha256').hexdigest()==RAW
    b=io.BytesIO()
    with libarchive.file_reader(str(f))as r:
        for e in r:
            if e.pathname=='data.mat':
                for chunk in e.get_blocks(1024*1024):b.write(chunk)
    assert b.tell()==1535602316
    b.seek(0)
    d=loadmat(b,simplify_cells=True);b.close()
    assert list(d['electrode_locations'])==CH and len(d['data'])==12
    return d['data']


def path(i,k,root=OUT):return root/('%02d_%s.npz'%(i,k))


def tasks():return [(i,k)for i in range(1,13)for k in KINDS]


def freeze(i,k,b):
    raw=np.asarray(b.data_x)
    y=b.data_y.astype(int)-1
    q=b.data_trial.astype(int)
    z=b.data_train.astype(int)
    assert np.isfinite(raw).all()and raw.dtype==np.float64 and raw.shape==(len(q),15,630)
    assert q.shape==y.shape==z.shape and np.all(np.isin(z,[0,1]))
    assert np.all((0<=y)&(y<32))and set(z)=={0,1}
    assert (np.diff(z)<=0).all()
    start=np.r_[0,np.flatnonzero(np.diff(q)!=0)+1]
    assert len(set(q[start]))==len(start)
    assert np.all(z[start[:64]]==1) and not z[start[64:]].any()
    assert np.all(z[:-1][q[:-1]==q[1:]]==z[1:][q[:-1]==q[1:]])
    counts=np.diff(np.r_[start,len(q)])
    planned=[1,2,3,3][KINDS.index(k)]
    assert (counts>0).all()and (counts[:64]<=planned).all()
    if k!='dynamic':assert (counts[64:]<=planned).all()
    # Verify the independent BIDS derivative by byte comparison after conversion.
    mapped=sha256(np.ascontiguousarray(raw.transpose(0,2,1),dtype='<f4').tobytes()).hexdigest()
    save(path(i,k,TRACE),expected=mapped,source_trial=q,training=z,bytes=raw.size*4)
    train=z==1
    model=fit(raw[train],y[train])
    idx=np.cumsum(np.r_[True,np.diff(q[~train])!=0]).astype(int)-1
    n=counts[64:];date=np.arange(len(n))
    assert np.array_equal(idx,np.repeat(date,n))
    signed=scores(raw[~train],idx,model)
    # Calibration ties stay ties. Read only calibration rows.
    cal=y[train][start[:64]]
    vote=np.eye(32)[cal].reshape(2,32,32).mean(0)
    prior=vote[idx%32]
    eeg=split_max(signed[0])
    # Break ties only on the maximum schedule support.
    joint=split_max(np.where(prior==prior.max(1,keepdims=True),signed[0],-1.e4))
    first=eeg[np.cumsum(n)-n]
    pred=np.stack([split_max(prior),eeg,joint,split_max(signed[1]),first[idx]])
    assert np.allclose(pred.sum(-1),1.,rtol=0,atol=2.e-15)
    save(path(i,k),prediction=pred,labels=MODELS,ordinal=np.arange(len(n)),index=idx,
        scores=signed,train_vote=vote,counts=n,sign=model[2],power=model[3])
    save(path(i,k,KEY),label=y,train=cal)
    return dict(condition=k,blocks=1,calibration=64,held=len(n),training_epochs=train.sum(),
        held_epochs=len(idx),min_epochs=n.min(),max_epochs=n.max(),
        sample_values=raw.size,positive_sign=int(model[2]==1),
        counter_disorder=int((np.diff(q[start])!=1).any()),equal_train=int((cal[:32]==cal[32:]).all()),
        short_train=int((counts[:64]<planned).sum()),short_test=int((n<planned).sum())if k!="dynamic"else 0,
        short_block=int(len(n)<128),q1=len(n),q2=(n>=2).sum(),q3=(n>=3).sum(),missing=max(128-len(n),0))


def stamp(folder):return digest([path(i,k,folder)for i,k in tasks()])


def main():
    x=source();records=[]
    for i,k in tasks():
        records.append(freeze(i,k,x[i-1][KINDS.index(k)]))
    q=pd.DataFrame(records)
    report=q.groupby('condition',as_index=False).agg({k:('min'if k=='min_epochs'else'max'if k=='max_epochs'else'sum')
        for k in q if k!='condition'})
    tab(772,'coverage',report.to_dict('records'))
    tab(772,'seal',[dict(view=k,**stamp(d))for k,d in [('scores',OUT),('truth',KEY),('trace',TRACE)]])
    print(report.to_string(index=False))


if __name__=='__main__':main()
