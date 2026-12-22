"""S248-249. Immutable 0.5 s slices, never adjacent across trial boundaries."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from grip_native import intervals,load_subject,PHASES,EMG,EYE
from thapa_native import CENTRAL,indices
from choice_projection import spatial
from choice_edges import partition,BANDS,KINDS
from native_power import decompose

CHANNELS=CENTRAL+EYE+EMG+['local3','local4']
GROUPS=dict(central=CENTRAL,eye=EYE,muscle=EMG,local=['local3','local4'])
def stacked(a,labels):
    x=a[indices(labels,CENTRAL+EYE)]
    if len(labels)==77:muscle=a[indices(labels,EMG)]
    else:muscle=np.full((13,x.shape[1]),np.nan)
    return np.vstack([x,muscle,spatial()@x[:14]])

def summaries(x):
    """Valid trial rows only. shape n by channels by 500."""
    if x.ndim!=3 or x.shape[-1]!=500 or not np.isfinite(x).all():raise ValueError
    a=x.astype(float)
    means=a.reshape(*a.shape[:-1],5,100).mean(-1)
    u=means-means.mean(-1,keepdims=True)
    z,r=decompose(a)
    feat=np.concatenate([u,np.log1p(z[...,:1])],axis=-1)
    phases=np.stack([partition(a,*b)for b in BANDS],-2)
    np.testing.assert_allclose(phases[:,:,0,0],z[:,:,5],atol=1e-10,rtol=1e-11)
    np.testing.assert_allclose(phases[:,:,1,0],z[:,:,5:9].sum(-1),atol=1e-10,rtol=1e-11)
    return feat,phases,z

def subject(base,pid):
    d=base/'s247';v=base/'s248';v.mkdir(exist_ok=True)
    u,raw,rest,labels,chk=load_subject(base,pid)
    name=f'g{pid:02}'
    if (d/(name+'.csv')).exists():
        pd.testing.assert_frame_equal(pd.read_csv(d/(name+'.csv')),u)
        pd.testing.assert_frame_equal(pd.read_csv(d/(name+'.sha')),chk)
    else:
        d.mkdir(exist_ok=True);u.to_csv(d/(name+'.csv'),index=False);chk.to_csv(d/(name+'.sha'),index=False)
    n=len(u);assert rest.shape[1]>=n*500
    cells=np.full((n,len(PHASES)+1,len(CHANNELS),500),np.nan)
    audit=[]
    # Names, segment lengths and source flags checked by the native reader.
    for i,a in enumerate(u.itertuples()):
        x=np.vstack([raw[i]['eeg'],raw[i]['emg']]).astype(float)
        assert x.shape==(77,9000)
        for k,t in intervals(a).items():cells[i,PHASES.index(k)]=stacked(x[:,t],labels)
        cells[i,-1]=stacked(rest[:,500*i:500*i+500].astype(float),labels[:64])
        audit.append(dict(person=pid,epoch=i,nonfinite=np.any(~np.isfinite(x),axis=1).sum(),
                       flat=(np.ptp(x,axis=1)==0).sum(),repeat=77-len(set(t.tobytes()for t in x))))
    feature=np.full((*cells.shape[:-1],6),np.nan)
    power=np.full((*cells.shape[:-1],10),np.nan)
    seam=np.full((*cells.shape[:-1],len(BANDS),len(KINDS)),np.nan)
    quality=[]
    for j,term in enumerate(PHASES+['rest']):
        x=cells[:,j]
        keep=np.ones(n,bool)
        if term in ['touch_pre','touch_post','lift_pre']:keep=u.complete.eq(1).values
        ch=np.arange(len(CHANNELS))
        if term=='rest':ch=ch[~np.isin(CHANNELS,EMG)]
        if not keep.any():continue
        y=x[keep][:,ch,:]
        feat,edge,q=summaries(y)
        r=np.flatnonzero(keep)
        feature[r[:,None],j,ch]=feat
        power[r[:,None],j,ch]=q
        seam[r[:,None],j,ch]=edge
        qx=x[keep].transpose(1,0,2).reshape(x.shape[1],-1)[ch]
        quality.append(dict(person=pid,window=term,n=len(y),dimensions=len(ch),flat_windows=(np.ptp(y,axis=-1)==0).sum(),
                     repeated_channels=len(ch)-len(set(v.tobytes()for v in qx)),flat_channels=(np.ptp(qx,axis=1)==0).sum(),
                     zero_14_32=(edge[:,:,0,0]==0).sum(),zero_14_100=(edge[:,:,1,0]==0).sum()))
    np.savez_compressed(v/(name+'.npz'),channels=CHANNELS,phases=PHASES+['rest'],bands=BANDS,keys=KINDS,
             trial=u.epoch,y=u.y,block=u.block,status=u.complete,sensor=feature,seam=seam,power=power)
    pd.DataFrame(audit).to_csv(v/(name+'.qc'),index=False)
    pd.DataFrame(quality).to_csv(v/(name+'.qual'),index=False)
    return n,(v/(name+'.npz')).stat().st_size

def main(base,ids):
    for i in ids.split(','):
        n,size=subject(base,int(i));print(i,n,size)
if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2])
