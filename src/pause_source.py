"""S148. Read the original HGD channels without depending on next-trial onset.

The time audit is separate. All features on each fixed interval are calculated
using only samples belonging to that interval. Keep unshrunk cross moments for
training-only nuisance projection and the independent spectral summaries.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pyedflib
from wide_source import filtering
from multisite_source import sha,ROOT,WIDE,columns

FS=500
START=(-1.,.5,1.5,2.5,4.,5.,6.)
BANDS=((1,3),(4,7),(8,12),(13,30),(31,45),(55,95),(100,150))
AUX=['EOG EOGh','EOG EOGv','EMG EMG_RH','EMG EMG_LH','EMG EMG_RF']
EXTRA=['C5','C6','FP1','FP2','O1','O2','FCZ']
EEG=WIDE+EXTRA
ORDER=WIDE+AUX+EXTRA
SPECTRA=ORDER+['LAP3','LAP4','LAPZ','AVG3','AVG4']

def windows(signal,at):
    """Return one-second cross moments, spectra, and chronological support."""
    n=len(at);m=len(START);assert signal.shape[0]==len(ORDER)
    q=np.full((n,m,19,19),np.nan)
    spec=np.full((n,m,len(SPECTRA),len(BANDS)),np.nan)
    ok=np.zeros((n,m),bool)
    taper=np.hanning(FS+1)[:-1]
    for j,s in enumerate(START):
        left=at+int(s*FS);keep=(left>=0)&(left+FS<=signal.shape[1]);ok[:,j]=keep
        ids=np.flatnonzero(keep)
        for m0 in range(0,len(ids),64):
            i=ids[m0:m0+64]
            y=signal[:,left[i,None]+np.arange(FS)].transpose(1,0,2)
            def ch(k):return y[:,ORDER.index(k)]
            def lap(k,near):return ch(k)-np.mean([ch(h) for h in near.split()],axis=0)
            avg=y[:,:14].mean(1)
            z=np.stack([lap('C3','C1 C5 FC3 CP3'),lap('C4','C2 C6 FC4 CP4'),
                      lap('CZ','C1 C2 FCZ CPZ'),ch('C3')-avg,ch('C4')-avg],axis=1)
            block=np.concatenate([y,z],axis=1)
            power=abs(np.fft.rfft((block-block.mean(-1,keepdims=True))*taper,axis=2))**2
            spec[i,j]=np.stack([power[:,:,lo:hi+1].sum(2) for lo,hi in BANDS],axis=2)/(FS*(taper@taper)*.5)
            b=filtering(y[:,:19],FS,(8.,30.))
            b-=b.mean(-1,keepdims=True)
            q[i,j]=b@b.transpose(0,2,1)/FS
    assert np.array_equal(ok,np.isfinite(q).all((2,3))) and np.array_equal(ok,np.isfinite(spec).all((2,3)))
    return q,spec,ok

def raw(f):
    with pyedflib.EdfReader(str(f)) as z:
        labs=z.getSignalLabels()
        names=[k[4:].upper() if k.startswith('EEG ') else k for k in labs]
        if len(set(names))!=len(names):raise ValueError('Ambiguous sensor order')
        idx=[names.index(k) for k in ORDER]
        assert all(labs[j].startswith('EEG ') for j in idx if names[j] in EEG)
        assert set(z.getSampleFrequencies())=={FS} and {z.getPhysicalDimension(j) for j in idx}=={'uV'}
        time,du,label=z.readAnnotations();assert (du==4.).all()
        y=np.array([['right_hand','left_hand','rest','feet'].index(k) for k in label])
        return np.stack([z.readSignal(i) for i in idx]),np.rint(time*FS).astype(int),y

def extract(restore,previous,p,folder):
    code=f'HGD-{p:02}'
    src=pd.read_csv(ROOT/'catalog/source_HGD.csv').set_index('file')
    meta=pd.read_csv(previous/'receipts.csv').set_index('person').loc[p]
    if sha(previous/meta.file)!=meta.sha256:raise ValueError
    out={};rows=[]
    with np.load(previous/meta.file) as old:
        for mode in ['train','test']:
            i=old['split']==mode
            key=f'{mode}/{p}.edf'
            path=restore/code/code/key
            if sha(path)!=src.loc[key,'identity'].split(':')[1]:raise ValueError('Unexpected EDF')
            x,at,y=raw(path)
            np.testing.assert_array_equal(old['sample'][i],at);np.testing.assert_array_equal(old['y'][i],y)
            assert np.isfinite(x).all()
            q,s,ok=windows(x,at)
            flat=[ORDER[k] for k in np.flatnonzero(np.ptp(x,axis=1)==0)]
            del x
            # Clock-only evaluation, after feature construction.
            assert np.all(ok[:-1]) and np.all(ok[:,:4])
            assert np.diff(at).min()>=FS*7
            gap=np.diff(at)/FS-6
            rows.append(dict(person=p,split=mode,files=1,events=len(y),full=int(ok[:,-1].sum()),fixed=int(ok[:,5].sum()),
                   flat='|'.join(flat),zero_power=(s==0).sum(),flat_count=len(flat),
                   min_delay=float(gap.min()),max_delay=float(gap.max())))
            for k,v in dict(y=y,at=at,split=np.repeat(mode,len(y)),power=s,cross=q,valid=ok).items():out.setdefault(k,[]).append(v)
    folder.mkdir(exist_ok=True,parents=True)
    f=folder/(code+'.npz')
    np.savez_compressed(f,**{k:np.concatenate(v) for k,v in out.items()},rate=FS,
                        offset=START,channels=ORDER[:19],bands=BANDS,sensors=SPECTRA)
    with np.load(f,allow_pickle=False) as h:
        for k in out:np.testing.assert_array_equal(h[k],np.concatenate(out[k]))
    pd.DataFrame(rows).to_csv(folder/(code+'.csv'),index=False)
    print(p,f.stat().st_size,[(t['events'],t['fixed'],t['full'],t['zero_power'],t['flat']) for t in rows])

def finish(folder,dest):
    rows=[];receipts=[]
    for p in range(1,15):
        f=folder/f'HGD-{p:02}.npz'
        rows.append(pd.read_csv(f.with_suffix('.csv')))
        receipts.append(dict(dataset='HGD',person=p,file=f.name,bytes=f.stat().st_size,sha256=sha(f)))
    g=pd.concat(rows).groupby('split')
    tab=g[['files','events','fixed','full','flat_count','zero_power']].sum()
    tab['min_delay']=g.min_delay.min();tab['max_delay']=g.max_delay.max()
    dest.mkdir(exist_ok=True,parents=True);tab.to_csv(dest/'source.csv')
    print(tab.to_string())
    pd.DataFrame(receipts).to_csv(folder/'receipts.csv',index=False)
if __name__=='__main__':
    if sys.argv[1]=='finish':finish(*map(Path,sys.argv[2:]))
    else:extract(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),Path(sys.argv[4]))
