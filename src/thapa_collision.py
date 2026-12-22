"""S234b. Check cues independently of target choice, preserving source discrepancies."""
from pathlib import Path
import numpy as np
import pandas as pd
import sys
from thapa_release import ROOT
from thapa_native import CHANNELS,loadmat,indices,table,header
from external_sources import checked

def energy(y,pos,count):
    """Change in mean squared first differences with no processing across onset."""
    x=pos[np.isfinite(pos)]
    i=np.ceil(x).astype(int)-1
    if i.min()<count or (i.max()+count)>len(y):raise ValueError
    def take(start):
        a=y[start[:,None]+np.arange(count)]
        return (np.diff(a,axis=1)**2).mean((1,2))
    return take(i-count),take(i)

def load(base,pid,r):
    folder=base/'motion'
    file=next((folder/f'Thapa-{pid:02d}').rglob('*ses-01*.mat'))
    s=loadmat(file,simplify_cells=True)['data']
    records=table(s);u=records[records.run==r]
    number=int(u.file_id.iloc[0])
    f=next((folder/'Thapa-Native').rglob(f'sub-{pid:02d}_ses-01*run-{number:04d}_eeg.eeg'))
    row=next(x for x in pd.read_csv(ROOT/'catalog/source_Thapa_clock.csv').to_dict('records') if x['file'].endswith(f.name))
    checked(f,row)
    h=next((folder/'Thapa-Clock').rglob(f.with_suffix('.vhdr').name))
    fs,names,sc=header(h)
    assert names==CHANNELS and fs==s['fs']==250
    x=s['rawEEG'][r-1][indices(s['channelName'].tolist(),CHANNELS)]
    y=np.memmap(f,mode='r',dtype='<f4').reshape(-1,len(names))
    assert x.T.shape==y.shape
    q=np.rint(x.T/sc)
    trial=folder/'Thapa-Clock'/row['file'].replace('_eeg.eeg','_events.tsv')
    return u,y.astype(float),q,trial,fs

def main(root):
    dest=ROOT/'results/S234';dest.mkdir(exist_ok=True)
    data=[load(root,i,j)for i,j in [(9,4),(10,1)]]
    assert data[0][3].read_bytes()==data[1][3].read_bytes()
    rows=[];adc=[]
    for i,(_,y,q,name,fs) in enumerate(data):
        for m,a,b in [('eeg',0,31),('eye',31,35),('trig',35,36),('acc',36,39)]:
            d=abs(y[:,a:b]-q[:,a:b])
            adc.append(dict(record=i+1,group=m,total=d.size,same=(d==0).sum(),max_adc=d.max()))
        for j,(u,*_) in enumerate(data):
            for label,signals in [('cue',y[:,35:36]),('end',y[:,35:36]),('move',y[:,36:])]:
                b,a=energy(signals,u[label].to_numpy(),round(fs/4))
                rows.append(dict(record=i+1,clock=j+1,n=len(a),event=label,higher=(a>b).sum(),before=np.median(b),
                   after=np.median(a),median_diff=np.median(a-b)))
    pd.DataFrame(adc).to_csv(dest/'native.csv',index=False)
    t=pd.DataFrame(rows);t.to_csv(dest/'cue_source.csv',index=False)
    print(t.round(2).to_string(index=False))
if __name__=='__main__':main(Path(sys.argv[1]))
