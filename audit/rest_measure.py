"""S171a. Read paired EEGLAB files, verify identities and make task-independent drive."""
from pathlib import Path
import json,hashlib,sys,tempfile
from functools import lru_cache
import numpy as np
import pandas as pd
import mne
from scipy.io import loadmat
from scipy.spatial.distance import cdist
from fixed_drive import alpha,spatial,rightward
from rest_source import PLAN,ROOT
from external_sources import checked

def norm(q):return float(np.max(np.abs(q)))
def digest(x):return hashlib.sha256(x.tobytes()).hexdigest()

@lru_cache(maxsize=1)
def montage():
    z=mne.channels.make_standard_montage('biosemi64',head_size=.085).get_positions()['ch_pos']
    return np.stack(list(z.values()))*1000,np.array(list(z))

def align(labels,xyz):
    """XYZ in mm in EEGLAB's CTF basis. Require a unique full match after rotation."""
    template,names=montage()
    dist=cdist(xyz[:,[1,0,2]]*[-1,1,1],template)
    indices=dist.argmin(1);r=dist.min(1)
    if len(indices)!=64 or len(set(indices))!=64 or r.max()>1e-5:raise ValueError('Inconsistent coordinate system')
    if labels!=[a+str(j) for a in 'AB' for j in range(1,33)] or not np.array_equal(indices,np.arange(64)):
        raise ValueError('Unexpected electrode order')
    return names[indices],r.max(),np.sort(dist)[:,1].min()

def header(folder,p):
    prefix=f'sub-{p:03}'
    where=folder/'Rest-Meta'/prefix/'eeg'
    def f(k):return where/(prefix+'_task-restingstate_'+k)
    path=f('eeg.set')
    z=loadmat(path,simplify_cells=True)['EEG']
    j=json.loads(f('eeg.json').read_text())
    rate=int(z['srate']);n=int(z['pnts'])
    assert j['SamplingFrequency']==z['srate']==rate==(2048 if p==41 else 512)
    assert z['trials']==1 and n==z['pnts']==j['RecordingDuration']*rate and n>=144.5*rate
    assert z['nbchan']==j['EEGChannelCount']==64 and j['RecordingType']=='continuous'
    assert z['data']==f'sub-{p}_task-Resting-State_eeg.fdt' and z['xmin']==0 and z['xmax']==(n-1)/rate
    v=pd.read_csv(f('channels.tsv'),sep='\t');c=pd.read_csv(f('electrodes.tsv'),sep='\t')
    coord=json.loads(f('coordsystem.json').read_text())
    assert coord['EEGCoordinateUnits']=='mm' and coord['EEGCoordinateSystem']=='CTF'
    assert set(v.type)=={'EEG'} and set(v.units)=={'uV'}
    labels=[a['labels'] for a in z['chanlocs']]
    assert labels==list(v.name)==list(c.name)
    xyz=np.array([[a[k] for k in 'XYZ'] for a in z['chanlocs']])
    eeg,err,sep=align(labels,c[['x','y','z']].values)
    assert norm(xyz-c[['x','y','z']].values)<1e-6
    e=pd.read_csv(f('events.tsv'),sep='\t')
    np.testing.assert_allclose(e['sample'],[x['latency']-1 for x in z['event']],atol=1e-7,rtol=0)
    np.testing.assert_allclose(e.onset*rate,e['sample'],atol=1e-6,rtol=0)
    assert list(e.value)==[x['type'] for x in z['event']]
    assert list(e[e.value=='boundary']['sample'])==[-.5]
    assert np.all(np.diff(e['sample'])>=0)
    eye=e.value.isin(['RS_EC','RS_EO'])
    key=e[~eye&(e.value!='boundary')]
    notes=dict(person=p,fs=rate,samples=n,channels=len(eeg),timing_error=norm(e.onset*rate-e['sample']),
               events=len(e),eye=int(eye.sum()),keys=len(key),keys_window=int((key.onset<144.5).sum()),
               standard=int(rate==512 and not len(key)),max_mm=err,next_mm=sep)
    return notes,path,labels,eeg

def measure(folder,person,row):
    notes,file,labels,names=header(folder,person)
    n=notes['samples'];rate=notes['fs']
    g=folder/row['dataset']/row['file']
    h=checked(g,row)
    assert g.name==file.with_suffix('.fdt').name and g.stat().st_size==n*64*4
    x=np.memmap(g,dtype='<f4',mode='r',shape=(n,64)).T
    assert np.isfinite(x).all()
    # MNE's reader handles the BIDS rename of the pointer inside the SET file.
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        p=Path(tmp)/file.name;p.write_bytes(file.read_bytes());p.with_suffix('.fdt').symlink_to(g)
        r=mne.io.read_raw_eeglab(p,preload=False,verbose='ERROR')
        assert r.n_times==n and r.info['sfreq']==rate and r.ch_names==labels
        for a in [0,n//2,n-512]:
            np.testing.assert_allclose(r.get_data(start=a,stop=a+512)*1e6,x[:,a:a+512],rtol=1e-12,atol=1e-10)
    # First endpoint is floor(40 ms) samples after the 0.5 second offset.
    boundary=np.arange(36)*4*rate+rate//2
    ends=boundary[:,None]+np.arange(1,101)*rate//25
    assert ends[-1,-1]==144.5*rate
    s=spatial(x[:,:ends[-1,-1]],names)
    # Independent explicit electrode reconstruction in the original cap labels.
    u=np.array([x[labels.index('A13'),:s.shape[1]],x[labels.index('B18'),:s.shape[1]]],float)
    for i,group in enumerate([['A12','A14','A18','A10'],['B17','B19','B23','B13']]):
        for k in group:u[i]-=.25*x[labels.index(k),:s.shape[1]].astype(float)
    np.testing.assert_allclose(u,s,rtol=0,atol=1e-10)
    a=alpha(s,ends,rate);drive=rightward(a)
    assert a.shape==(36,100,2) and np.isfinite(a).all()
    notes.update(sha256=h,window=digest(s),packets=digest(a),min_std=float(drive.std(1).min()),
                 range_uV=np.ptp(s),flat=int(np.sum(np.ptp(x,axis=1)==0)),bytes=g.stat().st_size)
    return notes,dict(amp=a,start=boundary,ends=ends,rate=rate)

def run(folder,dest,batch):
    plan=pd.read_csv(PLAN)
    dest.mkdir(exist_ok=True,parents=True)
    if batch=='Meta':
        q=[header(folder,p)[0] for p in range(1,166)]
        t=pd.DataFrame(q)
        assert t.standard.sum()==160
        t.drop(columns='person').groupby(['fs','standard']).agg({'events':['sum','size'],'keys':'sum','keys_window':'sum',
                      'samples':'sum','max_mm':'max','next_mm':'min','timing_error':'max'}).to_csv(dest/'headers_summary.csv')
        t.to_csv(dest/'headers.csv',index=False)
        print(t.groupby(['fs','standard']).size())
        return
    if batch=='finish':
        t=pd.concat([pd.read_csv(dest/f'audit-{j:02}.csv') for j in range(1,6)],ignore_index=True)
        assert t.person.tolist()==list(range(1,166)) and t.sha256.nunique()==t.window.nunique()==t.packets.nunique()==165
        assert t.standard.sum()==160 and t.min_std.min()>0
        h=ROOT/'results/S171';h.mkdir(exist_ok=True,parents=True)
        s=t.groupby(['fs','standard']).agg(files=('person','size'),events=('events','sum'),keys=('keys','sum'),
           keys_window=('keys_window','sum'),samples=('samples','sum'),bytes=('bytes','sum'),max_mm=('max_mm','max'),
           alt_mm=('next_mm','min'),clock_error=('timing_error','max'),flat_channels=('flat','sum'),
           unique_originals=('sha256','nunique'),unique_window=('window','nunique'),unique_drives=('packets','nunique'))
        s.to_csv(h/'source.csv');print(s.to_string())
        return
    out=[]
    for row in plan[plan.dataset=='Rest-'+batch].to_dict('records'):
        p=int(row['file'][4:7]);notes,arrays=measure(folder,p,row)
        f=dest/f'R{p:03}.npz';np.savez(f,**arrays)
        with np.load(f) as z:
            for k,v in arrays.items():np.testing.assert_array_equal(v,z[k])
        out.append(notes)
    assert len(out)==33
    pd.DataFrame(out).to_csv(dest/('audit-'+batch+'.csv'),index=False)
    print(batch,len(out),sum(v['bytes'] for v in out))

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
