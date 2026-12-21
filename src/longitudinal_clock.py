"""S158. NETBCI original BrainVision and Brandl native MATLAB event ordering."""
from pathlib import Path
from collections import Counter
import re,sys,json,hashlib
import numpy as np
import pandas as pd
import h5py
from multisite_source import sha,ROOT,WIDE,columns

def check_meta(base,study):
    t=pd.read_csv(ROOT/'catalog'/(study+'_metadata.csv'))
    for r in t.itertuples():
        f=base/(study+'-Meta')/r.file
        assert f.stat().st_size==r.bytes and sha(f)==r.sha256

def nominal(cue):
    """Retrospective clock audit, never call it a streaming prediction."""
    gap=np.diff(cue)
    return np.r_[0,np.cumsum(np.rint(gap/np.median(gap)).astype(int))]

def pair_counts(y,clock):
    old=(np.diff(clock)==1)&(clock[1:]%2==1)
    return int(old.sum()),int((y[1:][old]==y[:-1][old]).sum())

def diagnostic(cue,fs,y):
    t=nominal(cue)
    a,b=pair_counts(y,np.arange(len(y)));c,d=pair_counts(y,t)
    return dict(n=len(y),pairs=a,bad=b,gaps=int(t[-1]+1-len(y)),recovered_pairs=c,miss=d,
             short=np.diff(cue).min()/fs,long=np.diff(cue).max()/fs,labels=int(y.sum()),
             word=hashlib.sha256(bytes(y.tolist())).hexdigest())

def paths(p,d,r):
    f=f'sub-{p:02}_ses-{d:02}_task-MotorImageryRest_run-{r:02}_'
    g=f'sub-{p}_ses-{d:02}_task-imagery_run-{r:02}_'
    return (f'sourcedata/sub-{p:02}/ses-{d:02}/eeg/'+f,f'sub-{p}/ses-{d:02}/eeg/'+g)

def net(base,p,d,r):
    m=base/'NET-Meta'
    native,new=paths(p,d,r)
    source=lambda name:m/(native+name)
    info=json.loads(source('eeg.json').read_text())
    fs=info['SamplingFrequency']
    assert info['TaskName']=='MotorImageryRest' and info['EEGChannelCount']==74 and info['RecordingType']=='continuous'
    side=pd.read_csv(source('channels.tsv'),sep='\t')
    assert len(side)==74 and set(side.type)=={'EEG'} and set(side.status)=={'good'}
    np.testing.assert_allclose(side.sampling_frequency,fs,rtol=1.e-7)
    names=side.name.str.upper().to_list()
    assert set(WIDE)<=set(names)
    raw=source('eeg.vhdr').read_text(encoding='utf-8-sig')
    leads=re.findall(r'^Ch([0-9]+)=(.+?),,([0-9.]+),µV',raw,re.M)
    assert [int(n) for n,a,b in leads]==list(range(1,75))
    assert [a.upper() for n,a,b in leads]==names
    assert {float(b) for n,a,b in leads}=={.1}
    for key in ['DataFormat=BINARY','DataOrientation=MULTIPLEXED','BinaryFormat=IEEE_FLOAT_32','NumberOfChannels=74',
               'DataFile='+source('eeg.eeg').name,'MarkerFile='+source('eeg.vmrk').name]:assert key in raw.splitlines(),key
    assert abs(1.e6/float(re.search(r'SamplingInterval=(.*)',raw)[1])-fs)<1.e-6
    marks=source('eeg.vmrk').read_text(encoding='utf-8-sig')
    z=np.array(re.findall(r'^Mk(\d+)=Stimulus,S\s*(\d+),(\d+),1,0',marks,re.M),int)
    t=pd.read_csv(source('events.tsv'),sep='\t')
    u=pd.read_csv(m/(new+'events.tsv'),sep='\t')
    np.testing.assert_array_equal(z[:,0],np.arange(1,len(t)+1))
    np.testing.assert_array_equal(z[:,1],t.value)
    np.testing.assert_array_equal(z[:,2]-1,t['sample'])
    np.testing.assert_array_equal(t.value,t.trial_type)
    np.testing.assert_allclose(t.duration,0.)
    cue=z[:,2]-1;y=z[:,1]-1
    assert set(y)=={0,1}
    np.testing.assert_allclose(cue/fs,t.onset,rtol=0,atol=1.e-8)
    np.testing.assert_array_equal(u.trial_type,np.array(['right_hand','rest'])[y])
    # Derivative uses a common 250 Hz grid even for non-250 Hz runs.
    np.testing.assert_allclose(u['sample']/250.,u.onset,rtol=0,atol=1.e-8)
    np.testing.assert_allclose(u.onset,t.onset,rtol=0,atol=.00200001)
    if fs==250:np.testing.assert_array_equal(u['sample'],cue)
    np.testing.assert_allclose(u.duration.values[:-1],5.)
    np.testing.assert_allclose(u.duration.iloc[-1],{(3,1,3):2.968,(12,2,2):4.976}.get((p,d,r),5.))
    return dict(y=y,cue=cue,fs=fs,names=names,length=round(info['RecordingDuration']*fs)+1,
                key=native+'eeg.eeg',residual=abs(u.onset-t.onset).max())

def capture_net(base,folder,dest):
    check_meta(base,'NET');records=[]
    folder.mkdir(exist_ok=True,parents=True)
    source=pd.read_csv(ROOT/'catalog/source_NET.csv').set_index('file')
    for p in range(1,20):
        for d in range(1,5):
            for r in range(1,7):
                v=net(base,p,d,r);y=v['y'];cue=v['cue'];fs=v['fs']
                expected=int(source.loc[v['key'],'bytes'])
                assert expected==74*4*v['length']
                f=folder/f'NET-{p:02}-{d}-{r}.npz'
                np.savez_compressed(f,**v)
                records.append(dict(person=p,day=d,run=r,fs=fs,**diagnostic(cue,fs,y),
                    derivative_seconds=v['residual'],available=(v['length']-cue[-1])/fs,source_bytes=expected,file=f.name,sha256=sha(f)))
    t=pd.DataFrame(records);t.to_csv(folder/'runs.csv',index=False)
    publish(t,dest,'NET')
def publish(t,dest,key):
    dest.mkdir(exist_ok=True,parents=True)
    t=t.copy()
    t['perfect']=(t.bad==0).astype(int);t['after']=(t.miss==0).astype(int)
    group=['fs','n'] if key=='NET' else ['part','n']
    u=t.groupby(group).agg(runs=('person','size'),people=('person','nunique'),trials=('n','sum'),pairs=('pairs','sum'),
         violations=('bad','sum'),perfect=('perfect','sum'),extra_ticks=('gaps','sum'),clock_pairs=('recovered_pairs','sum'),
         clock_violations=('miss','sum'),clock_perfect=('after','sum'),min_interval=('short','min'),
         max_interval=('long','max'),min_after_final=('available','min'),unique_schedules=('word','nunique'))
    u.to_csv(dest/(key+'_clocks.csv'))
    print(u.round(3).to_string())
    print(t[['n','pairs','bad','gaps','recovered_pairs','miss']].sum().to_dict(),t.word.nunique())
    print('after nominal timing',t[t.miss>0][['person','day','run','n','bad','miss']].head().to_dict('records'))
if __name__=='__main__':capture_net(*map(Path,sys.argv[1:]))
