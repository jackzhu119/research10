"""S151. Public event clocks and schedules, blind to EEG features."""
from pathlib import Path
import re,sys,hashlib,json
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from itertools import permutations
ROOT=Path(__file__).resolve().parents[1]
STUDIES=('Sun','EyeME','Damm')
SUN_NAMES=['left_hand','right_hand','feet','rest']
def checked_meta(folder,key):
    frames=pd.read_csv(ROOT/'catalog'/(key+'_metadata.csv'))
    paths=[]
    for x in frames.itertuples():
        p=folder/(key+'-Meta')/x.file
        if x.bytes!=p.stat().st_size or x.sha256!=hashlib.sha256(p.read_bytes()).hexdigest():
            raise ValueError('Sidecar differs from catalogue')
        if x.file.endswith('_events.tsv'):paths.append(p)
    return paths

def damm(t,info):
    # MOABB Damm2026 reports that the dense samples use seconds divided by Fs.
    assert info['SamplingFrequency']==512 and info['NumberOfChannels']==65
    samples=t.onset.to_numpy()*512**2
    seq=5120+np.arange(len(samples))
    assert np.max(abs(samples-seq))<0.001
    assert abs((seq[-1]+1)/512-info['RecordingDuration'])<.005
    v=t.trial_type.to_numpy()
    at=np.flatnonzero(np.r_[True,v[1:]!=v[:-1]])
    assert not t.duration.any()
    changes=v[at]
    np.testing.assert_array_equal(changes[::3],1)
    np.testing.assert_array_equal(changes[1::3],2)
    assert set(changes[2::3])==set(range(3,8))
    np.testing.assert_array_equal(np.diff(at),np.resize([1536,1536,3072],len(at)-1))
    cue=seq[at[2::3]];y=changes[2::3]-3
    return cue,y,int(seq[-1]+1-cue[-1]),len(seq)

def eye(path,t,person,day):
    folder=path.parents[3]/'sourcedata'/f'S{person:02}'/f'Sess{day:02}'
    a,=folder.glob('*_annotations.json')
    raw=pd.DataFrame(json.loads(a.read_text()))
    z=raw[raw.phase=='imagery'].reset_index(drop=True)
    np.testing.assert_array_equal(z.description,t.trial_type)
    np.testing.assert_array_equal(z.onset,t.onset)
    np.testing.assert_array_equal(z.duration,4.)
    np.testing.assert_array_equal(z.event_code,t.value)
    images=z.image.str.lower().str[0].values
    labels=z.description.str[0].values
    diff=int((images!=labels).sum())
    if (person,day)==(4,1):
        # Guttmann-Flury et al., Sci Data. First ME041 EEG trial absent.
        assert diff==23 and len(labels)==39
        np.testing.assert_array_equal(images[1:],labels[:-1])
    else:assert diff==0 and len(labels)==40
    return diff

def brainvision(path,t):
    marker=Path(str(path).replace('events.tsv','eeg.vmrk')).read_text(encoding='utf-8-sig')
    rows=re.findall(r'^Mk(\d+)=Stimulus,S\s*(\d+),(\d+),1,0',marker,re.M)
    w=np.array(rows,int)
    np.testing.assert_array_equal(w[:,0],np.arange(1,len(t)+1))
    np.testing.assert_array_equal(w[:,1],t.value)
    np.testing.assert_array_equal(w[:,2]-1,t['sample'])

def parse(job):
    key,path=job
    info=json.loads(Path(str(path).replace('events.tsv','eeg.json')).read_text())
    t=pd.read_csv(path,sep='\t')
    person=int(re.search(r'sub-(\d+)',path.name)[1])
    day=re.search(r'_ses-(\d+)',path.name)
    day=1 if day is None else int(day[1])+int(key=='EyeME')
    run=int(re.search(r'_run-(\d+)',path.name)[1])
    hz=info['SamplingFrequency']
    task=key;bad=0
    if key=='Damm':
        cue,y,end,dense=damm(t,info)
        task+='-'+('R' if '_task-random_' in path.name else 'S');k=5
        if task=='Damm-S':np.testing.assert_array_equal(y,np.arange(len(y))%5)
    else:
        assert hz==1000 and info['RecordingType']=='continuous'
        cue=t['sample'].to_numpy()
        np.testing.assert_allclose(t.onset,cue/hz,rtol=0,atol=1.e-9)
        y=t.value.to_numpy()-1
        np.testing.assert_array_equal(np.array(SUN_NAMES)[y],t.trial_type)
        end=int(round(info['RecordingDuration']*hz))+1-int(cue[-1]);dense=len(y)
        if key=='Sun':
            k=4;brainvision(path,t)
        else:
            k=2;bad=eye(path,t,person,day)
    n=len(y);assert set(y)==set(range(k))
    def count(offset):
        groups=y[offset:offset+k*((n-offset)//k)].reshape(-1,k)
        return int(np.sum((np.sort(groups,axis=1)==np.arange(k)).all(1)))
    common=y[:n//k*k].reshape(-1,k)
    repeated=(y[1:]==y[:-1]);boundary=np.arange(1,n)%k==0
    rec=dict(study=task,person=person,day=day,run=run,rate=hz,n=n,classes=k,events=dense,
             groups=n//k,ordered=count(0),unique_groups=len(np.unique(common,axis=0)),shift_groups=(n-1)//k,
             shift_ordered=count(1),tail=n%k,min_gap=np.diff(cue).min()/hz,
             max_gap=np.diff(cue).max()/hz,after_final=end/hz,within_same=int(repeated[~boundary].sum()),
             between_same=int(repeated[boundary].sum()),mismatched_images=bad,
             schedule_sha256=hashlib.sha256(bytes(y.tolist())).hexdigest())
    return rec,y,cue

def canonical(x):
    d={}
    return bytes([d.setdefault(int(t),len(d)) for t in x])

def compare40(rows,mi,hgd):
    past={}
    for name,path in [('MI4',mi),('HGD',hgd)]:
        bag=[]
        for f in sorted(path.glob('*.npz')):
            with np.load(f) as v:
                y=v['y'];sep=v['split'] if name=='HGD' else np.char.add(v['phase'],v['day'].astype(str))
                for key in np.unique(sep):
                    block=y[sep==key]
                    # Windows start at aligned groups. No span across day, phase or split.
                    bag.extend(canonical(block[j:j+40]) for j in range(0,len(block)-39,4))
        assert bag
        past[name]=bag
    new=[canonical(y) for r,y,cue in rows if r['study']=='Sun']
    return [dict(study='Sun',reference=name,query_runs=len(new),distinct_after_relabel=len(set(new)),
             windows=len(bag),distinct_windows=len(set(bag)),shared_words=len(set(bag)&set(new))) for name,bag in past.items()]

def run(folder,mi,hgd,dest):
    jobs=[(k,p) for k in STUDIES for p in checked_meta(folder,k)]
    with ProcessPoolExecutor(3) as pool:rows=list(pool.map(parse,jobs))
    t=pd.DataFrame([r for r,y,cue in rows]);assert len(t)==313
    dest.mkdir(parents=True,exist_ok=True)
    f=folder/'Clocks151';f.mkdir(exist_ok=True)
    for r,y,cue in rows:
        key='{study}-{person:02}-{day}-{run}'.format(**r)
        np.savez_compressed(f/(key+'.npz'),y=y,cue=cue)
    t.to_csv(dest/'runs.csv',index=False)
    a=[]
    for name,g in t.groupby('study'):
        h=g.groupby('schedule_sha256').person.nunique()
        k=int(g.classes.iloc[0])
        a.append(dict(study=name,people=g.person.nunique(),runs=len(g),n=g.n.sum(),groups=g.groups.sum(),
            exact=g.ordered.sum(),partial=g['tail'].sum(),shifted=g.shift_ordered.sum(),
            shift_groups=g.shift_groups.sum(),distinct=len(h),cross_person=(h>1).sum(),
            runs_reused=g.schedule_sha256.isin(h[h>1].index).sum(),max_people=h.max(),min_gap=g.min_gap.min(),
            max_gap=g.max_gap.max(),same_within=g.within_same.sum(),same_boundary=g.between_same.sum(),
            mismatched=g.mismatched_images.sum()))
    a=pd.DataFrame(a);a.to_csv(dest/'schedules.csv',index=False);print(a.to_string(index=False))
    b=pd.DataFrame(compare40(rows,mi,hgd));b.to_csv(dest/'overlap.csv',index=False);print(b.to_string(index=False))
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
