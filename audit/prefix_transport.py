"""S702. Source-native, recorded-MI-clock, nine central electrodes.
Process only EEG. Side labels for the two later recordings are stored apart.
No physiological state or unrecorded display timing is inferred from markers.
"""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations
import sys
import numpy as np,pandas as pd
from scipy.io import loadmat
from first_order import ROOT,BASE,tab
from long_interval import resolve,validate
from longitudinal_clock import check_meta
from rotation_decomposition import save
from session_long import moment,signals
from typing_packets import digest
from rest_mdm import measured,subset

NAMES=tuple('FCC5h FCC3h FCC4h FCC6h Cz CCP5h CCP3h CCP4h CCP6h'.split())
KEEP={r:tuple(tuple(s for s in NAMES if s not in mask)for mask in combinations(NAMES,r))for r in (1,2)}
IDS=tuple(range(1,30))
RUNS=(0,2,4)
FS=200
FEATURES=BASE/'s702inputs'
HELD=BASE/'s702held'


def name(folder,p):return folder/f'p{p:02}.npz'


def receipt(folder):return digest([name(folder,p)for p in IDS])


def verify(held=False):
    for folder,lab in [(FEATURES,'signals')]+([(HELD,'held')]if held else []):
        assert receipt(folder)==pd.read_csv(ROOT/f'results/S702/{lab}.csv').iloc[0].to_dict()


def read(p):
    with np.load(name(FEATURES,p))as v:
        assert tuple(v['names'])==NAMES
        for j in KEEP:
            np.testing.assert_array_equal(v[f'kept{j}'],KEEP[j])
        return {k:v[k]for k in v}


def truth(p):
    with np.load(name(HELD,p))as v:return v['y']


def collect(p,d,u,m,meta):
    assert u['fs']==FS and u['title']=='MI'and u['yUnit']=='uV'and u['x'].shape==(u['T'],32)
    names=list(map(str,u['clab']))
    assert names[-2:]==['VEOG','HEOG']and len(set(names))==32
    z=u['x'][:,:30].T
    ms=np.asarray(m['time'],float)
    t=np.ceil(ms/5).astype(int)-1
    code=np.array(m['event']['desc'])
    assert len(t)==20 and set(code)=={16,32}and list(m['className'])==['cond1','cond2']
    y=code.astype(int)//16-1
    np.testing.assert_array_equal(np.bincount(y),[10,10])
    np.testing.assert_array_equal(m['y'],np.eye(2)[y].T)
    w=meta/f'sub-{p}/ses-{d}imagery/eeg'
    checked=validate(w,z,FS,t,y,names[:30])
    assert t.min()>=FS*25 and t[-1]+FS*5//2<=z.shape[1]
    x=z[[names.index(c)for c in NAMES]].astype(float)
    assert np.isfinite(x).all()
    part=x[:,:21*FS]
    # Check empty and duplicated consecutive samples, full one-second flat
    # windows and identical prefixes. These are not an artifact detector.
    assert (np.ptp(part,axis=0)>0).all()
    assert np.all(np.any(np.diff(part,axis=1)!=0,axis=0))
    assert np.all(np.ptp(part.reshape(9,21,FS),axis=2)>0)
    stream,fs=signals(x,FS)
    early,rate=signals(part,FS)
    assert fs==rate==FS
    np.testing.assert_array_equal(stream[:,:21*FS],early)
    one=moment(early[:,FS:].reshape(9,20,FS).transpose(1,0,2))
    two=moment(early[:,FS:].reshape(9,10,FS*2).transpose(1,0,2))
    ix=t[:,None]+np.arange(FS//2,FS*5//2)
    assert ix.min()>21*FS-1 and np.unique(ix).size==ix.size
    vals=stream[:,ix].transpose(1,0,2)
    full=moment(vals)
    err=0.
    packet=dict(task=full,one=one,two=two,tick=t)
    for r,layouts in KEEP.items():
        direct=[]
        for k,sites in enumerate(layouts):
            h=[NAMES.index(c)for c in sites]
            reduced=vals[:,h,:]
            # Independently rerun channelwise filtering with the withheld
            # electrodes physically absent in both mask sizes in every run.
            if k==0:
                trial=signals(x[h],FS)[0][:,ix].transpose(1,0,2)
                np.testing.assert_array_equal(reduced,trial)
            v=moment(reduced)
            v2=measured(full,subset(NAMES,sites))
            delta=float(np.max(abs(v2-v)))
            assert delta<1.e-10
            err=max(err,delta)
            direct.append(v)
        packet[f'direct{r}']=np.stack(direct)
    stats=dict(person=p,run=d,commands=len(y),right=int(sum(y)),rows=x.shape[1],
          minimum_gap=checked['minimum'],first_marker=checked['first'],
          margin=checked['first']-21,coverage=checked['mapped'],
          prefix_sha=sha256(part.tobytes()).hexdigest(),record_sha=sha256(x.tobytes()).hexdigest(),
          shorter_filtered=2,max_projection_error=err,reduced_cases=len(y)*45)
    return packet,y,stats


def process(p):
    raw,meta,rel=resolve(BASE,'ShinA',p)
    a=loadmat(raw,simplify_cells=True,variable_names=['cnt'])['cnt']
    b=loadmat(meta/rel.with_name('mrk.mat'),simplify_cells=True,variable_names=['mrk'])['mrk']
    assert len(a)==len(b)==6
    inputs,targets,rows=zip(*(collect(p,d,a[d],b[d],meta)for d in RUNS))
    content={key:np.stack([v[key]for v in inputs])for key in inputs[0]}
    save(name(FEATURES,p),**content,names=NAMES,kept1=KEEP[1],kept2=KEEP[2],train=targets[0])
    save(name(HELD,p),y=np.stack(targets[1:]))
    pd.DataFrame(rows).to_csv(name(FEATURES,p).with_suffix('.csv'),index=False,float_format='%.17g')
    print('verified native EEG',p,flush=True)


def summarize():
    a=pd.concat([pd.read_csv(name(FEATURES,p).with_suffix('.csv'))for p in IDS])
    assert len(a)==a.prefix_sha.nunique()==a.record_sha.nunique()==87
    assert a.coverage.sum()==len(a)and set(a.run)==set(RUNS)
    s=a.groupby('run').agg(people=('person','nunique'),raw_samples=('rows','sum'),
          events=('commands','sum'),right=('right','sum'),first_min=('first_marker','min'),
          first_max=('first_marker','max'),pre_marker_margin=('margin','min'),
          min_gap=('minimum_gap','min'),unique_prefixes=('prefix_sha','nunique'),
          physical_removals=('shorter_filtered','sum'),max_delta=('max_projection_error','max'),
          mask_cases=('reduced_cases','sum')).reset_index()
    tab(702,'coverage',s)
    tab(702,'signals',[receipt(FEATURES)]);tab(702,'held',[receipt(HELD)])
    verify(True)
    print(s.to_string(index=False))


def main(arg):
    if arg=='summary':summarize();return
    check_meta(BASE,'ShinA')
    batch=list(range(1+(int(arg)-1)*7,(1+int(arg)*7)if int(arg)<4 else 30))
    assert batch and set(batch)<=set(IDS)
    with ProcessPoolExecutor(2)as pool:list(pool.map(process,batch))


if __name__=='__main__':main(sys.argv[1])
