"""S528, public 55-person marker provenance and spacing-only confirmatory test."""
import numpy as np
import pandas as pd
from pathlib import Path
from hashlib import sha256
from first_order import BASE,ROOT,tab
from gap_prior import gap_score,insertion,evaluate_score
from won_matlab import STORE,OUT,digest
from won_release import ALT
from appliance_eeg import interval,idx

KEYS=BASE/'s528keys'


def verify():
    assert digest(list(STORE.glob('*.npz')))==pd.read_csv(ROOT/'results/S528/source_seal.csv').iloc[0].to_dict()
    objects=pd.read_csv(ROOT/'results/S528/objects.csv').set_index('source')
    assert digest(list(OUT.glob('case*/*')))==objects.loc['figshare'].to_dict()
    assert digest(list((ALT/'nm001642').rglob('sub-*.*')))==objects.loc['mirror'].to_dict()


def original(k):
    path=OUT/f'case{k:03d}'
    with np.load(STORE/f'{k:03d}.npz')as z:
        assert int(z['sampling'])==512
        d=z['markers'];names=z['channel']
        x=z['reference']if 'reference'in z.files else np.fromfile(next(path.glob('*.fdt')),dtype='<f4').reshape(-1,32)
    assert d.shape==(600,2)and len(names)==32 and np.all(np.diff(d[:,0])>0)
    t=d[:,0].reshape(40,15)
    y=(d[:,1]==1).reshape(t.shape)
    assert np.all(y.sum(1)==1)and np.unique(names).size==32
    return x,names,t,y


def independent():
    pilot=ALT/'nm001642'
    events=pd.read_csv(next(pilot.rglob('*_events.tsv')),sep='\t')
    header=next(pilot.rglob('*.vhdr')).read_text(encoding='utf-8-sig')
    rates=[q for q in header.splitlines()if q.startswith('SamplingInterval=')]
    assert 'DataOrientation=MULTIPLEXED'in header and 'BinaryFormat=IEEE_FLOAT_32'in header
    assert len(rates)==1 and np.isclose(float(rates[0].split('=')[1])*512,1.e6)
    c=[q.split('=')[1].split(',')for q in header.splitlines()if q.startswith('Ch')and '='in q and q[2].isdigit()]
    x,names,t,y=original(4)
    np.testing.assert_equal(names,np.array([q[0]for q in c]))
    scale=np.array([float(q[2])for q in c])
    assert np.all(scale==.1)
    v=np.fromfile(next(pilot.rglob('*.eeg')),dtype='<f4').reshape(-1,32)
    assert v.shape==x.shape
    np.testing.assert_array_equal(events['sample'],t.ravel())
    np.testing.assert_array_equal(events.trial_type=='target',y.ravel())
    np.testing.assert_array_equal(events.value==1,y.ravel())
    converted=x.astype(float)/scale
    err=np.abs(v*scale-x)
    # Count a reference match at the declared storage resolution. No filtering.
    low=(v.astype(float)+np.nextafter(v,np.float32(-np.inf)))*.5
    high=(v.astype(float)+np.nextafter(v,np.float32(np.inf)))*.5
    tab(528,'mirror',[dict(people=1,channels=v.shape[1],events=len(events),time_matches=len(events),
            role_matches=len(events),signal_values=x.size,exact_after_float32=int(np.sum(converted.astype(np.float32)==v)),
            within_rounding=int(np.sum((converted>=low)&(converted<=high))),max_error_uv=err.max(),
            mean_error_uv=err.mean(),native_rate=512)])


def run():
    verify()
    independent()
    KEYS.mkdir(exist_ok=True)
    rows=[];gaps=[]
    for k in range(1,56):
        x,names,t,y=original(k)
        assert np.min(t)-102>=0 and np.max(t)+513<=len(x)
        pred=np.stack([gap_score(u)for u in t])
        complete=[insertion(u,6)for u in t]
        key='pilot'if k==4 else 'held'
        margin=np.min(t[1:,0]-t[:-1,-1])
        bits=np.diff(t,axis=1)
        gaps.append(dict(part=key,who=k,low=bits.min(),high=bits.max(),distinct=len(np.unique(bits)),min_break=margin))
        for j,(b,u,v)in enumerate(zip(y,pred,complete)):
            ok=v is not None
            z=evaluate_score(u,b)
            h=int(np.flatnonzero(b)[0])
            rows.append(dict(part=key,who=k,stream=j,completed=int(ok),endpoint=int(h==0 or h==14),
                       reconstructed_target=int(ok and v[1][h]==h+3),**z))
    t=pd.DataFrame(rows);g=pd.DataFrame(gaps)
    g.to_csv(KEYS/'clock.csv',index=False);t.to_csv(KEYS/'gap.csv',index=False)
    tab(528,'timing',g.groupby('part').agg(people=('who','size'),min_gap=('low','min'),max_gap=('high','max'),
        max_distinct=('distinct','max'),min_break=('min_break','min')).reset_index())
    ans=[]
    for a,d in t.groupby('part'):
        p=d.groupby('who')[['top','auc']].mean()
        I=idx(a,[0]*len(p),seed=528)
        ans.append(dict(part=a,people=len(p),streams=len(d),events=15*len(d),hits=d.top.sum(),
              top=p.top.mean(),auc=p.auc.mean(),least=p.top.min(),expected=1/15,
              min_gap_hit=interval(p.top.to_numpy(),I)['ci025'],max_gap_hit=interval(p.top.to_numpy(),I)['ci975'],
              unique=d.unique.sum(),completed=d.completed.sum(),endpoint=d.endpoint.sum(),
              consistent_target=d.reconstructed_target.sum()))
    tab(528,'timing_rank',ans)
    print(pd.DataFrame(ans).to_string(index=False))


if __name__=='__main__':run()
