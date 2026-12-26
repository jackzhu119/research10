"""Validation of dual event streams, physical masking and train-test reuse."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from tu_panels import folders,read,ITEMS,ROOT
from panel_bnci import sha
from tu_windows import identity

def receipts(base,tag):
    phases=[];shared=[];rows=[]
    for i,p in enumerate(folders(base,tag)):
        a=pd.read_csv(p/'summary.csv')
        assert list(a.stage)==[0,1]
        assert set(a.tag)=={tag}and set(a['index'])=={int(p.name.split('-')[1])}
        o=pd.read_csv(p/'overlap.csv')
        shared.append(o.assign(person=i))
        t=pd.read_csv(p/'trials.csv')
        for stage in (0,1):
            z=a.iloc[stage]
            assert sha(p/f'view{stage}.npz')==z.feature_sha
            with np.load(p/f'view{stage}.npz',allow_pickle=False)as q:
                stim=q['physical']
                assert identity(stim)==z.stim_sha and identity(q['ticks'])==z.clock_sha
            with np.load(p/f'labels{stage}.npz',allow_pickle=False)as q:
                y=q['annotations']
            v,_,_,_,_=read(p,stage,8,False)
            h=t[t.stage==stage].set_index('trial')
            assert len(h)==z.trials==len(v)
            for position,(trial,ix,ok)in enumerate(v):
                r=h.loc[trial]
                assert r.entries==sum(map(len,ix))
                keep=ok and r.perfect
                if keep:
                    flat=np.concatenate(ix)
                    np.testing.assert_array_equal(y[flat]==1,stim[flat]==int(r.choice))
                rows.append(dict(person=i,stage=stage,order=position,trial=int(trial),script=r.script,choice=int(r.choice),
                    marked=r.entries,balanced=r.permutation,covered=ok,consistent=r.perfect,score=keep,coincident=bool(r.duplicate_samples)))
        phases.append(a)
    allfiles=pd.concat(phases,ignore_index=True)
    assert len(allfiles)==2*allfiles.raw_sha.nunique()
    o=pd.concat(shared,ignore_index=True)
    m=pd.DataFrame(rows)
    m['reused']=m.script.isin(m.loc[m.stage==0,'script'])
    return allfiles,o,m
def overlaps(o):
    hashes=pd.concat([o[['person','first_sha']].rename(columns={'first_sha':'value'}),o[['person','second_sha']].rename(columns={'second_sha':'value'})])
    crossing=hashes.groupby('value').person.nunique()
    return dict(files=len(o),same_raw=int(o.same_buffer.sum()),cross_record_identical=int((crossing>1).sum()),
        nonunique_keys=int((~o.key_unambiguous).sum()),matches=int(o.common_keys.sum()),
        exact=int(o.common_rows.sum()),shared_used_ticks=int(o.exact_used_clock.sum()),same_onsets=int(o.common_onset.sum()))
def aggregate(a,t):
    z=a.groupby('stage').agg(files=('raw_sha','nunique'),samples=('values','sum'),events=('events','sum'),episodes=('trials','sum'),
        clock_error=('clock_err','max'),complete_post=('valid_post','sum'),complete_pre=('valid_pre','sum'),unique_features=('feature_sha','nunique'))
    z=z.join(t.groupby('stage').agg(physical=('covered','sum'),consistent=('consistent','sum'),coincident=('coincident','sum'),
        balanced=('balanced','sum'),eligible=('score','sum'),distinct_orders=('script','nunique'),known_orders=('reused','sum')))
    return z
def run(base,tag):
    a,o,t=receipts(base,tag)
    private=base/f's295checks-{tag}';private.mkdir(exist_ok=True)
    out=ROOT/'results/S295'/tag;out.mkdir(parents=True,exist_ok=True)
    t.to_csv(private/'episodes.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    o.to_csv(private/'buffers.csv',index=False)
    a.to_csv(private/'signals.csv',index=False)
    b=pd.DataFrame([overlaps(o)])
    b.to_csv(out/'overlap.csv',index=False)
    z=aggregate(a,t)
    z.to_csv(out/'inputs.csv')
    print(tag,b.to_string(index=False));print(z.to_string())
    if b.cross_record_identical.iloc[0]>0:raise ValueError('duplicate subject buffer needs review')
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
