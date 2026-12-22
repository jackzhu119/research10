"""S216. Verify each acquisition clock separately. Do not export individual times."""
from pathlib import Path
import json,sys,re
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
from external_sources import checked
ROOT=Path(__file__).resolve().parents[1]
USER_EXCEPTIONS={('MI',3,1),('ME',3,1),('MI',6,1),('ME',6,1),('ME',5,2),('MI',13,2),('MI',23,2),('MI',24,1)}
def transitions(c):
    series=c.dropna();changes=series.loc[series.ne(series.shift())]
    # Welcome and Goodbye are optional non-task states.
    s=changes[~changes.isin(['Welcome','Goodbye'])]
    if len(s)%3 or set(s.iloc[::3])!={'Fixation'} or set(s.iloc[2::3])!={'Random'}:
        raise ValueError(('unknown schedule',s.value_counts().to_dict()))
    if set(s.iloc[1::3])!={'Left','Right'}:raise ValueError('unknown side')
    idx=s.index.to_numpy().reshape(-1,3)
    if not (np.diff(idx.ravel())>0).all():raise ValueError('clock order')
    return *idx.T,(s.iloc[1::3].values=='Right').astype(int)

def table(base):
    ledger=pd.read_csv(ROOT/'catalog/source_Eye216.csv')
    records={}
    for row in ledger[ledger.file.str.endswith('_sync.csv')].itertuples(index=False):
        _,per,day=re.match('sourcedata/S(\\d+)/Sess(\\d+)/',row.file).group(0,1,2)
        st=row.dataset[-2:];k=(st,int(per),int(day))
        assert k not in records
        records[k]=(base/'ocular'/row.dataset/row.file,row._asdict())
    assert len(records)==126
    return records

def events(base,k):
    st,s,d=k
    pref=f'sub-{s}/ses-{d-1}/eeg/sub-{s}_ses-{d-1}_task-imagery_run-'
    new=base/'ocular/Eye216-MI'
    meta=new if st=='MI' else base/'new/EyeME-Meta'
    path=base/'designs/EyeMI' if st=='MI' else meta
    e=pd.read_csv(path/(pref+'0_events.tsv'),sep='\t')
    other=pd.read_csv(new/(pref+('0' if st=='MI' else '1')+'_events.tsv'),sep='\t')
    pd.testing.assert_frame_equal(e,other,check_dtype=False)
    folder=meta/'sourcedata'/f'S{s:02}'/f'Sess{d:02}'
    a,=folder.glob(st+'*_annotations.json')
    x=pd.DataFrame(json.loads(a.read_text()))
    ann=x[x.phase=='imagery'].reset_index(drop=True)
    np.testing.assert_array_equal(ann.description,e.trial_type)
    np.testing.assert_array_equal(ann.event_code,e.value)
    np.testing.assert_array_equal(ann.onset,e.onset)
    np.testing.assert_array_equal(np.rint(e.onset*1000),e['sample'])
    np.testing.assert_array_equal(e.duration,4)
    np.testing.assert_array_equal(ann.duration,4)
    np.testing.assert_array_equal(ann.trial_count,1+np.arange(len(e)))
    np.testing.assert_array_equal(ann.description,np.where(e.value==2,'right_hand','left_hand'))
    return e,ann

def parse(job):
    base,dst,key,file,row=job
    st,person,day=key
    checked(file,row)
    e,ann=events(base,key)
    raw=pd.read_csv(file,usecols=lambda x:x in ['Time','Cues','RecordingTimestamp','Blinks'],low_memory=False)
    if 'RecordingTimestamp' not in raw:raw['RecordingTimestamp']=np.nan
    fix,cue,off,y=transitions(raw.Cues)
    assert len(e)==len(fix)
    legacy=e['sample'].to_numpy();labels=e.value.to_numpy()-1
    delay=cue-legacy;duration=off-cue
    # Row indices and the exported Time use distinct origins in some files.
    clk=np.rint(raw.Time*1000).to_numpy()-1-np.arange(len(raw))
    off0=np.unique(clk[np.isfinite(clk)])
    anchor=raw.RecordingTimestamp.dropna()
    taps=raw.RecordingTimestamp.reindex(legacy).to_numpy()
    images=ann.image.str.lower().str[0].eq('r').to_numpy()
    gap=np.diff(anchor.to_numpy())-np.diff(anchor.index.to_numpy())
    rows=dict(task=st,person=person,day=day,n=len(e),side_diff=int((y!=labels).sum()),img_diff=int((images!=y).sum()),
              n_time_origins=len(off0),tmin=off0.min(),tmax=off0.max(),time_missing=int(np.isnan(clk).sum()),
              fix_shift=int((legacy!=fix).sum()),minshift=(fix-legacy).min(),maxshift=(fix-legacy).max(),
              n_anchor=len(anchor),at_trig=int(np.isfinite(taps).sum()),at_fix=int(np.isin(fix,anchor.index).sum()),
              min_cue=delay.min(),mean_cue=delay.mean(),max_cue=delay.max(),min_duration=duration.min(),max_duration=duration.max(),
              min_rest=(fix[1:]-off[:-1]).min(),min_to_next=(cue[1:]-off[:-1]).min(),
              paper_missing=key in USER_EXCEPTIONS,anchor_dmin=gap.min() if len(gap) else np.nan,anchor_dmax=gap.max() if len(gap) else np.nan)
    name=st+f'-{person:02}-{day}'
    t=raw.RecordingTimestamp.reindex(fix).to_numpy()
    b=raw.Blinks.fillna(0).to_numpy()
    np.savez_compressed(dst/(name+'.npz'),key=name,y=y,legacy=legacy,labels=labels,fix=fix,cue=cue,off=off,
        anchor=t,marked=anchor.index.to_numpy(),stamp=anchor.to_numpy(),blinks=np.flatnonzero(b!=0),
        image=images,nrow=len(raw),duration=duration,recorded=np.isfinite(clk).sum())
    return rows

def run(base,dst):
    dst.mkdir(parents=True,exist_ok=True)
    src=table(base)
    with ProcessPoolExecutor(4) as pool:
        out=pd.DataFrame(list(pool.map(parse,[(base,dst,k,*v) for k,v in src.items()])))
    out.to_csv(dst/'clocks.csv',index=False)
    print(out.groupby('task').agg({'n':'sum','side_diff':'sum','img_diff':'sum','fix_shift':'sum','min_cue':'min','max_cue':'max','min_duration':'min','min_rest':'min','min_to_next':'min','n_anchor':'sum','at_trig':'sum','at_fix':'sum'}).T)

def aggregate(src,out):
    summary=pd.read_csv(src/'clocks.csv')
    np.testing.assert_array_equal(summary.paper_missing,summary.n_anchor<summary.n)
    assert (summary.n_anchor==summary.at_fix).all() and (summary.at_fix==summary.at_trig).all()
    assert summary.n.sum()==5039 and summary.side_diff.sum()==summary.fix_shift.sum()==0
    assert summary.img_diff.sum()==23 and (summary.n_time_origins==1).all()
    out.mkdir(exist_ok=True,parents=True);rows=[]
    for task,part in summary.groupby('task'):
        for subset,sub in [('all',part),('no_padding',part[part.time_missing==0]),('full40',part[part.n==40])]:
            records=[]
            for r in sub.itertuples():
                with np.load(src/f'{task}-{r.person:02}-{r.day}.npz') as a:
                    np.testing.assert_array_equal(a['fix'],a['legacy'])
                    np.testing.assert_array_equal(a['labels'],a['y'])
                    delay=a['cue']-a['legacy'];duration=a['off']-a['cue']
                    # Portion of the [0.5,2.5)-s nominal task supported by the recorded cue.
                    support=np.maximum(0,np.minimum(2500,duration+delay)-np.maximum(delay,500))
                    records.append(pd.DataFrame(dict(delay=delay,duration=duration,extra=delay+duration-6000,
                        nominal_active_ms=support,old_delay_inside=(delay<=5000)&(delay+duration>=6000))))
            t=pd.concat(records)
            rows.append(dict(task=task,subset=subset,runs=len(sub),people=sub.person.nunique(),trials=len(t),
               fix_equal=int(sub.n.sum()-sub.fix_shift.sum()),side_equal=int(sub.n.sum()-sub.side_diff.sum()),
               image_disagrees=int(sub.img_diff.sum()),missing_rows=int(sub.time_missing.sum()),
               tobii_complete=int((sub.n_anchor==sub.n).sum()),tobii_anchored=int(sub.at_fix.sum()),
               delay_mean_ms=t.delay.mean(),delay_sd_ms=t.delay.std(),delay_min_ms=t.delay.min(),delay_max_ms=t.delay.max(),
               duration_min_ms=t.duration.min(),duration_mean_ms=t.duration.mean(),duration_max_ms=t.duration.max(),
               end_margin_min_ms=t.extra.min(),old_delay_inside=int(t.old_delay_inside.sum()),
               mean_old_task_ms=t.nominal_active_ms.mean(),min_rest_ms=sub.min_rest.min(),min_to_next_ms=sub.min_to_next.min()))
    frame=pd.DataFrame(rows)
    frame.to_csv(out/'alignment.csv',index=False)
    print(frame[['task','subset','trials','delay_mean_ms','old_delay_inside','mean_old_task_ms','end_margin_min_ms']].to_string(index=False))
if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
    aggregate(Path(sys.argv[2]),Path(sys.argv[3]))
