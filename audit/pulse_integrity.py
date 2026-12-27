"""S468. Second BI2015b parser for source archives containing a receipt anomaly.
Read only the marker column for this audit. No exclusions or onset imputation.
"""
from pathlib import Path
import io, zipfile, hashlib
import numpy as np
import pandas as pd
from scipy.io import loadmat
from additional_marker_sources import HOME as RAW, record
from first_order import BASE,tab

VIEW=BASE/'s454views/bi2015b'

def pulses(status):
    """Transitions of raw status instead of sanitized-ID runs."""
    s=np.asarray(status,dtype=np.int64)
    np.testing.assert_array_equal(s,status)
    if s.ndim!=1 or len(s)==0:raise ValueError('nonempty marker stream required')
    edges=np.r_[0,np.flatnonzero(s[1:]!=s[:-1])+1,len(s)]
    intervals=[]
    ids={k+j:(6*((i%2))+j,i//2) for i,k in enumerate((20,40,60,80,160,180)) for j in range(6)}
    chunk=[];stray=[]
    for a,b in zip(edges[:-1],edges[1:]):
        u=int(s[a])
        if u in ids:chunk.append((a,b-a,*ids[u]))
        elif u==102:
            intervals.append((a,np.array(chunk,dtype=np.int64).reshape(-1,4)))
            chunk=[]
        elif u>0 and not 100<=u<=112:stray.append((a,b-a,u))
    if chunk:raise ValueError('unverified trailing marker group')
    return intervals,stray

def audit(folder,row,release):
    fname='group_%02d_mat.zip'%row.pair
    path=RAW/'bi2015b'/folder.name/fname
    with path.open('rb')as fd:
        assert release[fname]['checksum']=='md5:'+hashlib.file_digest(fd,'md5').hexdigest()
    with zipfile.ZipFile(path)as z:
        obj=loadmat(io.BytesIO(z.read(row.file)))
    data,=[a for k,a in obj.items()if not k.startswith('_')and a.ndim==2 and 66 in a.shape]
    if data.shape[1]!=66:data=data.T
    intervals,other=pulses(data[:,65])
    assert len(intervals)==row.stops and sum(len(x)for _,x in intervals)==row.onsets
    assert sum(w for _,w,_ in other)==row.codes_unknown
    good=[(a,x)for a,x in intervals if len(x)==12]
    bad=[(a,x)for a,x in intervals if len(x)!=12]
    assert len(good)==row.groups and sum(len(x)for _,x in bad)==row.incomplete
    with np.load(folder/(row.source+'.npz'),allow_pickle=False)as original:
        np.testing.assert_array_equal(original['stop'],[a for a,x in good])
        for j,field in enumerate(['ticks','width','clean','role']):
            np.testing.assert_array_equal(original[field],[x[:,j] for a,x in good])
    ts=np.concatenate([x[:,0]for _,x in intervals])
    special=[dict(marker=c,width=w,nearest_onset=int(np.min(np.abs(ts-i))))for i,w,c in other]
    reject=[dict(events=len(x),distinct_ids=len(set(x[:,2])),repeated_ids=len(x)-len(set(x[:,2])),
         min_interval=np.min(np.diff(x[:,0]))if len(x)>1 else -1,width_min=np.min(x[:,1])if len(x)else -1)
         for _,x in bad]
    return dict(files=1,stops=row.stops,onsets=row.onsets,retained=len(good),
           matched_markers=12*len(good),malformed=len(bad),discarded_events=row.incomplete,
           unknown=row.codes_unknown),special,reject

def run():
    receipts=sorted(VIEW.glob('??/recordings.csv'))
    bybatch={path.parent:pd.read_csv(path) for path in receipts}
    assert len(bybatch)==11
    flagged=lambda r:(r.codes_unknown>0)|(r.incomplete>0)|(r.stops!=60)|(r.groups!=60)
    allrows=pd.concat(list(bybatch.values()),ignore_index=True)
    counts=[];status=[];excluded=[];rp=record('bi2015b')
    for base,table in bybatch.items():
        if not flagged(table).any():continue
        # Recheck every file in an affected archive, including its clean sessions.
        for r in table[table.pair.isin(table[flagged(table)].pair)].itertuples():
            summary,obs,bad=audit(base,r,rp)
            counts.append(summary);status.extend(obs);excluded.extend(bad)
    assert sum(r['unknown']for r in counts)==allrows.codes_unknown.sum()
    assert sum(r['discarded_events']for r in counts)==allrows.incomplete.sum()
    assert allrows.stops.sum()==5280 and allrows.groups.sum()+len(excluded)==allrows.stops.sum()
    summary=dict(release_files=len(allrows),flagged_files=flagged(allrows).sum(),
             release_stops=allrows.stops.sum(),release_retained=allrows.groups.sum(),
             **pd.DataFrame(counts).sum().to_dict())
    print(summary,status,excluded)
    tab(468,'pulse_audit',[summary])
    tab(468,'unknown_pulses',pd.DataFrame(status).value_counts().rename('count').reset_index())
    tab(468,'discarded',excluded)

if __name__=='__main__':run()
