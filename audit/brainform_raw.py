"""S487-490 native trigger crosswalk, no answers used for matching or enrollment."""
import io,sys,zipfile,re,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from first_order import BASE,tab
from brainform_download import DIR
from speller_download import streams,FOLDER
from whole_run_views import eeg
from rotation_decomposition import save

A=DIR/'original'
H=BASE/'s490source/author'
F=BASE/'s488views'
K='nm000272'
N=600


def stamp(t):
    y=np.asarray(t)
    if y.ndim!=1 or len(y)<N or (np.diff(y[:N])<=0).any():raise ValueError('timeline')
    return hashlib.sha256(np.diff(y[:N]).astype('<i8').tobytes()).hexdigest()


def timeline():
    q={}
    for k,s in enumerate(streams(K)):
        frame=pd.read_csv(FOLDER/K/(s+'_events.tsv'),sep='\t')
        t=frame['sample'].to_numpy(int)
        assert len(t)==N
        key=stamp(t)
        if key in q:raise ValueError('ambiguous converted timeline')
        q[key]=(s,t)
    assert len(q)==60
    return q


def bids(archive):
    out=defaultdict(list)
    short=0
    with zipfile.ZipFile(archive)as pack:
        for key in sorted(pack.namelist()):
            if not key.endswith('_events.tsv'):continue
            z=pd.read_csv(pack.open(key),sep='\t')
            t=z['sample'].to_numpy(int)
            if len(t)<N:short+=1;continue
            out[stamp(t)].append((key,t[:N],z.value.to_numpy(int)[:N]))
    return out,short


def cohort(pack,case):
    return sorted(f for f in pack.namelist()if '__MAC'not in f and
         f.lower().endswith('.csv')and 'erpautotrainingpipeline_raw_data'in f.lower())


def acquire(pack,file):
    raw=pack.read(file)
    meta='\n'.join(t.decode('utf-8-sig').strip()for t in raw.splitlines()[:5])
    info=dict(lineage=hashlib.sha256(raw).hexdigest(),schema=0)
    required=['#eegchannels: 8','#triggerchannels: 6','#samplingrate: 250']
    if not all(z in meta for z in required):return None,info
    if len(raw.splitlines())<=5:return None,info
    x=pd.read_csv(io.BytesIO(raw),comment='#',header=None).to_numpy(float)
    if x.ndim!=2 or x.shape[1]!=14 or not np.isin(x[:,8],[0,1]).all():return None,info
    info['schema']=1
    return x,info


def panel(name,q,primary,other,shortcount):
    (F/name).mkdir(exist_ok=True,parents=True)
    where=H/'raw_data_pilot.zip'if name=='pilot'else A/'original_raw_data_csv.zip'
    rows=[]
    with zipfile.ZipFile(where)as z:
        for i,file in enumerate(cohort(z,name)):
            who=re.search(r'(?:EXP_P|PILOT_T)(\d+)',file,re.I)
            unit=int(who[1])if who else -1
            fail='failed'in file.lower()
            x,check=acquire(z,file)
            tag='pilot'if name=='pilot'else('earlier'if fail else'unmatched')
            rec=dict(archive=name,file=file,unit=unit,tag=tag,source='',idx=i,
                 ntrig=0,complete=0,signal=0,keycheck=0,clock='',primary_bids=0,
                 failed_bids=0,offset=np.nan,mapping_error=np.nan,corr=np.nan,**check)
            rows.append(rec)
            if x is None:continue
            t=np.flatnonzero(x[:,8]==1)
            rec['ntrig']=len(t)
            if len(t)<N:continue
            t=t[:N]
            key=stamp(t)
            rec.update(complete=1,clock=key,primary_bids=len(primary[key]),failed_bids=len(other[key]))
            begin=int(t[0]-50);end=int(t[-1]+150)
            if begin<0 or end>len(x)or not np.isfinite(x[begin:end,:8]).all():continue
            v=x[t,8:]
            flag=v[:,2]
            ok=np.isin(v[:,2:4],[0,1]).all()and np.all(v[:,2:4].sum(1)==1)
            rec.update(signal=1,keycheck=int(ok),flat=int((np.ptp(x[begin:end,:8],axis=0)==0).sum()),
                segment=hashlib.sha256(np.ascontiguousarray(x[begin:end,:8])).hexdigest())
            # Enrollment must not depend on the flag columns. Check every identity after enrollment.
            if key in q:
                s,u=q[key]
                rec['source']=s
                if name=='pilot' or fail:
                    rec['tag']='source_reuse'
                else:rec['tag']='primary'
                b=primary[key]
                assert len(b)==1
                _,k,label=b[0]
                np.testing.assert_array_equal(u,k)
                np.testing.assert_array_equal(v[:,1],label)
                off=int(t[0]-u[0])
                np.testing.assert_array_equal(t,u+off)
                a=pd.read_csv(FOLDER/K/(s+'_events.tsv'),sep='\t')
                ref=(a.trial_type=='Target').to_numpy()
                mismatch=int(np.sum((flag==1)!=ref))
                X,sites=eeg(K,s)
                assert sites==['Fz','C3','Cz','C4','Pz','PO7','Oz','PO8']
                yy=X[begin-off:end-off]
                xx=x[begin:end,:8]
                assert xx.shape==yy.shape
                c=np.diag(np.corrcoef(xx.T,yy.T),k=8)
                rec.update(mapping_error=mismatch,offset=off,corr=c.min(),pz_corr=c[4],
                          pz_rms=float(np.mean((xx[:,4]-yy[:,4])**2)**.5),
                          target_flags=float(flag.sum()),target_at_first=int((flag[::10]==1).sum()))
            save(F/name/('%03d.npz'%i),X=x[begin:end,:8],t=t-begin,original=t,trigger=v)
    return rows


def data(row):
    path=F/row.archive/('%03d.npz'%row.idx)
    with np.load(path)as n:return dict(n)


def run():
    q=timeline()
    regular,remainder=bids(A/'BIDS.zip');old,fail=bids(H/'BIDS_failed.zip')
    raw_count=sum(map(len,regular.values()))
    old_count=sum(map(len,old.values()))
    for key,(s,t)in q.items():
        assert key in regular and len(regular[key])==1
        np.testing.assert_array_equal(regular[key][0][1],t)
    p=panel('official',q,regular,old,remainder)+panel('pilot',q,regular,old,fail)
    r=pd.DataFrame(p)
    ref=r[r.tag=='primary'].copy()
    assert len(ref)==60 and sorted(ref.source)==streams(K)
    r['duplicate']=r.segment.notna()&(r.duplicated('segment')|r.duplicated('lineage'))
    assert ref.segment.nunique()==60
    r['source_duplicate']=r.segment.notna()&r.segment.isin(ref.segment)&(r.tag!='primary')
    r.to_csv(F/'mapping.csv',index=False)
    report=dict(records=len(ref),native_ids=ref.unit.nunique(),bids_files=raw_count+remainder,
             failed_tables=old_count+fail,failed_table_full=old_count,
             converted=ref.source.nunique(),unique_relative_timelines=ref.clock.nunique(),
             same_absolute_bids=len(q),offset_min=ref.offset.min(),offset_max=ref.offset.max(),
             converted_trigger_differences=ref.mapping_error.sum(),flags=ref.target_flags.sum(),
             slot1=ref.target_at_first.sum(),checked=int(ref.keycheck.sum()),
             min_trace_correlation=ref['corr'].min(),min_pz_correlation=ref.pz_corr.min(),
             median_pz_rms=ref.pz_rms.median())
    tab(487,'provenance',[report])
    summary=r.groupby('tag').agg(files=('file','size'),native_ids=('unit','nunique'),
              schema=('schema','sum'),complete=('complete','sum'),signal=('signal','sum'),
              binary_keys=('keycheck','sum'),exact_duplicates=('duplicate','sum'),
              duplicates_of_source=('source_duplicate','sum'),matched_bids=('primary_bids','sum'),
              matched_failed=('failed_bids','sum')).reset_index()
    tab(490,'availability',summary)
    print(report);print(summary.to_string(index=False))


if __name__=='__main__':run()
