"""S136. Compare published recordings, replay the frozen external R6 contrasts."""
from pathlib import Path
import sys,io,json,zipfile,hashlib,struct,tempfile
import numpy as np
from scipy.stats import rankdata
import pandas as pd
from multisite_source import ROOT,originals,verified_archive
from stats_common import describe
from concurrent.futures import ProcessPoolExecutor

H=lambda x:hashlib.sha256(x).hexdigest()
METHODS=['slat','sym_equal','sym_source','ea_mdm']

def archive(vault,lookup=None):
    index={}
    if lookup:m=pd.read_csv(lookup).set_index('original_path')
    for key,entry in originals().items():
        if not key.startswith('Research10-Merged/'):continue
        k=key.rsplit('/',1)[1]
        if not ((k.startswith(('Dreyer-','Cache-Dreyer-','Wave-Dreyer-','Models-','Train-F')) and k.endswith('.zip')) or k=='Code.zip'):continue
        path=vault/m.loc[key,'drive_id'] if lookup else vault/key
        index[k]=verified_archive(path,entry)
    return index

def unpack(u):
    with np.load(io.BytesIO(u),allow_pickle=False) as f:return {k:f[k] for k in f.files}

def original_pair(source,index):
    pinned=json.loads((ROOT/'catalog/dreyer_check.json').read_text())['osf']
    memb={Path(r['key']).name:r for r in json.loads((ROOT/'catalog/dreyer_members.json').read_text())}
    def record(p,run):
        g=f'A{p}_R{run}_onlineT.gdf'
        u=(source/g).read_bytes()
        assert H(u)==memb[g]['sha256'] and u[:8]==b'GDF 1.25'
        n,num,fs,d=struct.unpack_from('<qIII',u,236)
        assert (num,fs,d)==(1,512,32)
        header=int.from_bytes(u[184:192],'little')
        assert header==256*(d+1)
        for off,k in [(216,1),(220,17)]:assert np.all(np.frombuffer(u,offset=256+off*d,dtype='<i4',count=d)==k)
        pos=header+n*d*8
        signal=u[header:pos]
        assert u[pos]==1
        m=int.from_bytes(u[pos+4:pos+8],'little')
        t=np.frombuffer(u,offset=pos+8,dtype='<u4',count=m).astype(int)-1
        y=np.frombuffer(u,offset=pos+8+4*m,dtype='<u2',count=m).astype(int)
        assert len(u)==pos+8+6*m
        key=f'sub-{p}.zip'
        b=(source/key).read_bytes()
        assert H(b)==pinned[key]['osf_sha256'] and hashlib.md5(b).hexdigest()==pinned[key]['osf_md5']
        with zipfile.ZipFile(io.BytesIO(b)) as z:
            fname=f'sub-{p}/eeg/sub-{p}_task-R{run}online_'
            tab=pd.read_csv(io.BytesIO(z.read(fname+'events.tsv')),sep='\t')
            edf=z.read(fname+'eeg.edf')
        j=np.isin(y,[769,770])
        cue=tab[tab.trial_type.isin([769,770])]
        assert len(cue)==40
        np.testing.assert_array_equal(cue.trial_type,y[j])
        np.testing.assert_array_equal(cue['sample'],t[j])
        import pyedflib
        with tempfile.TemporaryDirectory() as folder:
            f=Path(folder)/'data.edf';f.write_bytes(edf)
            with pyedflib.EdfReader(str(f)) as obj:
                assert obj.signals_in_file==32 and (obj.getSampleFrequencies()==512).all()
                channels=obj.getSignalLabels()
                raw=np.stack([obj.readSignal(i,digital=True) for i in range(32)])
                values=np.stack([obj.readSignal(i) for i in range(32)])
        for k,path in index.items():
            if not k.startswith('Wave-Dreyer-'):continue
            with zipfile.ZipFile(path) as z:
                name=f'wave/Dreyer/D{p}.npz'
                if name in z.namelist():w=unpack(z.read(name));break
        mask=w['run']==run
        np.testing.assert_array_equal(w['hand'][mask],y[j]-769)
        np.testing.assert_array_equal(w['source_sample'][mask],t[j])
        return dict(header=u[:header],signal=signal,n=n,t=t,y=y,edf=edf,raw=raw,channels=channels,values=values,
                    waves=w['wave'][mask])
    a,b=record(13,6),record(14,3)
    assert a['channels']==b['channels']
    np.testing.assert_array_equal(a['t'],b['t'])
    return dict(channels=32,samples=a['n'],gdf_signal_bytes=len(a['signal']),gdf_header_equal=int(a['header']==b['header']),
                gdf_signal_equal=int(a['signal']==b['signal']),events=len(a['t']),event_times_equal=int((a['t']==b['t']).all()),
                cue_pairs=np.isin(a['y'],[769,770]).sum(),discordant_cues=((a['y']!=b['y'])&np.isin(a['y'],[769,770])).sum(),
                discordant_events=(a['y']!=b['y']).sum(),edf_file_equal=int(a['edf']==b['edf']),
                edf_digital_equal=int(np.array_equal(a['raw'],b['raw'])),edf_physical_equal=int(np.array_equal(a['values'],b['values'])),
                archived14_identical=np.all(a['waves']==b['waves'],axis=(1,2)).sum())

def measure(r):
    assert np.allclose(r['horizons'],[1.,1.5,2.,2.5])
    j=r['common_mask'][:,-1]==15
    y=r['hand'][j].astype(bool);l=(~y).sum();h=y.sum()
    cols=[list(r['methods']).index(k) for k in METHODS]
    v=r['scores'][j,-1][:,cols];assert np.isfinite(v).all()
    rank=rankdata(v,axis=0)
    auc=(rank[y].sum(axis=0)-h*(h+1)/2)/(h*l)
    left=(v[~y]<=0).mean(0);right=(v[y]>0).mean(0)
    return pd.DataFrame(dict(method=METHODS,n=len(y),auc=auc,ba=(left+right)/2,min_side=np.minimum(left,right)))

def read_scores(path):
    rows=[];validate={}
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if not name.endswith('/Trial-scores.npz'):continue
            _,p,k,_=name.split('/');v=unpack(z.read(name))
            fold=int(v['fold']);assert k==f'fold{fold}'
            rows.append(measure(v).assign(person=p,fold=fold))
            if p in ('D13','D14'):validate[p,fold]=v
    return pd.concat(rows,ignore_index=True),validate

def adjust(index,validate):
    # The four model modules are from the SHA-pinned archived project code.
    # Only the prediction function is used. No model is fitted and no pickle
    # is deserialized. Reproduce original predictions before making a change.
    rows=[];diff=[]
    proven={}
    for i in range(1,26):
        name=f'F{i:02}.npz'
        with zipfile.ZipFile(index[f'Train-F{i:02}.zip']) as z:
            proven[name]=H(z.read('mi_cache/Forenzo/'+name))
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)/'r6frozen';root.mkdir()
        with zipfile.ZipFile(index['Code.zip']) as z:
            for k in ('__init__','engine','geometry','fusion','fit'):
                (root/(k+'.py')).write_bytes(z.read('model/'+k+'.py'))
        sys.path.insert(0,d)
        try:from r6frozen.engine import predict
        finally:sys.path.pop(0)
        for person,run in [('D13',6),('D14',3)]:
            name='cache/Dreyer/'+person+'.npz'
            for k,path in index.items():
                if not k.startswith('Cache-Dreyer-'):continue
                with zipfile.ZipFile(path) as z:
                    if name in z.namelist():raw=z.read(name);break
            data=unpack(raw)
            for fold in range(1,6):
                original=validate[person,fold]
                with zipfile.ZipFile(index[f'Models-{fold:02}.zip']) as z:m=z.read(f'models/fold{fold}.npz')
                model=unpack(m)
                assert H(m)==str(original['model_sha256']) and H(raw)==str(original['input_sha256'])
                assert sorted(np.r_[model['source_ids'],model['calibration_ids'],model['held_ids']])==list(range(1,26))
                for i,basename,digest in zip(model['source_ids'],model['source_files'],model['source_sha256'],strict=True):
                    assert basename==f'F{i:02}.npz' and proven[basename]==digest
                v=predict(model,data,'Dreyer',person)
                np.testing.assert_array_equal(v['trial_id'],original['trial_id'])
                np.testing.assert_array_equal(v['common_mask'],original['common_mask'])
                cols=[list(v['methods']).index(k) for k in METHODS]
                a=v['scores'][:,-1,cols];b=original['scores'][:,-1,cols]
                np.testing.assert_allclose(a,b,rtol=1.e-6,atol=1.e-6,equal_nan=True)
                np.testing.assert_allclose(measure(v).iloc[:,1:],measure(original).iloc[:,1:],rtol=0,atol=1.e-12)
                keep=np.flatnonzero(data['run']!=run)
                alt=predict(model,data,'Dreyer',person,order=keep)
                assert len(alt['hand'])==len(v['hand'])-40
                past=v['run'][keep]<run
                np.testing.assert_allclose(a[keep][past],alt['scores'][past,-1][:,cols],rtol=0,atol=1.e-9,equal_nan=True)
                rows.append(measure(alt).assign(person=person,fold=fold))
                diff.append((np.nanmax(abs(a-b)),int((~past).sum()),int(np.sum(
                           np.signbit(a[keep][~past])!=np.signbit(alt['scores'][~past,-1][:,cols])))))
    return pd.concat(rows,ignore_index=True),diff

def summarize(t,mode):
    table=pd.read_csv(ROOT/'history/R6/R6-Recomputed.csv')
    assert t.groupby(['person','method']).fold.nunique().eq(5).all()
    out=[]
    for r in table.itertuples():
        v=t.groupby(['person','method'])[r.metric].mean().unstack()*100
        a,b=v[r.method],v[r.reference]
        if mode=='full':np.testing.assert_allclose([a.mean(),b.mean()],[r.method_pp,r.reference_pp],rtol=0.,atol=1.e-10)
        out.append(dict(treatment=mode,metric=r.metric,method=r.method,reference=r.reference,method_pp=a.mean(),
                        reference_pp=b.mean(),**describe(a-b)))
    return pd.DataFrame(out)

def run(source,vault,lookup,dest):
    index=archive(vault,lookup)
    rec=original_pair(source,index);print(rec,flush=True)
    scores=[];raw={}
    with ProcessPoolExecutor(4) as pool:
        for t,r in pool.map(read_scores,[v for k,v in index.items() if k.startswith('Dreyer-')]):
            scores.append(t);raw.update(r)
    d=pd.concat(scores,ignore_index=True)
    assert len(d)==87*5*4 and not d.duplicated(['person','fold','method']).any()
    s=[summarize(d,'full')]
    adjusted,diff=adjust(index,raw)
    for person in ['D13','D14']:
        s.append(summarize(pd.concat([d[d.person!=person],adjusted[adjusted.person==person]]),'omit_run_'+person))
    s.append(summarize(d[~d.person.isin(['D13','D14'])],'omit_people'))
    dest.mkdir(exist_ok=True,parents=True)
    rec.update(reproduced_folds=len(diff),max_score_error=max(x[0] for x in diff),
             further_per_model_trials=sum(x[1] for x in diff),changed_decisions=sum(x[2] for x in diff))
    pd.DataFrame([rec]).to_csv(dest/'source.csv',index=False)
    z=pd.concat(s,ignore_index=True);z.to_csv(dest/'r6.csv',index=False)
    print(z.query("metric=='auc' and method=='slat'")[['treatment','reference','estimate','lo','hi']].round(5).to_string(index=False))
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
