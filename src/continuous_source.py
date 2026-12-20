"""Full archive validation and native tick features for doi:10.1184/R1/28452131.v1."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json,sys,io,zipfile,re,traceback,hashlib
import numpy as np
import pandas as pd
import h5py
from public_files import ROOT
from forenzo_source import RecoverableRangeFile,ints,string,sha
from stieger_eeg import digest
from scalp import LABELS,LAP,triad
from rekernel import independent,burg
CONTACTS=[LABELS.index(k) for k in ['C3','C4','CZ']]
def identity(filename):
    m=re.fullmatch(r'S(\d{2})/S\1_Se(\d{2})_(CL|DL|Click|Chance)_R(\d{2})\.mat',filename)
    if not m:raise ValueError(filename)
    return dict(person=int(m[1]),visit=int(m[2]),mode=m[3],run=int(m[4]))

def userfile(base,name):
    return base/'continuous'/'reduced'/(Path(name).stem+'.npz')

def reduce(raw,filename):
    ident=identity(filename)
    with h5py.File(io.BytesIO(raw)) as q:
        e=q['eeg']
        get=lambda k:e[k][()].ravel()
        cells=lambda k:[q[z][()].ravel() for z in get(k)]
        text=lambda k:string(get(k))
        assert get('fs').item()==1000
        fields=dict(subject=text('subject'),session=text('session'),decoder=text('decoder'),run_field=text('run'))
        match=f"{fields['subject']}_{fields['session']}_{fields['decoder']}_{fields['run_field']}"==Path(filename).stem
        l=[string(v).upper() for v in cells('channellabels')]
        assert sorted(l)==sorted(LABELS)
        order=[l.index(k) for k in LABELS]
        t=get('times');p=get('postimes')
        assert len(t)==len(p)*40 and e['data'].shape==(len(t),len(l))
        np.testing.assert_allclose(t,np.arange(len(t)),rtol=0,atol=1.e-7)
        clock_error=float(abs(p-np.arange(1,len(p)+1)*40).max())
        assert clock_error<1.e-6
        n=len(p)
        def pair(name):
            x=np.column_stack([get(name+'/'+a) for a in 'xy'])
            assert x.shape==(n,2)
            return x
        cursor=pair('cursorpos');goal=pair('targetpos')
        kind=[string(x) for x in cells('event/type')]
        pos=ints([x.item() for x in cells('event/latency')])-1
        duration=ints([x.item() for x in cells('event/duration')])
        assert len(pos)==len(kind)==len(duration)
        assert len(pos)%2==0 and kind==['TrialStart','TrialEnd']*(len(pos)//2)
        assert (np.diff(pos)>0).all() and pos.min()>=0 and pos.max()<=len(t)
        assert np.all(pos%40==0) and np.all(duration%40==0)
        assert np.all(pos[1::2]-pos[::2]==duration[::2])
        starts=pos[::2]//40;stops=pos[1::2]//40
        x=e['data'][()]
        assert np.isfinite(x).all()
        wave=np.ascontiguousarray(LAP@x[:,order].T,dtype=np.float32)
    del x
    idx=np.arange(n-3)*40
    loc=idx[:,None]+np.arange(len(l))*wave.shape[1]
    core=burg(wave,loc,1)
    tri=triad(wave,loc[:,CONTACTS])
    np.testing.assert_allclose(core[:,CONTACTS],tri[:,:,1],rtol=1.e-10)
    sig=wave[CONTACTS].astype(float)
    rms=np.lib.stride_tricks.sliding_window_view(sig,160,axis=1)[:,::40].std(-1).T
    assert (rms>0).all() and np.all(np.isfinite(tri)) and np.all(np.isfinite(core)) and np.all(core>0)
    spot=(37*ident['person']+7*ident['visit']+ident['run'])%len(l)
    frame=(883*ident['person']+139*ident['visit']+ident['run'])%len(idx)
    witness=independent(wave[spot,frame*40:frame*40+160],1)
    error=abs(witness/core[frame,spot]-1)
    assert error<1.e-6
    out=dict(channels=np.array(LABELS),starts=starts,stops=stops,events=pos,duration=duration,
             cursor=cursor,goal=goal,amp=np.sqrt(core).astype('f'),octave=np.sqrt(tri[:,:,[0,2]]).astype('f'),
             rms=rms.astype('f'),first=3)
    summary=dict(**ident,**fields,match=match,postimes_error_ms=clock_error,frames=n,trials=len(starts),total=sum(stops-starts).item(),
                 shortest=int(min(stops-starts)),longest=int(max(stops-starts)),
                 cursor_missing=int((~np.isfinite(cursor)).sum()),goal_missing=int((~np.isfinite(goal)).sum()),
                 grid_start=int(starts[0]),grid_end=int(n-stops[-1]),witness=float(error))
    return out,summary

def save(path,vals,summary):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,**vals)
    with np.load(tmp) as r:
        for k,x in vals.items():np.testing.assert_array_equal(r[k],x)
    tmp.replace(path)
    meta=dict(**summary,derived=digest(path))
    path.with_suffix('.json').write_text(json.dumps(meta)+'\n')
    return meta

def cached(base,zi):
    path=userfile(base,zi.filename)
    if path.exists() and path.with_suffix('.json').exists():
        prev=json.loads(path.with_suffix('.json').read_text())
        assert prev['crc']==zi.CRC and prev['bytes']==zi.file_size and prev['derived']==digest(path)
        return prev

def article():
    return json.loads((ROOT/'catalog/continuous_v1.json').read_text())['files']

def get_person(inp):
    base,meta=inp
    folder=base/'continuous'
    folder.mkdir(exist_ok=True,parents=True)
    check=folder/(meta['name']+'.json')
    validated=None
    if check.exists():
        validated=json.loads(check.read_text())
        assert validated['publisher_md5']==meta['computed_md5'] and validated['bytes']==meta['size']
    md=hashlib.md5();hs=hashlib.sha256()
    records=[];errors=[]
    with RecoverableRangeFile(meta) as source,zipfile.ZipFile(source) as z:
        files=sorted([x for x in z.infolist() if x.filename.endswith('.mat')],key=lambda x:x.header_offset)
        assert len(files)==65
        for j,entry in enumerate(files):
            if not validated:
                start=entry.header_offset if j else 0
                end=files[j+1].header_offset if j+1<len(files) else meta['size']
                source.start=start
                source.data=b''.join(source.retrieve(pos,min(pos+(80<<20),end)) for pos in range(start,end,80<<20))
                assert len(source.data)==end-start
                md.update(source.data);hs.update(source.data)
            if r:=cached(base,entry):
                records.append(r)
                continue
            try:
                if validated:source.fill_member(entry)
                raw=z.read(entry)
                assert len(raw)==entry.file_size and zipfile.crc32(raw)==entry.CRC
                info=dict(source=entry.filename,zip_id=meta['id'],bytes=len(raw),crc=entry.CRC,sha256=sha(raw))
                vals,stats=reduce(raw,entry.filename)
                rec=save(userfile(base,entry.filename),vals,dict(**info,**stats))
                records.append(rec)
                del raw,vals
            except Exception as e:
                loc=traceback.extract_tb(e.__traceback__)[-1]
                errors.append((entry.filename,loc.lineno,type(e).__name__,str(e)[:90]))
                if len(errors)<=2:print('failure',errors[-1],flush=True)
        if not validated:
            assert md.hexdigest()==meta['computed_md5']
            validated=dict(name=meta['name'],id=meta['id'],bytes=meta['size'],sha256=hs.hexdigest(),publisher_md5=md.hexdigest())
            check.write_text(json.dumps(validated)+'\n')
    print(meta['name'],'complete',len(records),'failed',len(errors),flush=True)
    return validated,records,errors

def run(base,dest,workers):
    files=[x for x in article() if x['name'].endswith('.zip')]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        out=list(pool.map(get_person,[(base,x) for x in files]))
    summary=pd.DataFrame([r for r,_,_ in out])
    df=pd.DataFrame([r for _,d,_ in out for r in d])
    errors=[e for _,_,d in out for e in d]
    if errors:
        (base/'continuous/errors.json').write_text(json.dumps(errors,indent=2)+'\n')
        raise ValueError(f'Unresolved inputs: {len(errors)}')
    assert len(summary)==10 and len(df)==650 and df.sha256.nunique()==650
    dest.mkdir(exist_ok=True,parents=True)
    df.drop(columns='derived').sort_values('source').to_csv(dest/'source.csv',index=False)
    summary.sort_values('name').to_csv(dest/'archives.csv',index=False)
    table=df.groupby(['visit','mode']).agg(files=('source','size'),people=('person','nunique'),internal_match=('match','sum'),
        trials=('trials','sum'),frames=('frames','sum'),active_steps=('total','sum'),min_duration=('shortest','min'),
        max_duration=('longest','max'),missing=('cursor_missing','sum'),target_missing=('goal_missing','sum'),error=('witness','max'))
    table.to_csv(dest/'coverage.csv')
    print(table.to_string())
    print('publisher',summary.bytes.sum(),'unpacked',df.bytes.sum(),'mismatches',sum(~df.match))

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
