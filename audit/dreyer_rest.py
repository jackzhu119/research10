"""S581. Native GDF baseline and causal task features for the Dreyer cohort.

Verify member CRCs against the release directory, check sample decoding by two
readers, cross-check cues and compare covariances to the older 16-bit EDF
preparation. The Zenodo MD5 refers to the full ZIP, not the requested ranges.
The duplicate A13 R6 signal is checked and never enters the outcome data.
"""
import os,time,sys,json,re,zlib,hashlib,struct
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import requests
import numpy as np
import pandas as pd
from rest_sources import BASE,ROOT,CHANNELS,legacy,digest,store,signals,covs,baseline,tab,Q
from cho_rest import META,crosscheck
from dreyer_archive import pins

MAN=META/'gdf_index.json'
RAW=BASE/'s581raw'
LOG=BASE/'s581check'
RELEASE=pins['zenodo']
FS=512


@lru_cache(None)
def manifest():
    assert digest(MAN)=='04abd385574d335a70165ca9a6eee756460a94ec4cc02d11350d67dcba27f35d'
    data=json.loads(MAN.read_bytes())
    rows={}
    for r in data:
        name=r['path']
        if not name.endswith('.gdf'):continue
        m=re.fullmatch(r'BCI Database/Signals/DATA ([ABC])/(\1[0-9]+)/(\2_(?:[OC]E_baseline|R[12]_acquisition|R[3-6]_onlineT)\.gdf)',name)
        if not m or r['method']!=8:raise ValueError(name)
        p=int(m[2][1:]);dest=f'D{p:02d}/'+m[3]
        assert 1<=p<=87 and dest not in rows and r['raw']<80_000_000
        rows[dest]=dict(**r,person=p,dest=dest,stage=m[1])
    assert len(rows)==694
    return rows


def verify_file(f,r):
    if f.is_symlink()or f.stat().st_size!=r['raw']:raise ValueError(f.name)
    raw=f.read_bytes()
    if zlib.crc32(raw)!=r['crc']:raise ValueError('CRC')
    return hashlib.sha256(raw).hexdigest()


def extract(r):
    dst=RAW/r['dest'];dst.parent.mkdir(exist_ok=True,parents=True)
    existing=RAW/r['path']
    if existing.exists():
        assert not dst.exists()
        verify_file(existing,r)
        existing.replace(dst)
    if dst.exists():
        verify_file(dst,r)
        return
    a=r['offset']
    b=min(a+4096+r['payload'],RELEASE['size'])-1
    urls=[RELEASE['links']['self'],RELEASE['links']['self'].replace('/api/records/','/records/').removesuffix('/content')]
    for i in range(8):
        try:
            with requests.get(urls[i%2],headers={'Range':f'bytes={a}-{b}','Accept-Encoding':'identity'},
                     stream=True,timeout=(25,180))as q:
                if q.status_code==429:
                    time.sleep(int(q.headers.get('Retry-After','120')));continue
                q.raise_for_status()
                if q.status_code!=206 or q.headers.get('Content-Range')!=f'bytes {a}-{b}/{RELEASE["size"]}':
                    raise ValueError('Archive range')
                block=q.content
                if len(block)!=b-a+1:raise IOError('Short member range')
            sig,ver,flags,method,ti,da,crc,cl,ul,n,m=struct.unpack_from('<4s5H3I2H',block)
            assert sig==b'PK\x03\x04'and not flags&1 and method==r['method']
            assert block[30:30+n].decode('ascii')==r['path']
            if not (flags&8):
                assert crc==r['crc'] and cl in (r['payload'],0xffffffff)and ul in (r['raw'],0xffffffff)
            o=30+n+m
            assert o+r['payload']<=len(block)
            d=zlib.decompressobj(-15)
            data=d.decompress(memoryview(block)[o:o+r['payload']],r['raw']+1)
            assert d.eof and not d.unused_data and len(data)==r['raw']
            if zlib.crc32(data)!=r['crc']:raise IOError('CRC')
            tmp=dst.with_suffix('.partial')
            tmp.write_bytes(data)
            tmp.replace(dst);return
        except (OSError,requests.RequestException,ValueError,zlib.error):
            if i==7:raise
            time.sleep(min(60,2**(i+1)))
    raise IOError('Repeated throttling, resume later')


def raw_signal(f):
    """Read original 64-bit samples and actual channel gains from GDF 1.25."""
    import mne
    raw=f.read_bytes()
    assert raw[:8]==b'GDF 1.25'
    n,num,fs,d=struct.unpack_from('<qIII',raw,236)
    head=int.from_bytes(raw[184:192],'little')
    assert num==1 and fs==FS and head==256*(d+1)
    def header(i,t):
        return np.frombuffer(raw,offset=256+i*d,dtype=t,count=d)
    assert np.all(header(216,'<i4')==1)and np.all(header(220,'<i4')==17)
    names=[s.strip(b'\0 ').decode('latin-1').upper()for s in header(0,'S16')]
    picks=[names.index(q)for q in CHANNELS]
    assert len(set(picks))==14
    units=[s.strip(b'\0 ').decode('latin-1').lower()for s in header(96,'S8')]
    assert all(units[j]in ('uv','µv')for j in picks)
    v0=header(104,'<f8');v1=header(112,'<f8');u0=header(120,'<i8');u1=header(128,'<i8')
    assert np.all(u1[picks]>u0[picks])and np.all(v1[picks]>v0[picks])
    slopes=(v1[picks]-v0[picks])/(u1[picks]-u0[picks])
    intercept=v0[picks]-slopes*u0[picks]
    samples=np.frombuffer(raw,offset=head,dtype='<f8',count=n*d).reshape(n,d)
    x=samples.T[picks]*slopes[:,None]+intercept[:,None]
    end=head+n*d*8
    assert raw[end]==1
    k=int.from_bytes(raw[end+4:end+8],'little')
    assert len(raw)==end+8+6*k
    t=np.frombuffer(raw,offset=end+8,dtype='<u4',count=k).astype(int)-1
    y=np.frombuffer(raw,offset=end+8+k*4,dtype='<u2',count=k).astype(int)
    with mne.io.read_raw_gdf(f,verbose='ERROR') as m:
        assert [c.upper()for c in m.ch_names]==names and m.n_times==n and m.info['sfreq']==FS
        signal=m.get_data(picks=picks)*1.e6
        diff=float(np.max(abs(x-signal)))
        np.testing.assert_allclose(x,signal,rtol=1.e-10,atol=1.e-7)
        ev=np.rint(m.annotations.onset*FS).astype(int)
        ei=np.array(m.annotations.description,int)
        assert sorted(zip(ev,ei))==sorted(zip(t,y))
    info=dict(fs=FS,samples=n,channels=d,markers=k,
        raw_block=hashlib.sha256(memoryview(raw)[head:end]).hexdigest(),
        copied_values=x.size,reader_error=diff,min_scale=slopes.min(),max_scale=slopes.max())
    return x,t,y,info


def parse(p):
    label=f'D{p:02d}';rows=[r for r in manifest().values()if r['person']==p]
    keep=[];prior={};reviews=[]
    with ZipFile(legacy(1709+(p-1)//10))as z:
        with np.load(BytesIO(z.read('cache/Dreyer/'+label+'.npz')))as a:
            assert np.array_equal(a['channels'],CHANNELS)
            assert a['valid_views'][:,0].all()
            old={k:a[k]for k in ['hand','source_sample','run','subcohort']}
            legacy_c=a['cov'][:,0].astype(float)
    checks={Path(d['key']).name:d for d in json.loads((ROOT/'catalog/dreyer_members.json').read_text())}
    for r in rows:
        f=RAW/r['dest']
        identity=verify_file(f,r)
        if f.name in checks:assert identity==checks[f.name]['sha256']
        x,t,z,detail=raw_signal(f)
        one=dict(**detail,stage=r['stage'],person=p,member=f.name,sha=identity,bytes=r['raw'],crc=r['crc'])
        assert set(old['subcohort'])=={r['stage']}
        if 'baseline'in f.name:
            field='rest'if '_OE_'in f.name else 'closed'
            # Some manual markers are sent twice (A16). Take only the interval
            # covered by both pairs, independent of the signal and task labels.
            starts=t[z==32775];stops=t[z==32776]
            assert len(starts)>0 and np.ptp(starts)<=FS
            # A30 ends before the stop mark. Trust the recorded start only,
            # require the full 21 s and log the file bound as right-censoring.
            assert len(stops)==0 or np.ptp(stops)<=FS
            start=starts.max();stop=stops.min() if len(stops) else x.shape[1]
            one.update(start_count=len(starts),stop_count=len(stops),
                start_spread=np.ptp(starts),stop_spread=np.ptp(stops) if len(stops) else np.nan)
            assert 0<=start<stop<=x.shape[1] and stop-start>=21*FS and field not in prior
            prior[field]=baseline(x[:,start:stop],FS)
            one.update(run=-1 if field=='rest'else -2,baseline_start=int(start),baseline_end=int(stop))
        else:
            rid=int(re.search(r'_R([1-6])_',f.name)[1])
            hit=(z==769)|(z==770)
            idx=t[hit];y=(z[hit]-769).astype(np.int8)
            assert idx[0]>3*FS and idx[-1]+FS<=x.shape[1]and np.all(np.diff(idx)>FS*4)
            prev=old['run']==rid
            np.testing.assert_array_equal(old['hand'][prev],y)
            np.testing.assert_array_equal(old['source_sample'][prev],idx)
            start=t[z==768];fb=t[z==781];stop=t[z==800]
            if (p,rid)==(40,3):
                # TrialStart at 180224 but the file ends before the next cue.
                assert len(start)==33 and len(idx)==32 and start[-1]>stop[-1]
                assert start[-1]+3*FS>x.shape[1]
                one.update(unpaired_trial_start=int(start[-1]))
                start=start[:-1]
            assert len(start)==len(fb)==len(stop)==len(idx)
            assert np.all(abs(idx-start-3*FS)<=2) and np.all(stop>fb) and np.min(fb-idx)>=FS
            clean,fs=signals(x,FS)
            q=idx[:,None]+np.arange(fs)
            pre=covs(clean[:,q-fs].transpose(1,0,2))
            query=covs(clean[:,q].transpose(1,0,2))
            legacy_epoch=x[:,idx[:,None]+np.arange(-3*FS,FS)].transpose(1,0,2)
            v,_=signals(legacy_epoch,FS)
            new=covs(v[:,:,-FS:])
            target=Q@legacy_c[prev]@Q.T
            norm=lambda b:np.linalg.norm(b,axis=(1,2))
            error=norm(new-target)/norm(target)
            sim=(new*target).sum((1,2))/(norm(new)*norm(target))
            # These are different physical exports. Report errors rather than filtering trials.
            remove=(p,rid)==(13,6)
            one.update(run=rid,min_feedback_samples=int((fb-idx).min()),max_feedback_samples=int((fb-idx).max()),
                events=len(idx),omit=int(remove),max_rel=error.max(),median_rel=np.median(error),
                min_cosine=sim.min(),max_continuous=norm(query-new).max())
            if not remove:keep.append((rid,y,pre,query))
        reviews.append(one)
    assert len(prior)==2 and len(keep) in [4,5,6]
    keep.sort(key=lambda a:a[0])
    y=np.concatenate([a[1]for a in keep])
    runs=np.concatenate([np.full(len(a[1]),a[0])for a in keep])
    assert len(y)==sum(old['run']!=6)if p==13 else len(y)==len(old['run'])
    s=dict(dataset='Dreyer',visit=1,phase='MI',subcohort=rows[0]['stage'],fs=512,run_count=len(keep),
        baseline_count=len(prior),legacy_events=len(old['hand']))
    LOG.mkdir(exist_ok=True)
    pd.DataFrame(reviews).to_csv(LOG/(label+'.csv'),index=False)
    store(f'dreyer-{p:02d}',s,y,task=np.concatenate([a[3]for a in keep]),pre=np.concatenate([a[2]for a in keep]),
          run=runs,ordinal=np.arange(1,len(y)+1),**prior)
    print(label,'checked',len(y),'events',len(reviews),'members',flush=True)


def batch(lo,hi):
    rows=[r for r in manifest().values()if lo<=r['person']<=hi]
    with ThreadPoolExecutor(4)as pool:list(pool.map(extract,rows))
    print('raw',lo,hi,len(rows),flush=True)
    with ProcessPoolExecutor(2)as pool:list(pool.map(parse,range(lo,hi+1)))


def seal():
    t,u=crosscheck('dreyer',87)
    z=pd.concat([pd.read_csv(f)for f in sorted(LOG.glob('D*.csv'))],ignore_index=True)
    assert len(z)==z.member.nunique()==694 and z.bytes.sum()==34160690708
    a=z[z.run>0]
    valid=a[a.omit==0]
    assert len(a)==520 and len(valid)==519 and u['imagery']==20752
    repeats=z[z.raw_block.duplicated(keep=False)]
    assert set(repeats.member)=={'A13_R6_onlineT.gdf','A14_R3_onlineT.gdf'}
    b=z[z.run<0]
    assert len(b)==174
    s=dict(**u,all_gdf=len(z),bytes=z.bytes.sum(),two_reader_values=z.copied_values.sum(),reader_error=z.reader_error.max(),
          max_reader_lag=0,original_tasks=len(a),included_runs=len(valid),baselines=len(b),
          missing_stop=int((b.stop_count==0).sum()),
          repeated_markers=int(((b.start_count>1)|(b.stop_count>1)).sum()),
          shortest_baseline=(b.baseline_end-b.baseline_start).min(),earliest_feedback=valid.min_feedback_samples.min(),
          max_relative_cov=valid.max_rel.max(),median_run_cov=valid.median_rel.median(),min_cosine=valid.min_cosine.min(),
          original_events=int(a.events.sum()),excluded_events=int(a.events.sum()-valid.events.sum()))
    tab(581,'source',[s])
    print(s)
    tab(581,'stages',[dict(source=k,raw=len(g),events=g.events.sum(),people=g.person.nunique(),
         min_cosine=g.min_cosine.min(),median_run_cov=g.median_rel.median())for k,g in valid.groupby('stage')])


if __name__=='__main__':
    if sys.argv[1]=='seal':seal()
    else:batch(*map(int,sys.argv[1:]))
