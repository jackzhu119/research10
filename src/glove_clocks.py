"""Lossless clock audit of MOVING glove JSON. No spatial or outcome registration."""
import sys,re,hashlib
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from collections import Counter
import numpy as np,pandas as pd
import libarchive,orjson,pyedflib
from grip_native import ROOT

def frames(blocks,meta):
    """Parse pretty-printed top-level arrays with an observed newline separator."""
    h=hashlib.sha256()
    remain=b'';count=0
    for data in blocks:
        h.update(data)
        if count==0:
            if not data.startswith(b'[{'):raise IOError('format')
            remain=b'';data=data[1:]
        count+=len(data) if count else len(data)+1
        parts=(remain+data).split(b'\n},\n{')
        remain=parts.pop()
        if parts:
            remain=b'{'+remain
            for i,z in enumerate(parts):
                yield orjson.loads((b'{' if i else b'')+z+b'\n}')
        if len(remain)>2**23:raise IOError('check delimiter')
    if not remain.rstrip().endswith(b']'):raise IOError('incomplete')
    yield orjson.loads(remain.rstrip()[:-1])
    meta.update(sha256=h.hexdigest(),bytes=count)

def metadata(base,pid):
    f=next((base/'ms/Moving-Original').rglob('*Subj_%02d_*.edf'%pid))
    with pyedflib.EdfReader(str(f))as r:
        d=r.getStartdatetime()
        start=d.replace(tzinfo=ZoneInfo('Europe/Rome')).timestamp()
        a,_,c=r.readAnnotations()
    return start,a,np.array([int(k.removeprefix('Trigger#'))for k in c])

def coords(a,n='xyz'):
    return [a[k]for k in n]

def parse(blocks,meta,ref):
    c=[];v=[];types=Counter()
    keys={'_id','DeviceID','Id','Timestamp','CurrentFramesPerSecond','Hands'}
    for j in frames(blocks,meta):
        if set(j)!=keys:raise ValueError('Additional event or atypical fields',set(j)-keys,keys-set(j))
        oid=j['_id']['$oid']
        if not re.fullmatch('[a-fA-F0-9]{24}',oid):raise ValueError('ObjectId')
        ts=j['Timestamp'];ts=int(ts['$numberLong']if isinstance(ts,dict)else ts)
        hands=j['Hands'];rh=[h for h in hands if not h['IsLeft']]
        valid=len(rh)==1 and len(rh[0]['Fingers'])==5
        types[(len(hands),len(rh),valid)]+=1
        when=int(oid[:8],16)-ref
        c.append([ts,when,j['Id'],j['DeviceID'],len(hands),len(rh),int(valid),rh[0]['Id']if valid else -1])
        if not valid:
            v.append([np.nan]*40);continue
        h=rh[0]
        f=sorted(h['Fingers'],key=lambda t:t['Type'])
        assert [a['Type']for a in f]==list(range(5))
        values=[h[k]for k in ('GrabStrength','PinchStrength','PinchDistance','PalmWidth','Confidence','TimeVisible')]
        for k in ['WristPosition','PalmPosition','PalmNormal','Direction','PalmVelocity']:values+=coords(h[k])
        values+=coords(h['Rotation'],'xyzw')
        for a in f:values+=coords(a['TipPosition'])
        assert len(values)==40
        v.append(values)
    meta['formats']=str(dict(types))
    return np.asarray(c,dtype=np.float64),np.asarray(v,dtype=np.float64)

def diagnostics(base,person,axis,c):
    t,oid,k,d,n,r,ok,h=c.T
    start,a,codes=metadata(base,person)
    assert len(set(d))==1 and np.all(t==t.astype(np.int64))
    dt=np.diff(t)*1.e-6
    u=t*1.e-6
    drift=oid-(u-u[0])
    # Offsets that map device time to its observed whole database second.
    lo,hi=drift.max(),drift.min()+1
    gap=max(0.,lo-hi)
    off=(lo+hi)*.5
    q=np.quantile(drift,[.001,.5,.999])
    return dict(person=person,view=axis,device=int(d[0]),frames=len(c),complete_right=int(ok.sum()),
            no_hands=int((n==0).sum()),left_only=int(((n>0)&(r==0)).sum()),multiple=int((n>1).sum()),
            decreases=int((dt<0).sum()),duplicates=int(len(t)-len(set(t))),duplicate_id=int(len(k)-len(set(k))),
            database_decreases=int((np.diff(oid)<0).sum()),dt_median=np.median(dt),max_gap=np.max(dt),
            duration=u[-1]-u[0],database_sec=oid[-1]-oid[0],oid_start=oid[0],oid_end=oid[-1],
            offset_lo=lo,offset_hi=hi,clock_gap=gap,clock_q001=q[0],clock_q50=q[1],clock_q999=q[2],
            first_code=a[0]-off,last_code=a[-1]-off,after_last=(u[-1]-u[0])+off-a[-1],
            trigger_count=len(a))

def main(base):
    d=base/'s266';d.mkdir(exist_ok=True)
    path=base/'ms/Moving-Glove/virtual_glove.rar'
    with path.open('rb')as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!='0c5567dc1f3bce018622a31fbd4c47f1d21c2fe9326e536f2430aa1199df330a':raise IOError
    rows=[];files=[]
    with libarchive.file_reader(str(path))as R:
        for item in R:
            if item.isdir:continue
            a=re.fullmatch(r'virtual_glove/Subj_(\d+)_bci_32_gesture\.(Horizontal|Vertical)Leap_undefined.json',item.pathname)
            if not a or not item.isfile:raise IOError('unknown item')
            pid=int(a[1]);axis=a[2][0]
            target=d/f'g{pid:02}{axis}.npz'
            info={'person':pid,'view':axis}
            ref=metadata(base,pid)[0]
            if target.exists():
                saved=np.load(target)
                c=saved['clock'];info.update(orjson.loads(str(saved['meta'])))
            else:
                c,v=parse(item.get_blocks(block_size=2**20),info,ref)
                assert np.isfinite(v[c[:,6]==1]).all()
                temp=d/(target.name+'.tmp')
                with temp.open('wb')as f:np.savez_compressed(f,clock=c,pose=v,meta=orjson.dumps(info).decode())
                temp.replace(target)
            if info['bytes']!=item.size:raise IOError('short member')
            rows.append(diagnostics(base,pid,axis,c));files.append(info)
    t=pd.DataFrame(rows)
    assert len(rows)==20 and t[['person','view']].drop_duplicates().shape[0]==20
    pd.DataFrame(files).to_csv(d/'members.csv',index=False);t.to_csv(d/'clock.csv',index=False)
    print(t.drop(columns=['device','clock_q001','clock_q50','clock_q999']).round(5).to_string(index=False))
if __name__=='__main__':main(Path(sys.argv[1]))
