"""WBCIC-SHU version 5. Figshare ZIP64 with independent member checks.
Range buffers exist only while validating an original object. Study-specific
records are retained in private storage, not in the code repository.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter,deque
import binascii,struct,zlib,hashlib,zipfile,io,sys,re,time,json
import requests
import numpy as np,pandas as pd
from first_order import BASE,ROOT,tab
from figshare_rsvp import Partial,read_part
from won_release import check,decode,bounds
from rotation_decomposition import save

META=BASE/'s632check'
EV=BASE/'s633events'
PILOT=BASE/'s633pilot'
RAW=BASE/'s633raw'
TS=BASE/'s633records'
SHA='dd33bde73eca24db6deeb9500ba209e554fc231ee641be494ff0dc6e43d72165'
DIRSHA='3f8a41c3bcdd120158d28961d37b9f05fd21e284c68cc4775c08ec8ca27923f1'
URL='https://api.figshare.com/v2/articles/22671172/versions/5'
SOURCE=dict(id=51001884,size=65630556299,computed_md5='e5384a58ac51b0d0c78a28a500185479',
            download_url='https://ndownloader.figshare.com/files/51001884')
SITES='FC1 FC2 C3 CZ C4 CP1 CP2'.split()


def sha(f):
    with Path(f).open('rb')as fp:return hashlib.file_digest(fp,'sha256').hexdigest()


def restore_directory():
    META.mkdir(exist_ok=True)
    a=requests.get(URL,timeout=35)
    a.raise_for_status()
    (META/'articleV5.json').write_bytes(a.content)
    s=a.json()['files'][0]
    assert all(s[k]==v for k,v in SOURCE.items())
    z=Partial(s);v=[]
    assert hashlib.sha256(z.tail).hexdigest()==DIRSHA
    (META/'directory.zipend').write_bytes(z.tail)
    with zipfile.ZipFile(z)as w:
        for j in w.infolist():
            v.append(dict(path=j.filename,offset=int(j.header_offset),raw=j.file_size,packed=j.compress_size,
                          method=j.compress_type,crc=j.CRC))
            name=j.filename.split('/')
            if len(name)==2 and 0<j.file_size<250000 and 'participant'not in name[1]:
                if not re.fullmatch('[A-Za-z0-9_./-]+',name[1])or'..'in name[1]:raise ValueError('name')
                (META/name[1]).write_bytes(w.read(j))
    a=json.dumps(v).encode()
    assert hashlib.sha256(a).hexdigest()==SHA
    (META/'manifest.json').write_bytes(a)


def table():
    s=json.loads((META/'articleV5.json').read_text())['files'][0]
    assert all(s[k]==v for k,v in SOURCE.items())
    assert sha(META/'manifest.json')==SHA and sha(META/'directory.zipend')==DIRSHA
    a=json.loads((META/'manifest.json').read_text());tasks=[]
    for z in a:
        p=z['path']
        if not(p.endswith('.bdf')and'/sourcedata/'in p):continue
        m=re.fullmatch(r'WBCIC_SHU Motor Imagery dataset/sourcedata/([23])C dataset/sub-(\d{3})/(?:sub-\2_)?ses-?(\d\d)(?:/eeg|_task-motorimagery_eeg)/(evt|data).bdf',p)
        if not m:raise ValueError('unrecognized member '+p)
        g,i,v,kind=m.groups()
        tasks.append(dict(panel=int(g),i=int(i),visit=int(v),kind=kind,**z))
    frame=pd.DataFrame(tasks)
    assert frame.offset.is_unique and len(frame)==372 and frame.method.eq(8).all()
    assert frame.groupby(['panel','i','visit']).kind.nunique().eq(2).all()
    assert frame.groupby(['panel','i']).visit.nunique().eq(3).all()
    return frame


def filekey(a):
    return f"C{a['panel']}-{a['i']:03d}-{a['visit']}"


def metadata():
    q=table()
    q.to_csv(ROOT/'catalog'/'shu_original.csv',index=False)
    return q


def packet(r):
    start,stop=bounds(r)
    v=read_part(SOURCE,start,stop)
    return decode(r,v)


def reliable_part(source,start,stop):
    """Keep the inflater alive during a transient upstream outage.
    Back off on unavailable ranges. Never accept a partial or mismatched slice.
    """
    if not 0<=start<stop<=source['size']:raise ValueError('range bounds')
    for count in range(32):
        url=source['download_url']
        if count%2:url=url.replace('ndownloader.figshare.com','figshare.com/ndownloader')
        delay=min(12*(2**count),110)
        try:
            headers={'Range':f'bytes={start}-{stop-1}','Accept-Encoding':'identity'}
            with requests.get(url,headers=headers,stream=True,timeout=(14,95))as r:
                if r.status_code==206:
                    if r.headers.get('Content-Range')!=f"bytes {start}-{stop-1}/{source['size']}":
                        raise ValueError('range identity')
                    b=r.content
                    if len(b)==stop-start:return b
                elif r.status_code not in (408,425,429,500,502,503,504):
                    raise ValueError(f'range response {r.status_code}')
                if r.status_code==429 and r.headers.get('Retry-After','').isdigit():
                    delay=max(delay,int(r.headers['Retry-After']))
        except requests.RequestException:
            pass
        if count!=31:time.sleep(delay)
    raise IOError('Timeout acquiring Figshare byte range')


def large(r,width=4,chunk=8*1024**2):
    """Decode bounded slices in order; the full object is CRC'd, not saved."""
    a=r['offset']
    z=reliable_part(SOURCE,a,a+4096)
    if z[:4]!=b'PK\x03\x04':raise ValueError('local header')
    h,k=struct.unpack_from('<HH',z,26)
    assert z[30:30+h]==r['path'].encode()and struct.unpack_from('<H',z,8)[0]==r['method']==8
    first=a+30+h+k
    last=first+r['packed']
    ranges=iter((u,min(last,u+chunk))for u in range(first,last,chunk))
    with ThreadPoolExecutor(width)as pool:
        active=deque()
        def send():
            v=next(ranges,None)
            if v:active.append(pool.submit(reliable_part,SOURCE,*v))
        for _ in range(width):send()
        while active:
            value=active.popleft().result()
            send()
            yield value


def chunks(r,width=4):
    dec=zlib.decompressobj(-15);raw=packed=crc=0
    for item in large(r,width):
        packed+=len(item)
        x=dec.decompress(item)
        raw+=len(x);crc=binascii.crc32(x,crc)
        yield x
    x=dec.flush()
    if x:
        raw+=len(x);crc=binascii.crc32(x,crc)
        yield x
    if not dec.eof or dec.unused_data or packed!=r['packed']or raw!=r['raw']or crc!=r['crc']:
        raise IOError('original member failed verification')


def markers(b):
    """Read native Neuracle TAL records, milliseconds, with a second block decoder."""
    n=int(b[236:244]);length=int(b[184:192])
    assert b[:8]==b'\xffBIOSEMI'and b[192:197]==b'BDF+C'and int(b[252:256])==2 and length==768
    assert len(b)==length+303*n and b[272:288].startswith(b'BDF Annotations')
    expr=rb'([+-][0-9.]+)(?:\x15[^\x14]+)?\x14([^\x00\x14]+)\x14'
    q=re.findall(expr,b[length:])
    t=np.array([float(t)*1000 for t,v in q])
    np.testing.assert_allclose(t,np.rint(t),atol=1.e-6,rtol=0)
    y=np.array([int(v)for t,v in q])
    other=[]
    for j in range(n):
        record=b[length+303*j+3:length+303*(j+1)]
        for a in record.split(b'\0'):
            if not a:continue
            stamp,rest=a.split(b'\x14',1)
            if rest==b'\x14':continue
            assert rest.endswith(b'\x14')
            other.append((int(round(1000*float(stamp.split(b'\x15')[0]))),int(rest[:-1])))
    np.testing.assert_array_equal(np.stack([np.rint(t),y],axis=1),other)
    return np.rint(t).astype('i8'),y


def event_file(r):
    k=filekey(r);p=EV/(k+'.bdf')
    if not p.exists():
        b=packet(r)
        p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes(b)
    x=p.read_bytes()
    tag=check(r,x)
    t,y=markers(x)
    a=t[np.isin(y,[1,2,3])]
    d=np.diff(a)
    uid=np.bincount(y,minlength=10)
    return dict(key=k,sha=tag,ordered=bool((np.diff(t)>0).all()),n=len(a),
                counts=' '.join(f'{i}:{v}'for i,v in enumerate(uid)if v),
                start=int(t[0]),first=int(a[0]),open_len=int(t[1]-t[0]),closed_len=int(a[0]-t[1]),
                left=uid[1],right=uid[2],foot=uid[3],lead=' '.join(map(str,y[:2])),
                pilot=int(r['i']==1),panel=r['panel'],visit=r['visit'],longer=int((d>9000).sum()),
                min_period=int(d.min()),max_period=int(d.max()))


def audit():
    q=metadata()
    a=q[q.kind=='evt'].to_dict(orient='records')
    with ThreadPoolExecutor(5)as pool:
        arr=[]
        for i,r in enumerate(pool.map(event_file,a)):
            arr.append(r)
            if i%30==0:print('checked',i+1,flush=True)
    s=pd.DataFrame(arr);s.to_csv(EV/'markers.csv',index=False)
    summary=s.groupby(['panel','pilot','lead','counts','ordered']).agg(n=('key','size'),
        first_min=('first','min'),shortest_open=('open_len','min'),shortest_closed=('closed_len','min'),
        shortest_period=('min_period','min'),long_min=('longer','min'),long_max=('longer','max')).reset_index()
    print(summary.to_string(index=False))
    tab(633,'markers',summary)


def pilots():
    PILOT.mkdir(exist_ok=True)
    q=metadata()
    for panel in [2,3]:
        def get(r,name):
            f=PILOT/name
            if not f.is_file():
                with f.with_suffix('.pending').open('wb')as out:
                    for item in chunks(r):out.write(item)
                f.with_suffix('.pending').replace(f)
            assert f.stat().st_size==r['raw']
            print(panel,name,f.stat().st_size,sha(f)[:16],flush=True)
        r=q[(q.kind=='data')&(q.panel==panel)&(q.i==1)&(q.visit==1)].iloc[0].to_dict()
        e=q[(q.kind=='evt')&(q.panel==panel)&(q.i==1)&(q.visit==1)].iloc[0].to_dict()
        t,y=markers((META/(str(panel)+'C.evt.bdf')).read_bytes())
        event_file(e)
        assert (META/(str(panel)+'C.evt.bdf')).read_bytes()==(EV/(filekey(e)+'.bdf')).read_bytes()
        z=[r for r in json.loads((META/'manifest.json').read_text())if
           f"/derivatives/{panel}C "in r['path']and r['path'].endswith('sub-001_ses-01_task-motorimagery_eeg.mat')]
        assert len(z)==1
        get(z[0],f'c{panel}.mat')
        # Pilot only, temporarily keep the full raw record for independent decode.
        get(r,f'c{panel}.bdf')


if __name__=='__main__':
    for mode in sys.argv[1:]:{'meta':restore_directory,'pilots':pilots,'event':audit}[mode]()
