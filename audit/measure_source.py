"""Public two-view and repeated-stimulus data. Read source archive to volatile staging."""
from pathlib import Path
import os,sys,re,hashlib,requests,json,struct,time,zipfile,zlib,io
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
BASE=Path(os.environ.get('SHM','/dev/shm/r10tmp'))
SOURCE=BASE/'research/s306source'
ROOT=Path(__file__).resolve().parents[1]
STANDARD={'images32':range(15,19),'angles32':range(43,47),'images2800':range(29,36)}
def contents():
    trial={}
    f=json.loads((SOURCE/'mouse.json').read_bytes())
    for group,ids in STANDARD.items():
        for j,i in enumerate(ids):
            a=f['files'][i]
            assert a['computed_md5']==a['supplied_md5']
            trial[group,j]=dict(group=group,number=j,index=i,title=a['name'],url=a['download_url'],
                 bytes=int(a['size']),md5=a['computed_md5'],doi=f['doi'],license=f['license']['name'])
    items=json.loads((SOURCE/'files.json').read_bytes())['data']
    v=[z for z in items if re.fullmatch(r'sub-[0-9][0-9]\.zip',z['attributes']['name'])]
    assert len(v)==10
    for j,x in enumerate(sorted(v,key=lambda a:a['attributes']['name'])):
        a=x['attributes']
        assert int(a['name'][4:6])==j+1
        trial['things',j]=dict(group='things',number=j,index=j,title=a['name'],url=x['links']['download'],
              bytes=int(a['size']),sha256=a['extra']['hashes']['sha256'],md5=a['extra']['hashes']['md5'])
    return trial

def chunk(item,start,end):
    url=item['url']
    for a in range(6):
        try:
            r=requests.get(url,headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'},timeout=90,stream=True)
            with r:
                if r.status_code!=206 or r.headers.get('Content-Range')!=f"bytes {start}-{end}/{item['bytes']}":
                    raise ValueError(('range',r.status_code,start,end,r.headers.get('Content-Range')))
                x=r.content
                if len(x)!=end-start+1:raise ValueError(('size',len(x)))
                return x
        except Exception as e:
            if a==5:raise
            time.sleep(1.6**a)
def central(item):
    size=item['bytes'];base=size-65536
    end=chunk(item,base,size-1)
    p=end.rfind(b'PK\x05\x06')
    assert p>=0
    magic,disk0,disk1,n,n0,sz,offset,comment=struct.unpack('<4s4H2IH',end[p:p+22])
    assert n==n0 and disk0==disk1==0 and p+22+comment==len(end)
    assert offset>=base and offset+sz==base+p
    with zipfile.ZipFile(io.BytesIO(end[offset-base:]))as z:
        rows=[]
        for a in z.infolist():
            rows.append(dict(name=a.filename,offset=a.header_offset+offset,bytes=a.file_size,
                       compressed=a.compress_size,crc32=f'{a.CRC:08x}',method=a.compress_type,flags=a.flag_bits))
    assert len(rows)==n
    return rows

def scan():
    tab=contents();all_members=[]
    def job(q):
        key,item=q;g,j=key
        if g!='things':return
        path=SOURCE/f'central-{j:02}.json'
        if not path.exists():path.write_text(json.dumps(central(item),indent=1))
        info=json.loads(path.read_text())
        for r in info:all_members.append(dict(subject=j,**r))
    with ThreadPoolExecutor(3)as ex:list(ex.map(job,tab.items()))
    v=pd.DataFrame(all_members).sort_values(['subject','offset'])
    v.to_csv(SOURCE/'members.csv',index=False)
    print(v[v.subject==0].to_string(index=False)[:1100])
    print(v.groupby('subject')['bytes'].sum())
    print('full source sizes',pd.DataFrame(tab.values()).groupby('group').bytes.sum().to_dict())

def stored(group,j):
    item=contents()[group,j].copy()
    dst=BASE/f'measure-{group}-{j:02}';dst.mkdir(exist_ok=True,parents=True)
    p=dst/'observation.mat'
    if group=='things':
        info=json.loads((SOURCE/f'central-{j:02}.json').read_text())
        a,=[r for r in info if r['name'].split('/')[-1]=='preprocessed_eeg_test.npy' and not r['name'].startswith('__MACOSX')]
        pos=a['offset'];hdr=chunk(item,pos,pos+511)
        assert hdr[:4]==b'PK\x03\x04'
        name,extra=struct.unpack('<HH',hdr[26:30])
        assert hdr[30:30+name].decode()==a['name']
        start=pos+30+name+extra
        length=a['compressed']
        item.update(member=a,start=start,length=length,access='Zip member by range. CRC32 and byte length checked against original central directory. No whole-container digest check.')
        p=dst/'test.npy'
    else:
        start=0;length=item['bytes']
        item.update(access='Complete original. Size and provider MD5 verified.')
    if not p.exists():
        import shutil
        free=shutil.disk_usage(BASE).free
        need=(a['bytes']if group=='things'else length)
        if free<need+340000000:raise OSError('insufficient volatile space')
        step=16*1024**2
        decode=zlib.decompressobj(-15)if group=='things'and a['method']==8 else None
        if group=='things':assert a['method']in (0,8)
        with (dst/'partial').open('wb')as stream:
            for low in range(start,start+length,step):
                z=chunk(item,low,min(low+step,start+length)-1)
                stream.write(decode.decompress(z)if decode is not None else z)
            if decode is not None:
                stream.write(decode.flush());assert decode.eof
        (dst/'partial').rename(p)
    sha=hashlib.sha256();md=hashlib.md5();c=0
    with p.open('rb')as f:
        first=f.read(12);f.seek(0)
        while z:=f.read(4*1024**2):sha.update(z);md.update(z);c=zlib.crc32(z,c)
    if group=='things':
        assert p.stat().st_size==a['bytes'] and f'{c:08x}'==a['crc32']and first.startswith(b'\x93NUMPY')
    else:
        assert md.hexdigest()==item['md5']and p.stat().st_size==item['bytes'] and first.startswith(b'MATLAB')
    item.update(extracted_size=p.stat().st_size,observed_sha256=sha.hexdigest())
    (dst/'source.json').write_text(json.dumps(item,indent=1)+'\n')
    print(group,j,p.stat().st_size,first[:8],flush=True)
    return p
if __name__=='__main__':
    if sys.argv[1]=='scan':scan()
    else:stored(sys.argv[1],int(sys.argv[2]))
