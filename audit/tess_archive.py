"""S608. Extract hash-pinned GDF or logged events by whole ZIP members."""
import zlib,hashlib
from quiet_zen import ZLIST,M,directory,chunk,struct,ThreadPoolExecutor,batch,Path,json
from first_order import BASE
from functools import lru_cache

RAW=BASE/'s608raw'
@lru_cache(None)
def listing(d):
    return directory(ZLIST[d-1])


def path(d,j):
    ext=Path(listing(d)[j].filename).suffix
    assert ext in ('.gdf','.txt','.log')
    return RAW/f'd{d}'/f'm{j:04d}{ext}'


def check(d,j):
    p=path(d,j);entry=listing(d)[j]
    if p.stat().st_size!=entry.file_size:raise ValueError('incorrect length')
    sha=hashlib.sha256();crc=0
    with p.open('rb') as f:
        while a:=f.read(1024*1024):
            crc=zlib.crc32(a,crc);sha.update(a)
    if crc!=entry.CRC:raise ValueError('CRC')
    return sha.hexdigest()


def extract(d,j):
    target=path(d,j)
    if target.exists():return check(d,j)
    target.parent.mkdir(exist_ok=True,parents=True)
    f=ZLIST[d-1];v=listing(d)[j]
    start=v.header_offset
    end=min(f['size'],start+512+v.compress_size)
    temp=target.with_suffix('.part')
    step=16*2**20
    with temp.open('wb')as out:
        for t in range(start,end,step):
            z=chunk(f,t,min(end,t+step),180)
            if t==start:
                sig,ver,flag,method,tm,date,crc,size,usize,n,m=struct.unpack_from('<4s5H3I2H',z)
                a=30+n+m
                assert a<=512 and sig==b'PK\x03\x04' and flag==v.flag_bits and not flag&1
                assert method==v.compress_type==8 and z[30:30+n].decode()==v.filename
                assert flag&8 or (crc,size,usize)==(v.CRC,v.compress_size,v.file_size)
                dec=zlib.decompressobj(-15);todo=v.compress_size
                z=z[a:]
            part=z[:todo];todo-=len(part)
            out.write(dec.decompress(part))
        out.write(dec.flush())
        assert todo==0 and dec.eof and not dec.unused_data and out.tell()==v.file_size
    temp.replace(target)
    return check(d,j)


def pilot():
    jobs=[(3,j)for j in [54,57,56,53]]
    with ThreadPoolExecutor(3)as ex:
        futures=[ex.submit(extract,*v)for v in jobs]
        batch([('pnas_supp.zip','https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12184508/supplementaryFiles?includeInlineImage=false')])
        for arg,t in zip(jobs,futures):print(*arg,t.result()[:12],flush=True)

if __name__=='__main__':pilot()
