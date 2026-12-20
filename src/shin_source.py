"""Shin et al., 10.6084/m9.figshare.20383716.v1. Read public BCI2000 streams, no code execution."""
from pathlib import Path
import hashlib,json,re,sys,zipfile
from dataclasses import dataclass
import numpy as np
import pandas as pd
from public_files import ROOT,download

@dataclass
class Record:
    params:dict
    signal:np.ndarray
    begin:np.ndarray
    end:np.ndarray
    command:np.ndarray
    edge:np.ndarray
    positions:list
    def velocity(self):
        return [np.diff(np.r_[2047.5,z]) for z in self.positions]

def definitions(header):
    rows=header.splitlines()
    def field(key):
        return re.search(r'\b'+key+r'=\s*(\S+)',rows[0])[1]
    assert field('BCI2000V')=='1.1' and field('DataFormat')=='float32' and int(field('SourceCh'))==16
    width=int(field('StatevectorLen'))
    fields={};params={}
    for row in rows[1:]:
        if row.startswith('[') or not row.strip():continue
        if '=' in row:
            key,val=row.split('=',1);k=key.split()[-1]
            params[k]=val.split('//')[0].split()
        else:
            k,bits,_,i,j=row.split()
            fields[k]=tuple(map(int,[bits,i,j]))
    assert params['SamplingRate'][0]=='250Hz' and int(params['SampleBlockSize'][0])==32
    return width,fields,params

def field_value(s,field):
    bits,i,j=field
    width=(j+bits+7)//8
    if bits>32 or i<0 or i+width>s.shape[1] or not 0<=j<8:raise ValueError('State field outside frame')
    z=np.zeros(len(s),dtype=np.int64)
    for k in range(width):
        z+=s[:,i+k].astype(np.int64)<<(8*k)
    return (z>>j)&((1<<bits)-1)

def parse(raw):
    length=int(re.search(rb'HeaderLen= *(\d+)',raw[:256])[1])
    width,fields,params=definitions(raw[:length].decode('latin1'))
    data=np.frombuffer(raw,offset=length,dtype=[('EEG','<f4',(16,)),('state','u1',(width,))])
    assert len(data)%32==0 and np.isfinite(data['EEG']).all()
    def state(k):
        q=field_value(data['state'],fields[k]).reshape(-1,32)
        if not np.all(q==q[:,0,None]):raise ValueError('Within-block state change in '+k)
        return q[:,0]
    fb=state('Feedback');x=state('CursorPosX');y=state('TargetCode');u=state('ResultCode')
    transition=np.diff(np.r_[0,fb,0])
    a=np.flatnonzero(transition==1);b=np.flatnonzero(transition==-1)
    if not (len(b)==len(a) and len(a) and (b>a).all() and max(b)<=len(y)):raise ValueError('Unclosed feedback')
    assert all((y[s:t]==y[s]).all() for s,t in zip(a,b,strict=True))
    outcomes=np.r_[u,-1][b]
    assert np.isin(y[a],[1,2]).all() and np.isin(outcomes[b<len(y)],[0,1,2]).all()
    assert (u[fb==1]==0).all()
    return Record(params,data['EEG'],a,b,y[a],outcomes,[x[s+1:t+1] for s,t in zip(a,b,strict=True)])

def source(folder):
    meta=json.loads((ROOT/'catalog/shin_v1.json').read_text())
    records=[]
    for ref in meta['files']:
        name,h=download(folder,ref)
        records.append(dict(source=ref['name'],bytes=ref['size'],md5=ref['md5'],sha256=h))
    return name,records

def identify(name):
    source=Path(name)
    prefix=source.parts[0]
    m=re.fullmatch(r'(SIMULATED_)?S(\d+)_.+',prefix)
    if not m:raise ValueError('Unexpected archive path')
    ds='simulated' if m[1] else 'live'
    assert source.suffix==('.csv' if m[1] else '.dat')
    assert source.parent.name in ['BW','NT','CV'] and source.stem.startswith(source.parent.name)
    return ds,int(m[2]),source.stem

def contents(path,only=None,mode=None):
    with zipfile.ZipFile(path) as z:
        for i in z.infolist():
            if i.is_dir() or i.filename.endswith('.md'):continue
            ds,p,k=identify(i.filename)
            if (only is not None and p not in only) or (mode and ds!=mode):continue
            raw=z.read(i)
            assert i.CRC==zipfile.crc32(raw) and len(raw)==i.file_size
            yield ds,p,k,raw,i.CRC

def inventory(folder,dest):
    path,meta=source(folder)
    t=[]
    for ds,p,k,raw,crc in contents(path):
        t.append(dict(dataset=ds,person=p,protocol=k,bytes=len(raw),crc32=f'{crc:08x}',
                      sha256=hashlib.sha256(raw).hexdigest()))
    d=pd.DataFrame(t).sort_values(['dataset','person','protocol'])
    assert not d.duplicated(['dataset','person','protocol']).any()
    dest.mkdir(exist_ok=True,parents=True)
    d.to_csv(dest/'members.csv',index=False)
    pd.DataFrame(meta).to_csv(dest/'publisher.csv',index=False)
    print(d.groupby('dataset').agg(records=('person','size'),people=('person','nunique'),unique=('sha256','nunique'),size=('bytes','sum')))
    print('pilot only')
    print(d[(d.person<=2)&d.duplicated('sha256',False)][['dataset','person','protocol','bytes']])
if __name__=='__main__':inventory(Path(sys.argv[1]),Path(sys.argv[2]))
