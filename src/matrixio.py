"""Portable numeric field readers for checksum-verified MATLAB v5 archives."""
import hashlib,io,json,struct
from zipfile import ZipFile
from pathlib import Path
import numpy as np
from scipy.io import loadmat

def anonymous(blob):
    assert struct.unpack_from('<II',blob,0)==(14,len(blob)-8)
    assert struct.unpack_from('<II',blob,40)==(1,0)
    header=b'MATLAB 5.0 MAT-file, public numeric field'.ljust(116)+bytes(8)+b'\0\1IM'
    b=header+blob[:40]+b'\1\0\1\0X\0\0\0'+blob[48:]
    return loadmat(io.BytesIO(b),squeeze_me=True,struct_as_record=False)['X']
def sampling_rate(blob,prefix=None):return anonymous(blob)
def cell_vectors(blob):
    assert struct.unpack_from('<II',blob,0)==(14,len(blob)-8)
    assert struct.unpack_from('<I',blob,16)[0]==1
    nr,nc=struct.unpack_from('<II',blob,32)
    tag={1:'i1',2:'u1',3:'<i2',4:'<u2',5:'<i4',6:'<u4',7:'<f4',9:'<f8',12:'<i8',13:'<u8'}
    pos=48
    for j in range(nr*nc):
        typ,l=struct.unpack_from('<II',blob,pos)
        rows,cols=struct.unpack_from('<II',blob,pos+32)
        t,n=struct.unpack_from('<II',blob,pos+48)
        dt=np.dtype(tag[t])
        assert typ==14 and min(rows,cols)==1 and rows*cols*dt.itemsize==n
        assert l==48+8*((n+7)//8)
        yield np.frombuffer(blob,dtype=dt,count=rows*cols,offset=pos+56)
        pos+=8+l
    assert pos==len(blob)
def load_trial(name,archive):
    with ZipFile(archive) as z:
        trials=z.read(name+'.TrialData')
        r,=[x for x in json.loads(z.read('Provenance.json'))['records'] if x['publisher']['name']==name]
        assert hashlib.sha256(trials).hexdigest()==r['field_sha256']
    return trials
def records(root,p,v):
    name=f'S{p}_Session_{v}.mat'
    src=root/('S8Source' if v==5 else 'S10Source')/(name[:-4]+'-Clock-and-Cursor.zip')
    with ZipFile(src) as z:
        m=json.loads(z.read('Provenance.json'))
        assert m['source']['name']==name
        a={}
        for k,h in m['source_fields_sha256'].items():
            b=z.read(k+'.miMATRIX')
            assert hashlib.sha256(b).hexdigest()==h
            if k=='SRATE':assert anonymous(b)==1000
            else:a[k]=cell_vectors(b)
    b=load_trial(name,root/'StiegerEvents/StiegerEvents-Later.zip')
    assert hashlib.sha256(b).hexdigest()==m['native_trialdata_sha256']
    return zip(anonymous(b),a['time'],a['positionx'],a['positiony'],strict=True)
