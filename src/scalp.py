"""All 62 common scalp positions, without a classifier-dependent sensor list."""
from pathlib import Path
import numpy as np
from rekernel import compiled,burg,independent

ROWS=[s.split() for s in [
    'FP1 FPZ FP2','AF3 AF4','F7 F5 F3 F1 FZ F2 F4 F6 F8',
    'FT7 FC5 FC3 FC1 FCZ FC2 FC4 FC6 FT8','T7 C5 C3 C1 CZ C2 C4 C6 T8',
    'TP7 CP5 CP3 CP1 CPZ CP2 CP4 CP6 TP8','P7 P5 P3 P1 PZ P2 P4 P6 P8',
    'PO7 PO5 PO3 POZ PO4 PO6 PO8','CB1 O1 OZ O2 CB2']]
LABELS=sum(ROWS,[])
assert len(set(LABELS))==len(LABELS)==62
BANDS=(6,12,24)
PRE=np.arange(-20,-2)[None,:]+np.array([-50,-25,0])[:,None]
assert PRE.shape==(3,18)

def lateral(s):
    if s.endswith('Z'):return 0
    if s.startswith('CB'):return -2 if s=='CB1' else 2
    q=int(s[-1])
    return -(q+1)//2 if q%2 else q//2

def laplacian():
    m=np.eye(len(LABELS))
    for r,row in enumerate(ROWS):
        assert list(map(lateral,row))==sorted(map(lateral,row))
        for j,s in enumerate(row):
            fingers=[[row[t]] for t in (j-1,j+1) if 0<=t<len(row)]
            for z in [r-1,r+1]:
                if not 0<=z<len(ROWS):continue
                dist=np.array([abs(lateral(s)-lateral(t)) for t in ROWS[z]])
                fingers.append([ROWS[z][k] for k in np.flatnonzero(dist==dist.min())])
            for near in fingers:
                m[LABELS.index(s),[LABELS.index(t) for t in near]]-=1./(len(fingers)*len(near))
    np.testing.assert_allclose(m.sum(1),0,atol=1e-14)
    return m

LAP=laplacian()

def triad(data,idx):
    v=np.ascontiguousarray(idx,dtype=np.int64)
    assert v.min()>=0 and v.max()+160<=data.size
    y=np.empty((*v.shape,3))
    compiled(True)(np.ascontiguousarray(data,dtype=np.float32),v,v.size,1,y)
    return y

def full_clock(wave,start,n,tag):
    """wave = all spatial contrasts, uniform 1000 Hz, compressed over native trial gaps."""
    assert len(start)==len(n) and wave.shape[0]==len(LABELS)
    assert np.isfinite(wave).all()
    data=np.ascontiguousarray(wave,dtype=np.float32)
    rows=np.repeat(np.arange(len(n)),n)
    steps=np.arange(n.sum())-np.repeat(np.r_[0,n.cumsum()[:-1]],n)+1
    stream=start[rows]+40*steps-160
    before=start[:,None,None]+40*PRE-160
    offsets=np.arange(len(LABELS))*data.shape[1]
    assert min(stream.min(),before.min())>=0 and stream.max()+160<=data.shape[1]
    fb=burg(data,stream[:,None]+offsets,1)
    other=triad(data,before[:,:,:,None]+offsets)
    assert np.isfinite(fb).all() and (fb>0).all() and np.isfinite(other).all() and (other>0).all()
    channel=tag%len(LABELS);axis=(tag//3)%3
    index=(tag%len(n),tag%3,tag%18)
    raw=data[channel,before[index]:before[index]+160]
    expected=independent(raw,1,BANDS[axis])
    found=other[(*index,channel,axis)]
    assert np.isclose(found,expected,atol=1e-10,rtol=1e-8)
    return np.sqrt(fb),np.sqrt(other).mean(2),float(abs(found-expected)/expected)
