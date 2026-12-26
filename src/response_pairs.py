"""Shared signal views for S286 and S287. No target annotations in this module."""
from collections import defaultdict
from pathlib import Path
from dataclasses import dataclass
import re
import numpy as np
from hidden_moment import center

SCALP=tuple('Fp1 Fp2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T7 T8 P7 P8 Fz Pz FC1 FC2 CP1 CP2 FC5 FC6 CP5 CP6'.split())
STUDIES={'spell17':'nm000199','spell18':'nm000195','rsvp1':'on004816','rsvp2':'on004817'}
COUNTS={'spell17':494,'spell18':720,'rsvp1':864,'rsvp2':816}
METHODS=('full','pooled','diagonal','plain','shift')
P=7*len(SCALP)
def anchor():
    v=np.zeros((7,len(SCALP)))
    v[2:5,[SCALP.index(ch)for ch in ('CP1','CP2','Pz')]]=1/9
    assert v.sum()==1
    return v.ravel()

@dataclass(frozen=True)
class Display:
    B:np.ndarray
    g:np.ndarray
    M:np.ndarray
    kernel:dict

@dataclass(frozen=True)
class Pair:
    display:str
    x:np.ndarray
    z:np.ndarray

def bank(base,study):
    s='P'if study.startswith('spell')else 'R'
    out={}
    for f in sorted((base/'s287kernels').glob(s+'*.npz')):
        with np.load(f,allow_pickle=False)as v:
            g=v['group'];M=center(g)
            w={key:v[key]for key in METHODS if key!='shift'}
            w['shift']=np.roll(w['full'],len(g)//2,axis=(0,1))
            out[f.stem]=Display(v['columns'],g,M,w)
    assert len(out)==(50 if s=='P'else 56)
    return out

def car(z,names):
    """Accept any leading dimensions before bins and channels."""
    idx=[list(names).index(ch)for ch in SCALP]
    if len(set(idx))!=len(SCALP):raise ValueError('duplicate channel')
    a=z[...,idx].astype(float)
    assert z.shape[-2]==7 and np.isfinite(a).all()
    return (a-a.mean(-1,keepdims=True)).reshape(*z.shape[:-2],-1)

def speller(base,study,dictionary,view):
    files=defaultdict(dict)
    for p in (base/'s283features').glob('wave-'+STUDIES[study]+'-*/*.npz'):
        person,h,j=map(int,re.fullmatch(r'w(\d+)-(\d+)-(\d+)',p.stem).groups())
        assert j not in files[person,h]
        files[person,h][j]=p
    n=13 if study=='spell17'else 20
    for (person,h),series in sorted(files.items()):
        y={};labels={}
        for j in sorted({k//7 for i in range(n)for k in [i,i+50]}):
            with np.load(series[j],allow_pickle=False)as f:
                assert f['keep'][:,-1].all()
                y[j]=car(f[view],f['channels'])
                labels[j]=f['groups']
        for i in range(n):
            tag=f'P{i:02}';info=dictionary[tag]
            def values(t):
                np.testing.assert_array_equal(labels[t//7][t%7],info.g)
                return info.M@y[t//7][t%7]
            yield (person,h,i),Pair(tag,values(i),values(i+50))

def attention(base,study,dictionary,view):
    lookup={v.B.tobytes():name for name,v in dictionary.items()}
    assert len(lookup)==len(dictionary)
    paths=(base/'s286features').glob('wave-'+STUDIES[study]+'-*/sub-*.npz')
    for p in sorted(paths):
        with np.load(p,allow_pickle=False)as f:
            y=car(f[view],f['channels']);m=f['repeat']
            for i,j in f['pairs']:
                np.testing.assert_array_equal(m[i],m[j])
                tag=lookup[m[i].tobytes()]
                M=dictionary[tag].M
                yield (p.stem,int(i),int(j)),Pair(tag,M@y[i],M@y[j])

def read(base,study,view='post'):
    if view not in ('post','pre')or study not in STUDIES:raise ValueError('study or view')
    dictionary=bank(base,study)
    loader=speller if study.startswith('spell')else attention
    items=list(loader(base,study,dictionary,view))
    assert len(items)==COUNTS[study]==len(dict(items))
    keys,pairs=zip(*items)
    return keys,pairs,dictionary
