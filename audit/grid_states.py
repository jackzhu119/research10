"""S758a. Identify literal encodings without consulting any prompt agreement.
The output channel is compared only with physical event fields.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import re,sys
import numpy as np,pandas as pd
from device_panels import (BASE,TIMES,EXIST,rows,name,sha,read_again,tab,digest,ROOT)
from rotation_decomposition import save
OUT=BASE/'s758states'


def measure(a,b,table):
    g=a['panel']
    n=int(b[252:256])
    keys=[b[j:j+16].decode('latin1').strip()for j in range(256,256+n*16,16)]
    uu=[re.search(r'_(\d+)_(\d+)$',v)for v in keys]
    grid=[tuple(int(t)for t in m.groups())for m in uu if m is not None]
    h=max(y for y,x in grid);w=max(x for y,x in grid)
    assert len(grid)==len(set(grid))==w*h and min(y for y,x in grid)==min(x for y,x in grid)==1
    s=read_again(b,['SelectedTarget','SelectedRow','SelectedColumn'])
    y=s['SelectedTarget'];r=s['SelectedRow'];c=s['SelectedColumn']
    q=table.selected_at.values
    active=np.flatnonzero(y>0)
    valid=q>=0
    ids=q[valid]
    assert np.array_equal(y[ids],table.loc[valid,'code'].values+1)
    keep=np.r_[True, np.diff(active)>1]if len(active)else np.array([],dtype=bool)
    started=active[keep]
    new=np.array_equal(ids,started)
    # Entire positive interval(s), including first observed samples.
    def rows_at(t):
        v=y[t]
        check=((r[t]-1)*w+c[t]==v)
        alternate=(r[t]==v//w+1)&(c[t]==v%w+1)
        overflow=(r[t]>h)|(c[t]>w)|(r[t]<1)|(c[t]<1)
        return np.stack([v,r[t],c[t],check,alternate,overflow,v==w*h],axis=1)
    path=name(a,OUT)
    save(path,first=rows_at(ids),active=rows_at(active).sum(0),ticks=len(active),
          nrow=h,ncol=w,spans=new,missing=(~valid).sum(),sha256=a['sha256'])


def check(a):
    f=name(a,OUT)
    if not f.exists():
        b=(BASE/'s380raw'/a['source']/a['path']).read_bytes()
        assert sha(b)==a['sha256']
        measure(a,b,pd.read_csv(name(a,TIMES).with_suffix('.csv')))
    with np.load(f)as z:
        assert z['sha256'].item()==a['sha256']
    return f


def batch(g,k):
    r=[a for a in rows(g)if a['source']==f'{g}-{k:02d}']
    assert g in EXIST and r
    with ProcessPoolExecutor(2)as pool:
        assert len(list(pool.map(check,r)))==len(r)


def summary(g):
    src=rows(g);stats=[]
    for a in src:
        with np.load(name(a,OUT))as z:
            assert z['sha256'].item()==a['sha256']
            u=z['first'];q=z['active']
            h=int(z['nrow']);w=int(z['ncol'])
            t=pd.read_csv(name(a,TIMES).with_suffix('.csv'))
            assert len(u)+int(z['missing'])==len(t)
            np.testing.assert_array_equal(u[:,0],t.loc[t.selected_at>=0,'code'].values+1)
            stats.append(dict(panel=g,phase=a['phase'],condition=a['condition'],rows=h,cols=w,files=1,
              starts_disagree=int(not z['spans']),missing=int(z['missing']),actions=len(u),
              ordinary=u[:,3].sum(),quotient=u[:,4].sum(),off_grid=u[:,5].sum(),last_option=u[:,6].sum(),
              unusual=((u[:,3]+u[:,4])==0).sum(),samples=int(z['ticks']),
              ordinary_all=q[3],quotient_all=q[4],invalid_all=q[5]))
    out=pd.DataFrame(stats).groupby(['panel','phase','condition','rows','cols'],as_index=False).sum()
    tab(758,'states_'+g,out.to_dict('records'))
    tab(758,'codes_'+g,[digest([name(a,OUT)for a in src])])
    print(out.to_string(index=False))


if __name__=='__main__':
    g=sys.argv[1]
    if len(sys.argv)==2:summary(g)
    else:batch(g,int(sys.argv[2]))
