"""S444-S446. Project VR and hardware-tagged sessions into the common event schema."""
import sys,io,zipfile,hashlib,re
from pathlib import Path
import yaml
import numpy as np
import pandas as pd
from scipy.io import loadmat
from marker_views import (HOME,CFG,safe14,windows,path_audit)
from additional_marker_sources import HOME as RAW,filenames,SIZE,record
from rotation_decomposition import save
from first_order import BASE
FS=512


def gap_groups(t):
    edge=np.r_[0,np.flatnonzero(np.diff(t)>=2*FS)+1,len(t)]
    sections=np.diff(edge)
    return [(np.arange(lo,lo+12),j+1,1+(lo-a)//12)
            for j,(a,b) in enumerate(zip(edge,edge[1:]))for lo in range(a,b-11,12)],sections


def physical_groups(t,start,end):
    # Each section between successive delimiters either is a 12-tuple, or is
    # explicitly unsupported. Never carry a partial group to the next.
    boundary=np.unique(np.r_[start,end])
    rows=[];length=[]
    count=0
    for stop in boundary:
        j=int(np.searchsorted(t,stop))
        lo=count;count=j
        if lo==j and stop not in end:continue
        length.append(j-lo)
        block=int(np.searchsorted(start,stop))
        if not block or stop not in end or j-lo!=12:continue
        r=int(np.searchsorted(end,stop,side='right')-np.searchsorted(end,start[block-1]))
        rows.append((np.arange(lo,j),block,r))
    if count<len(t):length.append(len(t)-count)
    return rows,np.array(length,int)


def parse(g,A,seed):
    if A.shape[1]>A.shape[0]:A=A.T
    assert g in ('vr','bi2013')
    meta={}
    if g=='vr':
        assert A.shape[1]==22
        X=A[:,1:17];L=A[:,17]
        meta['nan_marker']=int(np.sum(~np.isfinite(L)))
        v=np.where(np.isfinite(L),L,0).astype(int)
        assert (v[np.isfinite(L)]==L[np.isfinite(L)]).all()
        start=np.flatnonzero(v==100);end=np.flatnonzero(v==102)
        usable=np.isin(v//20,[1,2,3,4])&(v%20<6)
        t=np.flatnonzero(usable)
        clean=safe14(v[t])
        groups,sections=physical_groups(t,start,end)
        meta.update(blocks=len(start),stops=len(end),unknown_markers=int((~usable&~np.isin(v,[0,100,102])).sum()),
            missing_time=int(np.sum(~np.isfinite(A[:,0]))),clock_nonmonotone=np.sum(np.diff(A[:,0])<=0),
            start_mismatch=np.sum((A[:,20]>0)!=(v==100)),end_mismatch=np.sum((A[:,21]>0)!=(v==102)),
            start_seq_mismatch=np.sum(A[start,20]!=np.arange(1,len(start)+1)),
            end_seq_mismatch=np.sum(A[end,21]!=np.arange(len(end))%5+1))
    else:
        assert A.shape[1]==17
        X=A[:,:16];L=A[:,16]
        v=np.where(np.isfinite(L),L,0).astype(int)
        assert np.array_equal(v[np.isfinite(L)],L[np.isfinite(L)])
        usable=np.isin(v,[33285,33286])
        t=np.flatnonzero(usable)
        clean=np.full(len(t),-1)
        groups,sections=gap_groups(t)
        meta.update(unknown_markers=np.sum(~usable&(v!=0)),nan_marker=int(np.sum(~np.isfinite(L))))
    jr=np.array([row[0]for row in groups],int).reshape(-1,12)
    block=np.array([row[1]for row in groups])
    rep=np.array([row[2]for row in groups])
    clean=clean[jr]
    standard=(np.all(np.sort(clean[:,:6],axis=1)==np.arange(6),axis=1)&
               np.all(np.sort(clean[:,6:],axis=1)==np.arange(6,12),axis=1))
    ticks=t[jr]
    if g=='vr':
        stop=end[np.searchsorted(end,ticks[:,-1])]
        assert np.all((stop>ticks[:,-1]) & (np.searchsorted(t,stop)==jr[:,-1]+1))
        assert len(np.unique(stop))==len(ticks)
    rng=np.random.default_rng(seed)
    W=round(.6*FS)
    finite=np.isfinite(X).all(1)
    missing=np.r_[0,(~finite).cumsum()]
    good=[];pre=[];post=[];links=[];diagnostic=[]
    for j,u in enumerate(ticks):
        if u[0]<W or u[-1]+W>len(A)or ((missing[u+W]-missing[u-W])>0).any():continue
        a,b,c=windows(X,u,FS,7)
        G,D=path_audit(c,u,rng)
        pre.append(a);post.append(b);links.append(G);diagnostic.append(D);good.append(j)
    # No response flag before this point. Malformed labels are never guessed.
    if g=='vr':
        q=A[:,18];s=A[:,19]
        label=q[t]==1
        missing_flags=int(np.sum(~np.isin(q[t],[0,1])|~np.isin(s[t],[0,1])|(q[t]+s[t]!=1)))
        parity=int(np.sum((v[t]>=60)!=label))
        off=int(np.sum(~usable&((q>0)|(s>0))))
    else:
        label=v[t]==33285
        parity=0;off=0;missing_flags=0
    y=label[jr]
    valid=y.sum(1)==2
    both=(y[:,:6].sum(1)==1)&(y[:,6:].sum(1)==1)
    ii=np.array(good,int)
    meta.update(samples=len(X),fs=FS,onsets=len(t),segments=len(sections),
                bad_segments=int(np.sum((sections!=12)if g=='vr'else (sections%12!=0))),
                longest=int(sections.max(initial=0)),remainder=len(t)-jr.size,
                complete=len(jr),valid_eeg=len(ii),nonfinite_samples=int((~finite).sum()),
                targets=int(label.sum()),offgrid=off,check_mismatch=parity,unknown_label=missing_flags,
                two=int(valid.sum()),one_each=int(both.sum()),canonical=int(standard.sum()),
                possible=int(valid[ii].sum()),family_valid=int((standard[ii]&both[ii]).sum()),
                n0=int(np.sum(y.sum(1)==0)),n1=int(np.sum(y.sum(1)==1)),n3plus=int(np.sum(y.sum(1)>2)))
    if not good:return {},meta
    z=dict(ordinal=ii,block=block[ii],rep=rep[ii],pre=np.stack(pre),post=np.stack(post),
            links=np.array(links,np.float32),link_check=np.array(diagnostic),gaps=np.diff(ticks[ii])/FS,
            labels=y[ii],clean=clean[ii],canonical=standard[ii])
    if g=='vr':
        z.update(ticks=ticks[ii],stop=stop[ii],terminal=(stop[ii]-ticks[ii,-1])/FS)
        # Also retain unsupported repetitions for a timing-only census.
        meta.update(terminal_groups=len(stop))
    assert all(np.isfinite(v).all() for v in z.values())
    return z,meta


def parse_meta(z):
    files=[n for n in z.namelist()if n.lower().endswith('meta.yml')and '__MAC'not in n]
    assert len(files)==1
    d=yaml.safe_load(z.read(files[0]))
    h={}
    for r in d['runs']:
        key=Path(r['filename']).stem
        assert key not in h
        condition=str(r['experimental_condition']).lower()
        stage=str(r['type']).lower()
        assert condition in ('adaptive','nonadaptive')and stage in ('training','online')
        h[key]=condition+'_'+stage
    return h


def generate(g,j):
    directory=RAW/g/('%02d'%j)
    output=HOME/g/('%02d'%j)
    output.mkdir(exist_ok=True,parents=True)
    receipt=output/'recordings.csv'
    if receipt.is_file():return
    meta=record(g)
    batch=filenames(g)[(j-1)*SIZE[g]:j*SIZE[g]]
    logs=[]
    for file in batch:
        path=directory/file
        who=int(re.search(r'subject_?(\d+)',file)[1])
        with open(path,'rb')as fp:assert 'md5:'+hashlib.file_digest(fp,'md5').hexdigest()==meta[file]['checksum']
        def encode(name,phase,arr,session,run):
            key='%02d-%02d-%02d'%(who,session,run)
            d,check=parse(g,arr,[444,who,session,run])
            if g=='vr':
                from terminal_views import vr_table
                vr_table(arr,output.name,key,d)
            fp=hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()
            save(output/(key+'.npz'),**d)
            logs.append(dict(key=key,person=who,file=name,phase=phase,session=session,run=run,
                       matrix=fp,**check))
        if g=='vr':
            phase=file.split('_')[-1].split('.')[0]
            encode(file,phase,loadmat(path)['data'],1,1 if phase=='PC'else 2)
        else:
            with zipfile.ZipFile(path)as z:
                records=parse_meta(z)
                tasks=sorted(n for n in z.namelist() if n.lower().endswith('.mat')and '__MAC'not in n)
                assert len(tasks)==len(records),(file,tasks,records)
                for n in tasks:
                    session=re.search(r'(?i)session[_ ]?(\d+)',n)
                    s=int(session[1])if session else 1
                    k=Path(n).stem
                    encode(n,records[k],loadmat(io.BytesIO(z.read(n)))['data'],s,int(k))
    r=pd.DataFrame(logs)
    assert len(logs)>0 and not r.key.duplicated().any()
    r.to_csv(receipt,index=False)
    print(g,j,len(r),r[['onsets','remainder','complete','two','possible','one_each','canonical','unknown_markers',
                          'check_mismatch','unknown_label','offgrid']].sum().to_dict(),flush=True)


if __name__=='__main__':generate(sys.argv[1],int(sys.argv[2]))
