"""S494. Check native OpenViBE against independent author export, make calibration feature sets."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import re,sys,zipfile,io
import pandas as pd
import numpy as np
from scipy.io import loadmat
from first_order import BASE,tab
from ov_reader import stream
from noble_download import DIR
from whole_run_views import DEST
from instruction_positions import STUDY,decode
from bin_control import fixed_map,project
from rotation_decomposition import save

DATA=BASE/'s494features'


def agreement(a,b):
    """Maximum error measured in units of the final decimal of the 11-significant-digit export."""
    if a.shape!=b.shape or not np.isfinite(b).all():raise ValueError('mismatched arrays')
    nz=a!=0
    if not np.array_equal(a[~nz],b[~nz]):raise ValueError('changed zeros')
    unit=10.**(np.floor(np.log10(abs(a[nz])))-10)
    return float(np.max(abs(a[nz]-b[nz])/unit,initial=0))


def read_sequence(T,n,cycles):
    a=T[T[:,1]!=898]
    codes=a[:,1].astype(int)
    starts,ends=[np.flatnonzero(codes==q)for q in [32777,32774]]
    assert len(starts)==len(ends)==n
    cues=[];display=[];flags=[];t=[]
    for l,r in zip(starts,ends):
        part=codes[l:r]
        u,=np.flatnonzero(part==32773)
        p=np.flatnonzero(part==32779)
        assert len(p)==cycles*12 and p.min()>u
        ids=part[p-1]-33025
        h=part[:u]
        cue=np.sort(h[(h>=33025)&(h<=33036)]-33025)
        np.testing.assert_array_equal(np.sort(ids.reshape(-1,12),axis=1),np.tile(np.arange(12),(cycles,1)))
        flag=np.isin(ids,cue)
        np.testing.assert_array_equal(part[p-2],np.where(flag,33285,33286))
        np.testing.assert_array_equal(np.sort(ids[flag].reshape(-1,2),axis=1),np.tile(cue,(cycles,1)))
        cues.append(decode(cue))
        display.extend(ids);flags.extend(flag);t.extend(a[l+p,0])
    assert len(t)==(codes==32779).sum()
    return np.array(cues),np.array(display),np.array(flags),np.array(t)


def make(X,t):
    grid,edges,_,_=fixed_map(500)
    if t[0]+grid[0]<0 or t[-1]+grid[-1]>len(X)or np.diff(t).min()<=0:
        raise ValueError('support')
    e=X[t[:,None]+np.arange(grid[0],grid[-1])]
    return project(e,edges,True)[0]


def test_export(path):
    who=int(path.stem.split('-')[-1])
    summary=[];features={}
    with zipfile.ZipFile(path)as z:
        parent=path.stem+'/'
        for ref in sorted(z.namelist()):
            if not ref.endswith('.mat'):continue
            m=re.fullmatch(r'run-(\d+)-raw-(\d+).mat',ref[len(parent):])
            rep,ch=map(int,m.groups())
            a=stream(z.read(ref[:-4]+'.ov'))
            w=loadmat(io.BytesIO(z.read(ref)),squeeze_me=True)
            assert a.fs==w['samplingFreq']==500
            assert a.labels==tuple(w['channelNames']) and len(a.labels)==ch
            np.testing.assert_array_equal(a.T[:,1],w['stims'][:,1])
            T=w['stims'];B=w['samples']
            keys,code,y,t=read_sequence(a.T,5,rep)
            fs=int({3:1,5:2,10:3}[rep])
            f=f'sub-{who:02}/eeg/sub-{who:02}_task-p300speller_acq-{ch}ch_run-{fs:02}.npz'
            with np.load(DEST/STUDY/f)as old:
                anchor=old['ticks']
                np.testing.assert_array_equal(old['sites'],a.labels)
                post=make(B.astype('float32').astype(float),anchor)
                np.testing.assert_array_equal(post,old['post'])
            delta=np.rint(t*500).astype(int)-anchor
            if np.max(abs(delta))>1:raise ValueError('event onset disagreement')
            stats=dict(person=who,ch=ch,rep=rep,samples=B.size,codes=len(T),
                x_error=abs(a.X-B).max(),marker_error=abs(a.T-T).max(),
                x_last=agreement(a.X,B),t_last=agreement(a.T,T),
                float32_diff=np.sum(a.X.astype('float32')!=B.astype('float32')),
                clock_discrepancy=np.sum(delta!=0),features=post.size)
            summary.append(stats)
            if (str(ch)+'_labels')in features:np.testing.assert_array_equal(features[str(ch)+'_labels'],a.labels)
            features[str(ch)+'_labels']=np.array(a.labels)
            key=str(ch)+'_'+str(rep)+'_'
            for k,v in dict(cues=keys,physical=code,y=y,X=post).items():features[key+k]=v
    assert len(summary)==12
    save(DATA/f'test-{who:02d}.npz',**features)
    print('paired',who,len(summary),max(v['x_last']for v in summary),max(v['t_last']for v in summary),flush=True)
    return summary


def calibrate(path):
    who=int(path.stem.split('-')[-1])
    with zipfile.ZipFile(path)as z:
        native=[stream(z.read(path.stem+'/calibration-signal'+s+'.ov'))for s in ['1','2','s']]
    a,b,combined=native
    assert a.fs==b.fs==combined.fs==500 and a.labels==b.labels==combined.labels
    A=np.vstack([a.X,b.X])
    if A.shape!=combined.X.shape:raise ValueError('concatenated calibration length')
    mismatch=np.sum(A!=combined.X)
    full=read_sequence(combined.T,8,12)
    trains=[read_sequence(v.T,n,12)for v,n in zip([a,b],[3,5])]
    for i in range(3):np.testing.assert_array_equal(full[i],np.r_[trains[0][i],trains[1][i]])
    details=dict(cues=full[0],physical=full[1],y=full[2])
    err=abs(full[3]-np.r_[trains[0][-1],trains[1][-1]+len(a.X)/500])
    with np.load(DATA/f'test-{who:02d}.npz')as roster:
        for ch in [4,6,8,16]:
            names=roster[str(ch)+'_labels']
            ix=[a.labels.index(j)for j in names]
            F=[make(v.X[:,ix],np.rint(u[-1]*500).astype(int))for v,u in zip([a,b],trains)]
            details[f'X_{ch}']=np.vstack(F)
            details[f'{ch}_labels']=names
    save(DATA/f'train-{who:02d}.npz',**details)
    print('source',who,len(full[1]),mismatch,err.max(),flush=True)
    return dict(person=who,samples=A.size,combined_mismatch=mismatch,combined_error=abs(A-combined.X).max(),
                marker_delta=err.max(),flashes=len(full[1]),attended=full[2].sum(),commands=len(full[0]),
                dropped_stops=sum(len(v.T)for v in [a,b])-len(combined.T))


def prepare():
    files=sorted((DIR/'original').glob('Subject-*.zip'))
    assert len(files)==10
    with ProcessPoolExecutor(3)as pool:
        a=pd.DataFrame([row for block in pool.map(test_export,files)for row in block])
    a.to_csv(DATA/'parity.csv',index=False)
    if a.x_last.max()>.5001 or a.t_last.max()>.5001:raise ValueError('decimal export precision')
    out=[]
    for ch,t in [('all',a),*a.groupby('ch')]:
        out.append(dict(ch=ch,people=t.person.nunique(),runs=len(t),values=t.samples.sum(),
                   code_match=t.codes.sum(),features_match=t.features.sum(),diff32=t.float32_diff.sum(),
                   x_error=t.x_error.max(),marker_error=t.marker_error.max(),last_decimal_x=t.x_last.max(),
                   last_decimal_t=t.t_last.max(),one_sample_offsets=t.clock_discrepancy.sum()))
    tab(494,'export',out)
    with ProcessPoolExecutor(3)as pool:
        c=pd.DataFrame(pool.map(calibrate,files))
    c.to_csv(DATA/'duplicates.csv',index=False)
    tab(494,'combined',[dict(people=len(c),calibration_runs=2*len(c),combined_runs=len(c),
        values=c.samples.sum(),different=c.combined_mismatch.sum(),max_error=c.combined_error.max(),
        maximum_time_delta=c.marker_delta.max(),extra_end_codes=c.dropped_stops.sum(),flashes=c.flashes.sum(),
        attended=c.attended.sum(),instructions=c.commands.sum())])


if __name__=='__main__':prepare()
