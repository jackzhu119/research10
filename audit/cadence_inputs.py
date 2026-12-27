"""S493. Common acquisition interface. Keep marker data out of the matcher."""
import sys,re
from first_order import BASE,tab,ROOT
from whole_run_views import blind,DEST
from instruction_positions import STUDY
from noble_native import OUT as CHECKS
from household_controls import raw
from erp_extract import eeg_view
from panel_native import runs,masks,segment
from panel_windows import SITES
from rotation_decomposition import save
import numpy as np
import pandas as pd

OUT=BASE/'s493features'


def bnci():
    keys=pd.read_csv(BASE/'s293a/trials.csv.gz').set_index(['tag','person','run','trial'])
    for r in runs(BASE):
        pos,ids=segment(r.codes,r.trial,r.rep)
        fn=f'{r.tag}-{r.person:02}-{r.run:02}.npz'
        with np.load(BASE/'s293features'/fn)as prior:
            np.testing.assert_array_equal(prior['ticks'],pos)
            np.testing.assert_array_equal(prior['physical'],ids)
            assert prior['rate']==r.fs
            np.testing.assert_array_equal(prior['channels'],SITES)
        signal=r.X[:,[r.channels.index(k)for k in SITES]]
        q=eeg_view(signal,dict(rate=r.fs,tick=pos.ravel()))
        for j,t in enumerate(pos):
            ix=slice(j*len(t),(j+1)*len(t))
            key=int(keys.loc[(r.tag,r.person,r.run,j),'target'])
            M=masks(ids[j],int(r.codes.max()))
            np.testing.assert_array_equal(M[:,key],r.target[t])
            m=dict(tag=r.tag,person=r.person,cue=key,rate=r.fs,source=fn,trial=j)
            yield m,t,M,q['x'][ix],q['supported'][ix]


def noble():
    for p in sorted((DEST/STUDY).rglob('*.npz')):
        file=p.relative_to(DEST/STUDY).with_suffix('').as_posix()
        person=int(file.split('/')[0][4:])
        rep={1:3,2:5,3:10}[int(re.search(r'run-(\d+)',file)[1])]
        ch=int(re.search(r'acq-(\d+)',file)[1])
        X,c,t,_=blind(STUDY,file)
        with np.load(CHECKS/('archive-%02d.npz'%person))as z:
            key=z[f'{ch}_{rep}_keys']
            display=z[f'{ch}_{rep}_physical']
        np.testing.assert_equal(display.size,len(t))
        assert len(c)==ch and len(key)==len(display)==5
        q=eeg_view(X,dict(rate=500,tick=t))
        with np.load(p)as z:np.testing.assert_array_equal(z['ticks'],t[q['supported']])
        for j,(y,pattern) in enumerate(zip(key,display)):
            ix=slice(j*len(pattern),(j+1)*len(pattern))
            M=masks(pattern,12)
            assert M[:,y].sum()==rep*2
            m=dict(tag='Noble',person=person,cue=int(y),rate=500,source=file,trial=j)
            yield m,t[ix],M,q['x'][ix],q['supported'][ix]


def save_panel(group):
    iterator=dict(BNCI=bnci,Noble=noble).get(group,lambda:raw(group))
    dest=OUT/group
    meta=[]
    rng=np.random.default_rng([493]+list(group.encode()))
    empty=[]
    for m,t,A,x,ok in iterator():
        i=len(meta)
        if len(t)==0:
            assert group=='SP' and not len(A) and m['status']!='usable'
            empty.append(dict(tag=m['tag'],person=m['person'],trial=m['trial'],events=0))
            continue
        y=int(m['cue']) if m.get('status','usable')=='usable'else -1
        rate=int(m['rate'])
        assert len(t)==len(A)==len(ok)==len(x)and np.diff(t).min()>0
        assert x.shape[1]==16 and ok.sum()>=2 and np.isfinite(x[ok]).all()
        grid=np.ceil(np.arange(-4,13)*rate/20).astype(int)
        key=f'{i:04d}.npz'
        layout=m.get('file',m['source'])
        perm=rng.permutation(ok.sum())
        save(dest/'keys'/key,mask=A[ok].astype(bool),cue=y,permutation=perm,tick=t[ok],good=ok,full_time=t)
        save(dest/'signals'/key,recorded=x[ok][perm].astype('float32'),grid=grid)
        meta.append(dict(file=key,source=layout,trial=m['trial'],tag=m['tag'],person=m['person'],rate=rate,
                        supported=ok.sum(),logged=len(t),first_retained=ok[0],sensors=x.shape[-1]))
    assert len(empty)==(group=='SP')
    if empty:pd.DataFrame(empty).to_csv(dest/'empty.csv',index=False)
    frame=pd.DataFrame(meta)
    assert len(frame)=={'EP':192,'SP':602,'BNCI':740,'Noble':600}[group]
    assert not frame.duplicated(['source','trial']).any()
    frame.to_csv(dest/'panel.csv',index=False)
    print(group,len(frame),frame.supported.sum(),frame.logged.sum(),flush=True)


if __name__=='__main__':
    for group in sys.argv[1:]:save_panel(group)
