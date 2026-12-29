"""S602. Check nominal line groups against code streams and published documentation.

The 008-2014 text in MAT names axis 1 'Row' but Figure 2 shows columns.
All tests either use arbitrary group ID or a side/far distinction invariant
to transposition. 009-2014 gives only nominal group numbering. No assumption
that group coordinates specify a physical screen position in GeoSpell.
"""
import hashlib,json,zipfile
import numpy as np
import pandas as pd
from scipy.io import loadmat
from first_order import BASE,ROOT,tab
from panel_native import runs,segment,masks
from panel_windows import SITES
from oddball_windows import bins
from ov_reader import stream
from ov_calibration import read_sequence,DATA
from noble_download import DIR
from prompt_calibration import PEOPLE,ACQ,REPEATS,OUT as NOBLE
from alias_resolver import matrix
from unlit_windows import from_samples,eligibility,NEAR
from rotation_decomposition import save
from typing_packets import digest

SRC=BASE/'s602sources'
VIEW=BASE/'s602view'
TRUTH=VIEW/'keys'
LOW=VIEW/'packets'


def documents():
    for p in pd.read_csv(ROOT/'catalog/bnci_docs.csv').itertuples():
        assert hashlib.sha256((SRC/(p.cohort+'.pdf')).read_bytes()).hexdigest()==p.sha256
    roles=[]
    for path in sorted(BASE.glob('panel-*/*.mat')):
        key=path.parent.name
        if key.startswith('panel-008-'):
            data=loadmat(path,simplify_cells=True)['data']
            expected=[f'{s}{i}'for s in ['Row','Col']for i in range(1,7)]
            assert list(data['classes_stim'])==expected
            roles.append(dict(source='008-2014',class_id='Row_Col',runs=1))
        elif key.startswith('panel-009-'):
            data=loadmat(path,simplify_cells=True)['data']
            for z in data:assert list(z['classes_stim'])==[f'Gr{i}'for i in range(1,13)]
            roles.append(dict(source='009-2014',class_id='group',runs=len(data)))
        elif key.startswith('panel-003-'):
            a=loadmat(path,simplify_cells=True)[path.stem]
            for k in ['train','test']:np.testing.assert_allclose(np.diff(a[k][0]),1/256,atol=1.e-9)
            roles.append(dict(source='003-2015',class_id='physical',runs=2))
    assert len(roles)==38
    tab(602,'metadata',pd.DataFrame(roles).groupby(['source','class_id']).agg(
          runs=('runs','sum'),files=('source','size')).reset_index())
    t=np.arange(36).reshape(6,6).T.ravel()
    for a in [matrix(),NEAR]:np.testing.assert_array_equal(a,a[np.ix_(t,t)])


def write(key,code,clock,rate,raw,training,target,standard):
    n,r=clock.shape
    groups=np.stack([masks(v,12)for v in code])
    assert np.ptp(groups.sum(1))==0 and (groups.sum(2)==6).all()
    b,d=eligibility(groups,clock,rate)
    meta=dict(raw=raw,tick=clock,side=b,far=d,table=groups,regular=standard,training=training,
             rate=rate,code=code)
    assert raw.shape[:2]==clock.shape and standard.shape[:2]==clock.shape
    save(LOW/(key+'.npz'),**meta)
    # Separate answer view. Train bits accessed only for calibration.
    if training:
        save(VIEW/'cal'/(key+'.npz'),y=target[:training])
    if training<n:
        save(TRUTH/(key+'.npz'),y=target[training:])


def bnci():
    provenance=pd.read_csv(BASE/'s293features/receipt.csv').set_index(['tag','person','run'])
    labels=pd.read_csv(BASE/'s293a/trials.csv.gz').set_index(['tag','person','run','trial']).target
    cases=[];pair={}
    hashes=set()
    for r in runs(BASE):
        if r.tag=='char':continue
        key=f'{r.tag}-{r.person:02}-{r.run:02}'
        t,code=segment(r.codes,r.trial,r.rep)
        p=BASE/'s293features'/(key+'.npz')
        assert hashlib.sha256(p.read_bytes()).hexdigest()==provenance.loc[r.tag,r.person,r.run].sha256
        x=np.ascontiguousarray(r.X[:,[r.channels.index(q)for q in SITES]])
        h=hashlib.sha256(x.tobytes()).hexdigest()
        assert h not in hashes
        hashes.add(h)
        target=np.array([labels.loc[r.tag,r.person,r.run,j]for j in range(len(t))])
        for a,z,b in zip(t,code,target):
            np.testing.assert_array_equal(masks(z,12)[:,b],r.target[a])
        with np.load(p)as v:
            np.testing.assert_array_equal(v['physical'],code)
            np.testing.assert_array_equal(v['ticks'],t)
            np.testing.assert_array_equal(v['channels'],SITES)
            ref,ok=bins(x,t.ravel(),256)
            assert ok.all()
            np.testing.assert_array_equal(v['post'].reshape(-1,7,8),ref)
            arr=v['post'].astype(float)
            old=(arr-arr.mean(3,keepdims=True)).reshape(*t.shape,-1)
        samples=from_samples(x,t,r.fs)
        cut=15 if r.tag=='als'else (len(t)if r.run<(1 if r.tag=='guger'else 2)else 0)
        write(key,code,t,r.fs,samples,cut,target,old)
        cases.append(dict(panel=r.tag,person=r.person,run=r.run,setting=8,key=key,
                    n=len(t),slots=t.shape[1],calibration=cut,assessment=len(t)-cut,signal=h))
        if r.tag in ['geo','matrix']:pair[r.tag,r.person,r.run]=(target,code,t)
    comp=[]
    for p in range(1,11):
        for v in (0,1,2):
            a,z,t=pair['geo',p,v];b,w,s=pair['matrix',p,v]
            np.testing.assert_array_equal(a,b)
            np.testing.assert_array_equal(z,w)
            np.testing.assert_array_equal(t-t[:,:1],s-s[:,:1])
            comp.append(dict(run=v,n=len(a),same_choice=(a==b).sum(),same_slots=(z==w).sum(),
                             equal_clock=(t-t[:,:1]==s-s[:,:1]).sum(),absolute=(t==s).sum()))
    tab(602,'clocks',pd.DataFrame(comp).groupby('run').sum().reset_index())
    return cases


def noble():
    records=[]
    meta=json.loads((DIR/'author.json').read_text())
    hashes={z['key']:z['checksum']for z in meta['files']}
    grid='ABCDEFGHIJKLMNOPQRSTUVWXYZ123456789_'
    for p in PEOPLE:
        orig=DIR/'original'/f'Subject-{p}.zip'
        assert 'md5:'+hashlib.md5(orig.read_bytes()).hexdigest()==hashes[orig.name]
        with zipfile.ZipFile(orig)as z,np.load(DATA/f'train-{p:02d}.npz')as cal,np.load(
             DATA/f'test-{p:02d}.npz')as held,np.load(NOBLE/f'wave-{p:02d}.npz')as prev:
            def native(file,n,reps):
                a=stream(z.read(orig.stem+'/'+file+'.ov'))
                assert a.fs==500
                y,c,b,t=read_sequence(a.T,n,reps)
                assert len(c)==len(b)==len(t)
                assert ''.join(grid[i]for i in y)=={3:'THE',5:'DANCE'if file.startswith('run')else 'QUICK'}[n]
                return a,y,c.reshape(n,-1),np.rint(500*t).astype(int).reshape(n,-1)
            train=[native(f'calibration-signal{k}',n,12)for k,n in [(1,3),(2,5)]]
            for ch in ACQ:
                def item(a,y,c,t,ordinary,run,nt):
                    key=f'noble-{p:02}-{ch}-{run}'
                    idx=[a.labels.index(b)for b in cal[f'{ch}_labels']]
                    x=a.X[:,idx]
                    raw=from_samples(x,t,500)
                    write(key,c,t,500,raw,nt,y,ordinary)
                    records.append(dict(panel='noble',person=p,run=run,setting=ch,key=key,n=len(y),
                        slots=t.shape[1],calibration=nt,assessment=len(y)-nt,
                        signal=hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()))
                offset=0
                for r,(a,y,c,t)in enumerate(train):
                    n=len(y)
                    k=slice(offset,offset+n)
                    np.testing.assert_array_equal(cal['physical'].reshape(8,-1)[k],c)
                    np.testing.assert_array_equal(cal['cues'][k],y)
                    item(a,y,c,t,cal[f'X_{ch}'].reshape(8,144,-1)[k],r,n)
                    offset+=n
                for rep in REPEATS:
                    a,y,c,t=native(f'run-{rep}-raw-{ch}',5,rep)
                    prefix=f'{ch}_{rep}_'
                    np.testing.assert_array_equal(held[prefix+'physical'],c.ravel())
                    np.testing.assert_array_equal(held[prefix+'cues'],y)
                    fv=held[prefix+'X']
                    np.testing.assert_allclose(fv.astype(float)@prev[f'w_{ch}'],prev[prefix+'flash'],atol=1.e-10)
                    item(a,y,c,t,fv.reshape(*t.shape,-1),rep,0)
        print('original',p,flush=True)
    return records


def signature():
    return digest([VIEW/'files.csv',*VIEW.glob('*/*.npz')])


def run():
    documents()
    d=pd.DataFrame(bnci()+noble())
    assert d.key.nunique()==len(d)==284
    assert d.assessment.sum()==920
    d.to_csv(VIEW/'files.csv',index=False)
    z=d.groupby('panel').agg(people=('person','nunique'),units=('key','size'),
            signals=('signal','nunique'),calibration=('calibration','sum'),test=('assessment','sum')).reset_index()
    print(z.to_string(index=False))
    tab(602,'records',z);tab(602,'inputs',[signature()])


if __name__=='__main__':run()
