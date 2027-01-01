"""S749. On separate EDF files pair post-output review with realised durations."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os,json,sys
from collections import defaultdict
import numpy as np,pandas as pd
from first_order import BASE,ROOT,tab
from rotation_decomposition import save
from typing_packets import digest
from flash_lda import head,moments,margin
from command_review import review,support
from hashlib import file_digest

VIEW=BASE/'s380views';TRACE=BASE/'s416trace'
OUT=BASE/'s749alerts'
DATA=BASE/'s749ledger'
PANELS=['K','M']
MODES=['complete','inside']
NAMES=['issued','length','full','disagree','counts','shift']
CONDS={'K':['CB','AD'],'M':['CB','ADdiff']}
SITES=['Fz','Cz','P3','Pz','P4','PO7','PO8','Oz']


def tasks():
    groups=defaultdict(lambda:defaultdict(list))
    for g in PANELS:
        for path in sorted(VIEW.glob(g+'-*/receipt.csv')):
            a=pd.read_csv(path)
            for r in a.itertuples():
                _,study,person,session,phase,layout,file=r.source.split('/')
                assert study=='Study'+g and person.startswith(g+'_')
                assert layout in CONDS[g]and phase in ['Train','Test']
                assert r.trials==r.usable==r.selected==6 and r.reason=='usable'
                assert not r.outside and not r.no_eeg
                key=(g,int(person[2:]),int(session[2:]),layout)
                groups[key][phase].append((path.parent.name,r.index,r.sha256))
    assert len(groups)==58
    for job,d in groups.items():
        assert len(d['Test'])==5 and len(d['Train'])==(3 if job[0]=='K'else 5)
    return sorted(groups.items())


def filename(job):
    return OUT/('%s-%02d-%d-%s.npz'%job)


def read(row,labels=False):
    group,j,h=row
    p=VIEW/group
    def pack(t):
        with np.load(p/f'{j:03d}-{t}.npz')as z:return dict(z)
    v=pack('s');q=pack('x')
    t=v['tick'].astype(int);a=v['mask'];id0=v['trial'].astype(int)
    assert v['rate']==256 and v['channels'].tolist()==SITES and (np.diff(t)>0).all()
    assert q['supported'].all()and set(id0)==set(range(6))
    assert (np.diff(id0)>=0).all()and a.shape==(len(t),72)and a.any(1).all()
    table=pd.read_csv(TRACE/group/f'{j:03d}.csv')
    assert table.trial.tolist()==list(range(6))and table.file_hash.eq(h).all()
    assert table.output_unique.between(1,72).all()and table.override.eq(0).all()
    assert table.selection_phase.eq(3).all()and table.selected_active.eq(0).all()
    ti=table['last'].to_numpy(int);out=table.selected_at.to_numpy(int)
    np.testing.assert_array_equal(out-ti,208)
    np.testing.assert_array_equal(t[np.r_[np.diff(id0)>0,True]],ti)
    np.testing.assert_array_equal(np.bincount(id0),table.exposures)
    issued=table.output_unique.to_numpy(int)-1
    start=table.start.to_numpy(int);end=table.end.to_numpy(int)
    display=table.display_at.to_numpy(int)
    stop=np.minimum(np.minimum(out,end),np.where(display>=0,display,out))
    x=q['x'][:,4:,:].astype(float)
    assert x.shape==(len(t),12,8)and np.isfinite(x).all()
    x-=x.mean(2,keepdims=True)
    inside=(t-51>=start[id0])&(t+154<=stop[id0])
    assert (t+154<=out[id0]).all()and len(np.unique(id0[inside]))==6
    assert (t[1:][np.diff(id0)>0]-t[:-1][np.diff(id0)>0]>=205).all()
    result=dict(x=x.reshape(len(x),-1),design=a.astype(int),unit=id0,action=issued,strict=inside)
    if labels:
        z=pack('y')
        np.testing.assert_array_equal(z['selected'],issued)
        np.testing.assert_array_equal(z['flags'],a[np.arange(len(t)),z['cue'][id0]])
        assert z['status'].tolist()==['usable']*6
        result.update(cue=z['cue'],y=z['flags'].astype(int))
    return result


def inspect(f):
    with f.open('rb')as h:return file_digest(h,'sha256').hexdigest()


def input_hash(g):
    paths=[p for r in (VIEW,TRACE)for p in r.glob(g+'-*/*')if p.is_file()]
    if 'R10_RECEIPTS'in os.environ:
        all_files={}
        for code in [f'BCI-Views-{g}-380','BCI-Selections-Out-428']:
            d=Path(os.environ['R10_RECEIPTS'])/code
            meta=json.loads(d.with_suffix('.json').read_text())
            state=json.loads(d.with_suffix('.reassembled').read_text())
            assert state['verified_volumes']==len(meta['groups'])and state['originals']==meta['files']
            all_files.update({BASE/q['source']:q['sha256']for sub in meta['groups']for q in sub})
        assert all(inspect(f)==all_files[f]for f in paths)
    return dict(panel=g,**digest(paths))


def confirm(write=False):
    z=[input_hash(g)for g in PANELS]
    if not write:
        assert z==pd.read_csv(ROOT/'results/S749/inputs.csv').to_dict('records')
        return
    df=[];ids=[]
    for job,files in tasks():
        g,i,v,c=job
        for phase in ('Train','Test'):
            for item in files[phase]:
                a=read(item,True);ids.append((item[2],phase))
                df.append(dict(panel=g,phase=phase,layout=c,files=1,commands=6,
                      flashes=len(a['x']),stimulus_only=sum(a['strict']),
                      hits=int(sum(a['cue']==a['action']))))
    q=pd.DataFrame(df).groupby(['panel','phase','layout']).sum().reset_index()
    ref=pd.read_csv(ROOT/'results/S416/timing.csv')
    for r in q.itertuples():
        u=ref[(ref.g==r.panel)&(ref.phase==r.phase)&(ref.condition==r.layout)].iloc[0]
        assert r.commands==u.n==u.valid and abs(r.hits/r.commands-u.correct_fraction)<1e-8
    assert len(ids)==548 and len(set(k for k,h in ids))==len(ids)
    tab(749,'inputs',z);tab(749,'checks',q.to_dict('records'))
    print(q.to_string(index=False))


def features(train,test,strict):
    def use(a):return a['strict']if strict else np.ones(len(a['x']),bool)
    x,y=[np.concatenate([a[t][use(a)]for a in train])for t in ['x','y']]
    fitted=head(moments(x,y))
    alarms=[];decisions=[];indices=[];scaled=[]
    for a in test:
        raw=margin(fitted,a['x'])
        support0=[];freq=[];shift=[]
        for j in range(6):
            mask=(a['unit']==j)&use(a)
            u=a['design'][mask]
            h=raw[mask]
            s=h@u
            np.testing.assert_allclose(s,(u*h[:,None]).sum(0),rtol=1.e-12,atol=1.e-10)
            support0.append(s);freq.append(u.sum(0));shift.append(np.roll(h,1)@u)
            indices.append(mask.sum())
        z=np.stack(support0);o=a['action']
        diag=support(z,o)
        disagree=1-review(z)[np.arange(len(o)),o]
        duration=np.bincount(a['unit'])
        alarms.append([diag,duration,support(z),disagree,support(freq,o),support(shift,o)])
        decisions.append(review(z));scaled.append(z)
    return np.stack(alarms).transpose(1,0,2),np.stack(decisions),np.stack(scaled),np.array(indices)


def one(task):
    job,items=task
    train=[read(f,True)for f in items['Train']]
    test=[read(f,False)for f in items['Test']]
    v=[features(train,test,b)for b in [False,True]]
    risk,act,z,counts=map(np.stack,zip(*v))
    assert risk.shape==(2,6,5,6) and act.shape==(2,5,6,72)
    save(filename(job),modes=MODES,names=NAMES,risk=risk,plans=review(risk),predicted=act,
         evidence=z,nflash=counts,issued=np.stack([u['action']for u in test]))


def seal():
    return digest([filename(job)for job,d in tasks()])


def run():
    confirm()
    with ProcessPoolExecutor(3)as pool:list(pool.map(one,tasks()))
    tab(749,'seal',[seal()]);print(seal())


if __name__=='__main__':
    if sys.argv[1]=='verify':confirm(True)
    else:run()
