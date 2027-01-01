"""S782-783. Precompute feedback predictions without the released target sequence.

The intended-prefix *indices* for the published teacher-forced comparator are
an explicit source of authority, not fed to the self-history decoder.
"""
from itertools import permutations
import numpy as np,pandas as pd
from prior_verify import (ROOT,BASE,tab,receipt,digest,SOURCE,SYMBOLS,selection,save)
from prior_link import (RECORDS,SUMMARY,JOIN)
from prefix_credit import replay,scores,starts,envelope

OUT=BASE/'s782file'
READ=BASE/'s782notes'
MODELS='models'
SEQUENCE=OUT/'ordered.npz'
META=OUT/'links.csv'


def valid():
    receipt()
    for f,tag in [([SOURCE],'seal'),([RECORDS,SUMMARY,JOIN],'readout')]:
        assert digest(f)==pd.read_csv(ROOT/f'results/S781/{tag}.csv').iloc[0].to_dict()


def load():
    valid()
    with np.load(SOURCE)as f:data=dict(f)
    d=selection()
    t=pd.read_csv(JOIN)
    t=t[t.in_model].sort_values('ix').reset_index(drop=True)
    np.testing.assert_array_equal(d.relative_path,t.relative_path)
    np.testing.assert_array_equal(d.trial_number,t.trial_number)
    np.testing.assert_array_equal(data['target'],t.code)
    np.testing.assert_array_equal(data['logged'],t.native_output)
    a=d[['study','study_participant_id','relative_path','session_id','condition','trial_number',
         'calibration_fallback','phrase_length','phrase_is_numeric','train_auc']].copy()
    a['panel']=t.panel;a['full_file']=t.full
    a['canonical']=t.standard==1;a['numeric_consistent']=t.device
    a['coherent']=t.coordinates
    a['person']=d.study_participant_id;a['file']=pd.factorize(d.relative_path,sort=True)[0]
    a['phrase']=pd.factorize(d.intended_phrase,sort=True)[0]
    a['offset']=d.position_in_phrase
    a['row']=np.arange(len(a))
    assert (a.groupby('file')['full_file'].nunique()==1).all()
    assert a.full_file.sum()==3337 and a[a.full_file].file.nunique()==654
    for f,b in a.groupby('file'):
        assert b.phrase_length.nunique()==1 and b.phrase_length.iloc[0]==len(b)
        if b.full_file.all():
            np.testing.assert_array_equal(b.trial_number,np.arange(len(b))+1)
            assert b.numeric_consistent.all()
    return a,data


def seal():return digest([SEQUENCE,META])


def prepare():
    a,z=load()
    OUT.mkdir(exist_ok=True)
    cs=z['contexts'].tolist();bank=z['prior']
    held=a[a.full_file];seq=held.row.to_numpy()
    assert ''in cs
    # Every prefix in the observed table has the necessary ancestors.
    refs=set(cs);assert all((not v or v[:-1]in refs)for v in cs)
    hist=[dict(zip(cs,r))for r in bank]
    p=[];q=[]
    for _,d in held.groupby('file'):
        ids=d.row.to_numpy()
        now=z['neural'][ids];o=z['logged'][ids]
        block=[];mark=[]
        for output in [None,o]:
            val,known=zip(*[replay(now,h,SYMBOLS,output)for h in hist])
            block.append(np.stack(val));mark.append(np.stack(known))
        p.append(np.stack(block));q.append(np.stack(mark))
    p=np.concatenate(p,-1);q=np.concatenate(q,-1)
    assert p.shape==q.shape==(2,25,len(seq))
    a.to_csv(META,index=False)
    save(SEQUENCE,eligible=seq,policy=p,known=q,models=z['models'])
    tab(782,'seal',[seal()])
    print('frozen contexts',p.shape)


def columns(z,ids):
    x=z['neural'][ids];ctx=z['map'][ids]
    s=z['prior'][:,ctx]
    f=(x[None]+s).argmax(-1)
    np.testing.assert_array_equal(f,z['fused'][:,ids])
    np.testing.assert_array_equal(s.argmax(-1),z['only'][:,ids])
    return x,s


def files():
    assert seal()==pd.read_csv(ROOT/'results/S782/seal.csv').iloc[0].to_dict()
    a,z=load()
    with np.load(SEQUENCE)as f:u=dict(f)
    assert u['models'].tolist()==z['models'].tolist()
    mp=np.full(len(a),-1);mp[u['eligible']]=np.arange(len(u['eligible']))
    names=z['models'].tolist();neural=names.index('uniform')
    info=[];held=[];taken=0;enumerated=0;pre=0
    for key,d in a.groupby('file'):
        if not d.full_file.all():continue
        raw=d.row.to_numpy();y=z['target'][raw];o=z['logged'][raw];j=mp[raw]
        assert j.min()>=0
        n=len(d)
        now,ctx=columns(z,raw)
        teacher=z['fused'][:,raw]
        stats,hit=scores(now,ctx,y)
        # Verify every binary assignment matrix with literal enumeration.
        perm=np.asarray(list(permutations(range(n))))
        expected=hit[:,np.arange(n),perm].all(-1).mean(1)
        np.testing.assert_allclose(stats['sham_file'],expected,rtol=0,atol=1.e-13)
        enumerated+=len(perm)*len(names)
        np.testing.assert_array_equal(teacher[neural],now.argmax(-1))
        first=starts(teacher==y)
        for k,v in first.items():np.testing.assert_array_equal(v,stats[k])
        h=d.iloc[0]
        item=dict(panel=h.panel,person=h.person,file=key,n=n,phrase=h.phrase,
            session=h.session_id,condition=h.condition,canonical=int(d.canonical.all()),
            other_calibration=int(d.calibration_fallback.any()),consistent=int(d.coherent.all()),
            numeric=int(d.phrase_is_numeric.any()),auc=h.train_auc)
        # Numeric recorded code only, coordinates assessed independently in S781.
        actual=starts(o==y)
        info.append(dict(**item,head='device',prior='numeric_code',
              match=1.,**{k:float(v)for k,v in actual.items()}))
        only=starts(z['only'][:,raw]==y)
        for i,name in enumerate(names):
            info.append(dict(**item,head='joint'if i!=neural else 'neural',prior=name,
                             match=(teacher[i]==o).mean(),**{k:v[i]for k,v in stats.items()}))
            if i!=neural:
                info.append(dict(**item,head='prior',prior=name,match=(z['only'][i,raw]==o).mean(),
                             **{k:v[i]for k,v in only.items()}))
        for h,typ in enumerate(['self','logged']):
            q=u['policy'][h][:,j];valid=u['known'][h][:,j]
            assert valid[:,0].all()
            available=np.ones_like(valid)
            source=q if h==0 else np.broadcast_to(o,q.shape)
            available[:,1:]=np.logical_and.accumulate(source[:,:-1]==y[:-1],axis=1)
            np.testing.assert_array_equal(q[available],teacher[available])
            assert valid[available].all()
            if h==0:
                taken+=q.size;pre+=int(available.sum())
                for k in ['full','prefix','useful']:
                    np.testing.assert_array_equal(starts(q==y)[k],stats[k])
            limits=envelope(q==y,valid)
            for i,name in enumerate(names):
                if i==neural:continue
                held.append(dict(**item,prior=name,feedback=typ,teacher=stats['symbol'][i],
                     neural=stats['symbol'][neural],resolved=int(valid[i].all()),
                     common=int(available[i].sum()),delta_count=int(np.sum(q[i]!=teacher[i])),
                     **{k:v[i]for k,v in limits.items()}))
    assert len(info)==654*50 and len(held)==654*48
    READ.mkdir(exist_ok=True)
    f=READ/'files.csv';t=READ/'uncertain.csv'
    pd.DataFrame(info).to_csv(f,index=False);pd.DataFrame(held).to_csv(t,index=False)
    # Symbol sensitivity for the full release, not for closing gaps.
    data=[]
    for i,name in enumerate(names):
        for (g,v),d in a.groupby(['panel','person']):
            j=d.row.to_numpy();y=z['target'][j]
            data.append(dict(panel=g,person=v,prior=name,commands=len(j),
                 symbol=(z['fused'][i,j]==y).mean(),logged=(z['logged'][j]==y).mean()))
    out=READ/'released.csv';pd.DataFrame(data).to_csv(out,index=False)
    tab(782,'readout',[digest([f,t,out])])
    tab(783,'check',[dict(files=654,models=25,choices=taken,through_first_error=pre,
           comparisons=654*25,failed_prefix=0,failed_full=0,
           assignment_checks=enumerated,failed_permanent=0)])
    print('verified through first error',pre,'of',taken,'permutations',enumerated)


if __name__=='__main__':
    import sys
    if sys.argv[1]=='prepare':prepare()
    else:
        assert sys.argv[1]=='files'
        files()
