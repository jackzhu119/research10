"""S12: conditional permutation for successive off-axis wrong edges.
No connection across native files. All movement timeouts stay in the denominator.
"""
import hashlib,json,sys
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
from stats_common import describe,holm
R=['cohort','person','session','task','run']
def stieger(archives):
    from validate_mat import read_mat
    a=[]
    for tag,name in [('early','StiegerEvents-V1-4.zip'),('later','StiegerEvents-Later.zip')]:
        path=archives/name
        expected='df4c0e23bfcd44950318eaf22fb48d03c3bc4471ec3bc9916b54d84aaa68de13' if tag=='early' else 'e956621a575e8048f0ae058a33e7fa0b40d78ced66a13b66a147cbe19b43b1f7'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==expected
        d=read_mat(path)
        d=d[d.tasknumber==3].copy().sort_values(['person','session','native_index'])
        d['cohort']='Stieger_'+tag
        d['task']='MI';d['run']=d.runnumber.astype(int);d['native_run']=d.run
        d['Y']=d.targetnumber.astype(int);d['U']=d.targethitnumber.fillna(0).astype(int)
        assert (d.U.eq(0)==d.result.isna()).all() and (d.Y.eq(d.U)==d.result.eq(1)).all()
        g=d.groupby(R)
        assert g.native_index.diff().dropna().eq(1).all() and g.trialnumber.diff().dropna().eq(1).all()
        d['slot']=g.cumcount()+1
        d['continuous']=True
        a.append(d[R+['Y','U','slot','continuous','native_run']])
    return pd.concat(a,ignore_index=True)
def forenzo(root,out):
    data=[];proof=[];manifest=[];fingerprints=set()
    for path in sorted(root.glob('P*/*.npz')):
        m=json.loads(path.with_suffix('.json').read_bytes())
        assert hashlib.sha256(path.read_bytes()).hexdigest()==m['cache_sha256']
        assert m['mat_sha256'] not in fingerprints
        fingerprints.add(m['mat_sha256'])
        with np.load(path) as a:
            p,v,k,r=[a[key].item() for key in ['person','session','task','run']]
            label=f'Subject{p:02d}_Session{v}_2D_{k}_R{r:02d}'
            assert label==path.stem==Path(m['name']).stem
            nk=a['native_task'].item() if 'native_task' in a else k
            n=a['native_run'].item() if 'native_run' in a else r
            y,u,res,lat,dur=[a[key] for key in ['Y','U','result','latency','duration']]
            assert np.array_equal(res,np.where(u==0,0,np.where(y==u,1,-1)))
            assert len(y)==m['n'] and (np.diff(lat)>=dur[:-1]).all()
            gaps=np.diff(lat)-dur[:-1]
            # Nominal slack determined without labels or outcome statistics.
            vals,counts=np.unique(gaps,return_counts=True)
            nominal=vals[np.argmax(counts)]
            continuous=np.r_[True,gaps==nominal]
            data.append(pd.DataFrame(dict(person=p,session=v,task=k if k==nk else "unresolved",run=r,native_run=n,Y=y,U=u,slot=np.arange(1,len(y)+1),
                                          continuous=continuous,cohort='Forenzo')))
            manifest.append((p,v,k,r))
            proof.append(dict(source=m['name'],source_zip=m['zip_id'],bytes=m['member_bytes'],sha256=m['mat_sha256'],
                              crc=m['crc'],n=len(y),nominal_slack_ms=nominal,gaps=int(sum(~continuous)),native_run=n,native_task=nk,renumbered=n!=r,conflict=nk!=k))
    proof=pd.DataFrame(proof);proof.to_csv(out/'source.csv',index=False)
    expected=set(product(range(1,26),range(1,4),['MI','OSA','MIOSA','MIOSA1','MIOSA2'],range(1,4)))
    # Actual release, checked at member and native level before comparisons.
    for j in range(1,4):
        expected.remove((9,2,'MIOSA1',j))
        expected.add((9,2,'MIOSA',j+3))
    expected.remove((17,2,'OSA',3))
    expected.add((17,2,'OSA',4))
    assert proof.nominal_slack_ms.eq(4000).all() and proof.gaps.sum()==0
    missing=expected-set(manifest);extra=set(manifest)-expected
    if missing or extra:raise ValueError((len(missing),sorted(missing)[:6],len(extra),sorted(extra)[:6]))
    d=pd.concat(data,ignore_index=True)
    assert not d.duplicated(['person','session','task','native_run','slot']).any()
    return d

def edges(d,lag=1):
    """Return only truly adjacent axis-eligible edges; expectation conditional on the requested target."""
    d=d.sort_values(R+['slot']).reset_index(drop=True).copy()
    assert d.Y.isin([1,2,3,4]).all() and d.U.isin(range(5)).all()
    assert d.groupby(R).slot.diff().dropna().eq(1).all()
    d['axis']=np.where(d.Y<=2,'y','x')
    off=d.U.ne(0)&d.U.le(2).ne(d.Y.le(2))
    d['plus']=(off&d.U.isin([1,3])).astype(int)
    d['minus']=(off&d.U.isin([2,4])).astype(int)
    d['W']=d.plus-d.minus
    d['err']=d.plus+d.minus
    g=d.groupby(R+['Y'])
    d['n']=g.Y.transform('size')
    for key in ['plus','minus','W','err']:
        d['sum_'+key]=g[key].transform('sum')
    same_run=d.groupby(R).slot.shift(lag).notna()
    ok=same_run & d.axis.eq(d.axis.shift(lag))
    for i in range(lag): ok &= d.continuous.shift(i,fill_value=False)
    j=np.flatnonzero(ok);i=j-lag
    assert np.array_equal(d.loc[i,R].values,d.loc[j,R].values)
    a=d.loc[i].reset_index(drop=True);b=d.loc[j].reset_index(drop=True)
    identical=(a.Y==b.Y).astype(int)
    e=a[R+['native_run','axis','slot']].copy()
    e['repeat']=identical
    e['N']=1
    e['joint']=a.err*b.err
    e['signed_raw']=a.W*b.W
    e['same_raw']=a.plus*b.plus+a.minus*b.minus
    e['opposite_raw']=a.plus*b.minus+a.minus*b.plus
    assert e.signed_raw.eq(e.same_raw-e.opposite_raw).all()
    def expectation(fixed):
        nu,nv=(a.sum_err,b.sum_err) if fixed else (a.n,b.n)
        den=nu*(nv-identical)
        if fixed:assert (den[e.joint.eq(1)]>0).all()
        else:assert den.gt(0).all()
        prob=(a.sum_W*b.sum_W-identical*a.sum_err)/den.replace(0,1)
        return prob*e.joint if fixed else prob
    e['signed_ref']=expectation(False)
    e['conditional_ref']=expectation(True)
    e['K']=e.signed_raw-e.signed_ref
    e['K_fixed']=e.signed_raw-e.conditional_ref
    den=a.n*(b.n-identical)
    e['same_ref']=(a.sum_plus*(b.sum_plus-identical)+a.sum_minus*(b.sum_minus-identical))/den
    e['opposite_ref']=(a.sum_plus*b.sum_minus+a.sum_minus*b.sum_plus)/den
    e['same_excess']=e.same_raw-e.same_ref
    e['opposite_excess']=e.opposite_raw-e.opposite_ref
    np.testing.assert_allclose(e.K,e.same_excess-e.opposite_excess,atol=1e-12)
    e['role']=np.where(((e.task=='MIOSA1')&(e.axis=='x'))|((e.task=='MIOSA2')&(e.axis=='y')),'MI','OSA')
    e.loc[~e.task.isin(['MIOSA1','MIOSA2'])|((e.person==20)&(e.session==3))|((e.person==9)&(e.session==2)),'role']='other'
    return e
def report(e,out):
    rows=[];support=[]
    core=['K','same_excess','same_raw','same_ref','opposite_excess','opposite_raw','opposite_ref','K_fixed','signed_raw','signed_ref']
    def add(name,g,primary=False):
        p=g.groupby('person')[core].mean()*100
        support.append(dict(scope=name,people=len(p),edges=len(g),both_off=int(g.joint.sum()),same=int(g.same_raw.sum()),opposite=int(g.opposite_raw.sum())))
        for k in core:
            rows.append(dict(scope=name,metric=k,primary=primary and k=='K',**describe(p[k])))
    for cohort,d in e.groupby('cohort'):
        add(cohort,d,cohort in ['Stieger_later','Forenzo'])
        for k in ['axis','repeat','session','task']:
            for v,g in d.groupby(k):
                if k=='task' and v=='unresolved':continue
                add(f'{cohort}/{k}={v}',g)
    if 'Forenzo' in e.cohort.unique():
        f=e[e.cohort=='Forenzo']
        add('Forenzo/unrenumbered',f[f.run==f.native_run])
        add('Forenzo/unambiguous',f[f.task!='unresolved'])
        x=f[f.role!='other']
        for role,g in x.groupby('role'):add('Forenzo/role='+role,g)
        levels=x.groupby(['person','role','axis']).K.mean().unstack()
        assert levels.shape==(50,2) and not levels.isna().any().any()
        roles=levels.mean(axis=1).unstack()*100
        rows.append(dict(scope='Forenzo/MI_minus_OSA_role',metric='K',primary=True,**describe(roles.MI-roles.OSA)))
    a=pd.DataFrame(rows)
    if a.primary.sum()==3:a.loc[a.primary,'holm']=holm(a.loc[a.primary,'p'])
    a.to_csv(out/'estimates.csv',index=False)
    pd.DataFrame(support).to_csv(out/'support.csv',index=False)
    print(a[a.primary|((~a.scope.str.contains('/'))&a.metric.isin(['K','K_fixed','same_excess']))][['scope','metric','estimate','lo','hi','positive','holm' if 'holm' in a else 'p']].round(4).to_string(index=False))

if __name__=='__main__':
    archives,root,out=map(Path,sys.argv[1:4]);out.mkdir(exist_ok=True,parents=True)
    s=stieger(archives)
    f=forenzo(root,out)
    d=pd.concat([s,f],ignore_index=True)
    print(d.groupby('cohort').size())
    e=edges(d)
    report(e,out)
