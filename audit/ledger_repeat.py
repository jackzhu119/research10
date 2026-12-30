"""S674: calibration margins held fixed across repeated partition draws.
One original and 128 new assignments for every file. People are the unit.
"""
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np,pandas as pd
from count_ledger import Ledger
from ledger_test import read,reference,METHODS,stats,finish
from phase_transfer import BASE,ROOT,SRC,LOCK,CONFIG,check,digest,tab

P=['Lee','rc','cb','comb']
DIR=BASE/'s674plans'
COUNT=128


def data(g):
    n,k,R,U=CONFIG[g]
    with np.load(SRC/(g+'.npz'))as a:
        person=a['person']
        y=a['design'][np.arange(len(person)),:,a['target']].astype(int)
    with np.load(LOCK/(g+'.npz'))as a:
        np.testing.assert_array_equal(person,a['person'])
        h,x,f=a['source_id'],a['margin'],a['fold']
    for j in np.unique(h):
        mask=h==j
        assert len(np.unique(person[mask]))==1 and mask.sum()==U
        assert (y[mask].reshape(-1,n).sum(1)==k).all()
        yield g,int(j),person[mask][0],y[mask].ravel(),x[mask].ravel(),f[mask].ravel()


def test(task):
    g,j,i,y,x,f=task
    path=DIR/f'{g}_{j:03d}.csv'
    if path.exists():
        v=pd.read_csv(path)
        assert len(v)==(COUNT+1)*4 and (v.person==i).all()
        return path
    n,k,R,U=CONFIG[g]
    ref=reference(y,x)
    assert len(y)==n*R*U and (np.bincount(f)*5==len(y)).all()
    c=np.arange(len(y))//n
    rows=[]
    assignment=np.arange(len(y))%5
    for plan in range(COUNT+1):
        if plan:
            rng=np.random.default_rng([674,P.index(g),j,plan])
            u=rng.permutation(assignment)
        else:u=f
        a=Ledger(y,u,c,n,k,'fixed')
        result=read(a,x)
        for o,v in result.items():
            rows.append(dict(panel=g,file=j,person=i,draw=plan,overlay=o,target=ref,**v))
    path.parent.mkdir(exist_ok=True,parents=True)
    p=path.with_suffix('.part')
    pd.DataFrame(rows).to_csv(p,index=False)
    p.replace(path)
    return path


def prepare(workers):
    tasks=[]
    for g in P:
        check(SRC/(g+'.npz'),648,'panel',g)
        check(LOCK/(g+'.npz'),660,'panel',g)
        tasks.extend(data(g))
    assert len(tasks)==170
    with ProcessPoolExecutor(max_workers=workers)as pool:files=list(pool.map(test,tasks))
    assert len(set(files))==len(tasks)
    tab(674,'seal',[dict(panel=g,**digest([p for p in files if p.name.startswith(g+'_')]))for g in P])


def main():
    files=[]
    for g in P:
        ref=pd.read_csv(ROOT/'results/S674/seal.csv').set_index('panel').loc[g]
        a=list(DIR.glob(g+'_*.csv'))
        assert digest(a)==ref.to_dict()
        files+=a
    t=pd.concat([pd.read_csv(p,float_precision='round_trip')for p in files],ignore_index=True)
    t['source']=np.where(t.draw==0,'previous','randomized')
    assert len(t)==170*4*(COUNT+1)
    rows=[];support=[];pri=[];relative=[]
    for (g,arm,o),v in t.groupby(['panel','source','overlay']):
        valid=v.status=='supported'
        if o=='priority':
            support.append(dict(panel=g,source=arm,people=v.person.nunique(),records=v.file.nunique(),
                assignments=len(v),unsupported=int((~valid).sum()),pairs=v.plain_pairs.sum(),unforced_pairs=v.omit_pairs.sum(),
                within_pairs=v.within_pairs.sum(),matched_pairs=(v.within_pairs+v.between_pairs).sum()))
        z=v.loc[valid].copy()
        if not len(z):continue
        if o=='quota':
            assert (z.estimate==.5).all()
            continue
        # Every published error comparison uses identical file x plan pairs.
        if not np.isfinite(z[METHODS].to_numpy()).all():raise ValueError('Missing supported estimator')
        dif=z[METHODS].sub(z.target,axis=0)
        who=z.person
        me=dif.groupby(who).mean()
        ae=dif.abs().groupby(who).mean()
        se=(dif**2).groupby(who).mean()
        for m in METHODS:
            x=stats(me[m],674)
            rows.append(dict(panel=g,source=arm,overlay=o,method=m,n=len(me),draws=len(z),target=z.target.groupby(who).mean().mean(),
                        reported=z[m].groupby(who).mean().mean(),error=x['mean'],lo=x['lo'],hi=x['hi'],
                        mae=ae[m].mean(),mse=se[m].mean(),rmse=se[m].mean()**.5))
        if arm=='randomized'and o=='priority':
            assert len(ae)==(52 if g=='Lee'else 11)
            for m in METHODS:
                if m=='estimate':continue
                r=dict(panel=g,reference=m,mae=ae.estimate.mean(),baseline=ae[m].mean(),**stats(ae[m]-ae.estimate,674))
                if m=='omit':pri.append(r)
                relative.append({k:v for k,v in r.items()if k!='p_sign'})
    assert len(pri)==4
    finish(674,pri)
    tab(674,'estimates',rows);tab(674,'support',support);tab(674,'comparisons',relative)


if __name__=='__main__':
    if sys.argv[1]=='lock':prepare(int(sys.argv[2]))
    elif sys.argv[1]=='read':main()
    else:raise ValueError()
