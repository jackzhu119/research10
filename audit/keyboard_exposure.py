"""S636. Held flash label exposure. Original vs constrained repairs.
No subject identity, text, desired label, EEG or event clock is read.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from first_order import BASE,ROOT,tab
from checker_repair import checker
from keyboard_windows import GRID
from keyboard_repair import key
from typing_packets import digest
from role_exposure import exact,quota,pair_risk
from rotation_decomposition import save

BOARDS=BASE/'s632sol'
OUT=BASE/'s636access'
H=.2


def inputs():
    paths=sorted(BOARDS.glob('*.npz'))
    assert len(paths)==40
    assert digest(paths+[BOARDS/'boards.csv'])==pd.read_csv(ROOT/'results/S632/proof.csv').iloc[0].to_dict()
    for p in paths:
        with np.load(p)as r:
            assert key(r['source'])==p.stem
            for t in ('source','edits','timing'):
                yield p.stem,t,r[t]
    yield 'direct','checker',checker()
    yield 'rectangular','won',np.tile(GRID,(15,1))


def run(item):
    tag,method,b=item
    cols=b.shape[1]
    x=exact(b,H)
    verify=pair_risk(b,H)
    np.testing.assert_allclose(x['rivals'],verify['rivals'],atol=1.e-300,rtol=1.e-11)
    assert (x['unresolved']<=verify['unresolved_upper']+1.e-12).all()
    assert (b.reshape(-1,6,cols).sum(1)==1).all() and np.all(b.sum(1)==6)
    assert (x['forced']+1.e-9>=np.maximum(quota(H,6),x['same_mask'])).all()
    assert (x['key_credit']<=x['ideal']+1.e-10).all()
    # Keeping commands intact, without any non-uniform key prior, no row is forced.
    assert np.all((b.sum(1)>0)&(b.sum(1)<cols))
    f=OUT/(tag+'_'+method+'.npz')
    save(f,**x)
    return dict(key=tag,board=method,rows=len(b),masks=len(np.unique(b,axis=0)),
           q=H,key_blocked=1./cols,forced_blocked=0.,single_partition=quota(H,6),
           worst_forced=x['forced'].min(),worst_credit=x['key_credit'].min(),
           upper_union=verify['unresolved_upper'].mean(),
           **{k:v.mean()for k,v in x.items()})


def seal(write=False):
    a=sorted(OUT.glob('*.npz'))
    assert len(a)==122
    v=digest(a)
    if write:tab(636,'seal',[v])
    else:assert v==pd.read_csv(ROOT/'results/S636/seal.csv').iloc[0].to_dict()


def control():
    # Independent enumeration by random physical splits. Compare held labels
    # by directly filtering visible rows, for a cyclic sequence of true keys.
    rng=np.random.default_rng(636)
    rows=[]
    for tag,m,b in inputs():
        if m not in ('source','checker','won'):continue
        if m=='source'and rows:continue
        with np.load(OUT/(tag+'_'+m+'.npz'))as zz:pred={k:t.mean()for k,t in zz.items()}
        c=0;bad=0;total=0;credit=0
        trials=36000
        for y in np.arange(trials)%36:
            v=rng.random(len(b))>=H
            if v.all():continue
            choices=(b[v]==b[v,y,None]).all(0)
            x=b[~v][:,choices]
            # Check every admissible role on every withheld row.
            bad+=np.sum(x.min(1)!=x.max(1))
            total+=len(x);c+=1
            credit+=1./int(choices.sum())
        rows.append(dict(board=m,draws=trials,positive_holdout=c,hidden=total,
                 observed_forced=1-bad/total,expected_forced=pred['forced'],
                 observed_credit=credit/c,expected_credit=pred['key_credit']))
    tab(636,'check',rows)


def main(workers):
    OUT.mkdir(exist_ok=True)
    jobs=list(inputs())
    with ProcessPoolExecutor(workers)as p:
        records=[]
        for i,r in enumerate(p.map(run,jobs)):
            records.append(r)
            if i%20==19:print('completed',i+1,flush=True)
    seal(True)
    d=pd.DataFrame(records)
    tab(636,'by_design',d)
    q=d.groupby('board').mean(numeric_only=True)
    q.insert(0,'layouts',d.groupby('board').size())
    tab(636,'expected',q.reset_index())
    print(q[['layouts','masks','ideal','same_mask','single_partition','forced','key_credit','unique','rivals']].round(7).to_string())
    control()

if __name__=='__main__':main(int(sys.argv[1]))
