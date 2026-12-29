"""S623 and S624. All-candidate forecasts. The evaluation script is separate."""
from pathlib import Path
import json,sys
import numpy as np,pandas as pd
from keyboard_windows import K,Z,KEYS,PILOT,GRID,join,BASE,source_eye,source_won,save
from first_order import ROOT,tab
from typing_packets import digest
from prefix_votes import check_grid
from vote_audit import audit
from flash_certificate import score
from likelihood_inputs import train

STUDY={'eye':623,'won':624}
DIR={'eye':K,'won':Z}
PRED={'eye':BASE/'s623pred','won':BASE/'s624pred','step':BASE/'s624step'}
VIEW={'eye':K,'won':Z,'step':Z}


def people(s):
    return range(1,32 if s=='eye'else 56)


def visitmap(s):
    table=source_eye()if s=='eye'else source_won()[1]
    return {int(i):sorted(map(int,u.visit.unique()))for i,u in table.groupby('i')}


def read(f):
    with np.load(f,allow_pickle=False)as z:
        return dict(z)


def material(d,k):
    q=read(d/'input'/k)
    assert set(q)=={'train','trial','local','design','calibration'}|({'codes'}if d==Z else set())
    assert q['train'].sum()==len(q['calibration'])
    return q


def flashroles(q):
    a=q['design'][q['train']]
    y=q['calibration']
    return a[np.arange(len(a)),:,y]


def predict(s,q,w,b=0.,x=None):
    test=~q['train']
    if x is None:x=q['local']
    v=x[test]@w+b
    a=q['design'][test]
    results=[]
    for l,r in zip(a,v):
        z=audit(l,r);check=score(l,r)
        np.testing.assert_allclose(z.flash[0,0],check['auc'],atol=1e-14)
        np.testing.assert_array_equal(z.twice_inversions[0,0],check['loss2'])
        np.testing.assert_allclose(z.votes[0,0],check['raw']-check['raw'].mean(),atol=1e-10)
        assert z.ties_changed==0 and z.max_margin_error<1e-9 and z.max_posterior_error<1e-9
        assert (z.candidate==z.candidate[0]).all()and (z.winners==z.winners[0]).all()
        results.append(dict(flash=z.flash[:,0],rank=z.rank,credit=z.winners[0,0],
                    candidate=z.candidate[0,0],errors=z.twice_inversions[:,0],
                    radius2=z.radius2,raw_bound=check['bound_sum'],m=check['m'],
                    distinct=z.unique_masks,energy=z.energy[:,0],margin_error=z.max_margin_error,
                    probability_error=z.max_posterior_error,changed=z.ties_changed,
                    grouped_error=z.max_group_error,direct_error=z.direct_error))
    out={k:np.stack([p[k]for p in results])for k in results[0]}
    out.update(scores=v,weight=w,bias=b)
    if s!='eye':
        c=q['codes'][test]
        np.testing.assert_array_equal(a,GRID[c])
        prefix=check_grid(v,c)
        np.testing.assert_allclose(out['flash'],prefix['flash'][:,-1],atol=1e-14)
        np.testing.assert_array_equal(out['credit'],prefix['credit'][:,-1])
        assert not prefix['changed'].any()and prefix['margin_error'].max()<1e-9
        out.update({'prefix_'+k:x for k,x in prefix.items()})
    return out


def run_one(s,i,visits):
    d=DIR[s]
    q={join(s,i,v):material(d,join(s,i,v))for v in visits}
    cal=[f for f in q.values()if np.any(f['train'])]
    y=np.concatenate([flashroles(f)for f in cal])
    x=np.concatenate([f['local'][f['train']]for f in cal])
    assert len(x)==len(y)==(19 if i==8 else 20)if s=='eye'else len(x)==len(y)==10
    w=train(x,y)
    for k,f in q.items():
        if f['train'].all():continue
        out=PRED[s]/k
        if not out.exists():save(out,**predict(s,f,w))
    print('sealed inputs',s,i,len(visits),flush=True)


def inventory(s,write=False):
    d=VIEW[s]
    which='won'if s=='step'else s
    names=[join(which,i,v)for i,vs in visitmap(which).items()for v in vs]
    tests=[n for n in names if which=='eye'or int(n[-6:-4])>=8]
    assert len(tests)==(63 if s=='eye'else 220)
    groups={'input':[d/'input'/k for k in names],'labels':[d/'scoring'/k for k in tests],
            'meta':[d/'meta'/(k+'.json')for k in names],'all_candidates':[PRED[s]/k for k in tests]}
    if which=='won':groups['whole_run']=[d/'secondary'/k for k in names]
    ids=[dict(view=k,**digest(v))for k,v in groups.items()]
    tag='seal'if s!='step'else 'step_seal'
    if write:tab(STUDY[which],tag,ids)
    else:assert ids==pd.read_csv(ROOT/f'results/S{STUDY[which]}/{tag}.csv').to_dict(orient='records')
    return tests


if __name__=='__main__':
    s=sys.argv[1]
    if sys.argv[2]=='seal':inventory(s,True)
    else:
        lo,hi=map(int,sys.argv[2].split('-'))
        for i,visits in visitmap(s).items():
            if lo<=i<=hi:run_one(s,i,visits)
