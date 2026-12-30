"""Run once before cross-validation. Inputs contain no targets or EEG.
NPZ format: design [rows,keys] 0/1, command [rows] with globally unique
IDs per command, fold [rows] current allocation. Optional coarser unit [rows].
Optional onset [rows] in samples, plus --width in samples, and stream [rows]
when recording clocks restart. Include filter support in the supplied spans.
The output contains aggregate risks only. Optional export has private fold IDs.
"""
import argparse,json
from pathlib import Path
import numpy as np
from bci_audit_cli import labels,support,_unite,_broken
from safe_epochs import group,allocate,audit as edges_audit
from fold_expectation import audit as assess
from role_exposure import incidence


def groups(q):
    order=np.argsort(q,kind='stable')
    return np.split(order,np.flatnonzero(q[order][1:]!=q[order][:-1])+1)


def measure(a,cmd,f,links,g):
    n=len(a);k=a.shape[1]
    totals=dict(full_rows=0.,floor=0.,ceiling=0.,unique=0.,recover=0.,
                pairs=0,twice=0,twice_forced=0,omitted=0)
    examples=groups(cmd)
    single=0;identifiable=0
    for ix in examples:
        x=a[ix]
        z,q=assess(x,f[ix])
        totals['full_rows']+=q['forced'].sum()
        totals['floor']+=q['forced'].min()
        totals['ceiling']+=q['forced'].max()
        totals['unique']+=q['unique_key'].sum()
        totals['recover']+=len(ix)*z['key_credit']
        totals['pairs']+=int(q['pairs'].sum())
        totals['twice']+=int(q['twice'].sum())
        totals['twice_forced']+=int(q['twice_forced'].sum())
        totals['omitted']+=int(z['keys_without_pairs'])
        single+=int(np.ptp(x.sum(1))==0)
        identifiable+=len(np.unique(x.T,axis=0))
    den=totals['pairs']
    detail=edges_audit(f,links)if links is not None else {}
    return dict(rows=n,commands=len(examples),options=k,
        complete_key_fraction=identifiable/(len(examples)*k),equal_size_commands=single,
        split_commands=_broken(cmd,f),split_groups=_broken(g,f),
        crossed_overlaps=detail.get('crossing'),exposed_rows=detail.get('exposed'),
        forced_mean=float(totals['full_rows'])/(k*n),
        forced_min=float(totals['floor'])/n,forced_max=float(totals['ceiling'])/n,
        unique_key_given_training=float(totals['unique'])/(k*n),
        key_credit_given_training=float(totals['recover'])/n,
        noncomparables=totals['omitted'],mean_pairs=den/k,
        auc_optimal=None if not den else totals['twice']/(2*den),
        auc_forced=None if not den else totals['twice_forced']/(2*den),
        sizes=np.unique(f,return_counts=True)[1].tolist())


def screen(data,width=None,folds=5,seed=640):
    required={'design','command','fold'}
    optional={'onset','stream','unit'}
    if not required<=set(data)or set(data)-required-optional:
        raise ValueError('Export only design, command, fold and optional onset, stream or unit')
    x=incidence(data['design']);n=len(x)
    cmd=labels(data['command'],n)
    f=labels(data['fold'],n)
    if len(np.unique(f))<2:raise ValueError('At least two observed folds')
    if not isinstance(folds,(int,np.integer))or folds<2:raise ValueError('fold count')
    if ('onset'in data)!=(width is not None)or('stream'in data and width is None):
        raise ValueError('Sample onsets and width are required together')
    e=None
    if width is not None:
        t=labels(data['onset'],n)
        e=support(t,width,data.get('stream'))
    g=group(n,e)if e is not None else np.arange(n)
    g=_unite(g,cmd)
    if 'unit'in data:g=_unite(g,labels(data['unit'],n))
    before=measure(x,cmd,f,e,g)
    result=dict(existing=before,components=len(np.unique(g)),proposed=None,
        assumptions='Uniform physical keys. Labeled training roles and row memberships available within commands. Pair-weighted AUC.',
        limits='Protects supplied commands, units and known sample spans only. Check repeated prompts, session effects, filtering and future information separately.')
    if result['components']<folds:
        result['reason']='Too few separate groups. No allocation issued.'
        return result,None
    p=allocate(g,folds,seed)
    out=measure(x,cmd,p,e,g)
    if out['split_groups']or out['split_commands']or out['crossed_overlaps']:
        raise ArithmeticError('co-assignment failed')
    if out['equal_size_commands']==out['commands']and out['auc_optimal']is not None:
        if out['auc_optimal']!=.5:raise ArithmeticError('unexpected residual bias')
    result['proposed']=out
    return result,p


def run():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path)
    p.add_argument('--width',type=int)
    p.add_argument('--folds',type=int,default=5)
    p.add_argument('--seed',type=int,default=640)
    p.add_argument('--out',type=Path,help='private output NPZ with the fold assignment only; refuses overwrite')
    a=p.parse_args()
    with np.load(a.input,allow_pickle=False)as v:
        result,f=screen(v,a.width,a.folds,a.seed)
    if a.out and f is not None:
        with a.out.open('xb')as out:np.savez_compressed(out,fold=f)
    print(json.dumps(result,allow_nan=False,indent=2,sort_keys=True))

if __name__=='__main__':run()
