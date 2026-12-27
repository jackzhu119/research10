"""Run python Verify.py with NumPy. The bundle can be relocated anywhere.

Overview.csv contains fractions, not percentages. S476 replaces all the
held waveforms with white noise while retaining the actual schedule in one
arm and independent samples in the other. S477 reflects real repeats about
each stimulus mean. Noise draws and hardware conditions are paired, not
extra participants. Counts in Controls are aggregated by anonymous cluster.
The analysis fixes trained models. It does not retrain on private EEG.
"""
import csv
import hashlib
import math
from pathlib import Path
import subprocess
import sys

import numpy as np


def require(ok, why):
    if not ok:
        raise ValueError(why)


def near(a,b):
    require(math.isclose(float(a),float(b),abs_tol=1.e-10,rel_tol=1.e-9),(a,b))


def read(path):
    with path.open(newline='',encoding='utf-8') as f:
        return list(csv.DictReader(f))


def one(rows,**keys):
    v,=[x for x in rows if all(x[k]==value for k,value in keys.items())]
    return v


def signed(d):
    a=int(np.sum(d>1.e-12))
    b=int(np.sum(d< -1.e-12))
    p=min(1.,sum(math.comb(a+b,i)for i in range(min(a,b)+1))*2.0**(1-a-b))
    return a,b,p


def assess(d,row,I):
    # Opposite array orientation to the study implementation.
    unit=np.mean(d,axis=0)
    means=d.mean(axis=1)
    near(means.mean(),row['estimate'])
    near(means.min(),row['draw_min'])
    near(means.max(),row['draw_max'])
    v=unit[I].mean(axis=1)
    for k,x in zip(('ci025','ci975'),np.percentile(v,[2.5,97.5])):near(x,row[k])
    if 'p' in row:
        a,b,p=signed(unit)
        near(a,row['pos'])
        near(b,row['neg'])
        near(len(unit)-a-b,row['tie'])
        require(math.isclose(p,float(row['p']),rel_tol=1.e-9),'sign probability')
        return p


def controls(root):
    overview=read(root/'Overview.csv')
    summary=[]
    for stage,arms in [(476,['clock','disjoint']),(477,['real','reflected','restored'])]:
        w=root/'Controls'/('S%d'%stage)
        primary=read(w/'primary.csv')
        rows=read(w/'accuracy.csv')
        effects=read(w/'effects.csv')
        summaries=read(w/'checks.csv')
        pvals=[]
        for tag in ('LCD','BS','PC','VR'):
            row=one(primary,tag=tag)
            overall=one(overview,tag=tag)
            trials=int(row['n'])
            people=int(row['people'])
            draws=16 if stage==476 else 1
            with np.load(w/(tag+'.npz'),allow_pickle=False)as f:
                require(set(f.files)=={'n','stratum',*arms},'unexpected count table')
                n=f['n']
                g=f['stratum']
                require(n.shape==g.shape==(people,) and n.sum()==trials and np.all(n>0),'unit counts')
                require(len(set(g))==(3 if tag=='LCD' else 1),'strata')
                y={arm:f[arm]/n for arm in arms}
                for arm,u in y.items():
                    require(u.shape==(draws,4,people) and np.all((u>=0)&(u<=1)),'outcome range')
            rng=np.random.default_rng(stage)
            blocks=[]
            for group in np.unique(g):
                idx=np.where(g==group)[0]
                blocks.append(idx[rng.integers(0,len(idx),(10000,len(idx)))])
            I=np.concatenate(blocks,axis=1)
            for j,model in enumerate(['neural','explicit','hidden','whole']):
                for arm in arms:
                    v=one(rows,tag=tag,arm=arm,model=model)
                    assess(y[arm][:,j],v,I)
                    if j<3 and arm!='restored':near(v['estimate'],overall[arm+'_'+model])
                diff=y[arms[0]][:,j]-y[arms[1]][:,j]
                p=assess(diff,one(effects,tag=tag,model=model),I)
                if model=='hidden':
                    assess(diff,row,I)
                    pvals.append((p,row))
            if stage==476:
                v=one(summaries,tag=tag,arm='disjoint')
                near(v['hidden_vs_neural'],0)
                near(v['edges'],0)
                near(v['decisions'],draws*trials)
                near(v['nodes_different_from_design_reference'],0)
            else:
                v=one(summaries,tag=tag,arm='reflected')
                near(v['hidden_vs_neural'],0)
                near(v['neural_changed_vs_first_arm'],0)
                near(v['explicit_changed_vs_first_arm'],0)
                near(v['decisions'],trials)
            near(len(n),overall['people'])
            near(trials,overall['decisions'])
            summary.append((stage,tag,float(row['estimate'])))
        prev=0.
        for rank,(p,row) in enumerate(sorted(pvals,key=lambda a:a[0])):
            prev=max(prev,min(1.,(len(pvals)-rank)*p))
            require(math.isclose(prev,float(row['holm']),rel_tol=1.e-9),'Holm adjustment')
    evidence=read(root/'Controls/S477/strict_signs.csv')
    require(sum(int(r['float_inverse_changed_bits']) for r in evidence)==3004,'tie shifts')
    for row in evidence:
        for k in ['float_inverse_changed_nonties','exact_inverse_changed_samples',
                  'inverse_hidden_vs_real','exact_hidden_vs_float']:
            near(row[k],0)
    return summary


def main():
    folder=Path(__file__).resolve().parent
    entries=(folder/'SHA256.txt').read_text(encoding='utf-8').splitlines()
    seen=set()
    for line in entries:
        h,name=line.split('  ',1)
        p=folder/name
        require(name not in seen and p.resolve().is_relative_to(folder) and not p.is_symlink(),'path')
        require(hashlib.sha256(p.read_bytes()).hexdigest()==h,'mismatch in '+name)
        seen.add(name)
    print('Verified',len(entries),'file checksums',flush=True)
    def run(where,*args):
        subprocess.run([sys.executable,'-E','-s','-B',*args],cwd=folder/where,check=True)
    run('Audit','verify.py')
    run('Replay','replay.py')
    for name in ('Audit','Controls'):
        run(name,'-m','unittest','discover','-s','.')
    changes=controls(folder)
    print('Reproduced all paired intervention statistics. Differences in percentage points')
    for stage,tag,d in changes:print('S%d %-4s %+.2f'%(stage,tag,100*d))


if __name__=='__main__':
    main()
