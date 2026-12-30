"""Reusable reader for rounded-model audits. No model selection or new labels."""
from pathlib import Path
from functools import lru_cache
import numpy as np,pandas as pd
from first_order import BASE,ROOT,tab
from typing_packets import digest
from portable_masks import MaskBank
import digital_lock as legacy
from digital_score import checked
import prefix_masks as study

OLD=BASE/'s705bounds'
NEW=BASE/'s710bounds'
PREC=('float16','float32')


def subjects():
    for g in legacy.PANEL:
        for _,k in legacy.roster(g):
            for h in legacy.HEADS:yield g,k,h,1
    for i in study.IDS:
        for h in study.HEADS:
            for m in (1,2):yield 'Shin2017A',str(i),h,m


def file(job,base=OLD):
    return base/('%s-%s-%s-%d.npz'%job)


def verify():
    for g in legacy.PANEL:checked(g,676);legacy.seal_check(g)
    study.confirm();study.verify()
    for u,name in [(False,'original'),(True,'transport')]:
        paths=[file(job)for job in subjects()if (job[0]=='Shin2017A')==u]
        assert digest(paths)==pd.read_csv(ROOT/f'results/S705/{name}_seal.csv').iloc[0].to_dict()


@lru_cache(4)
def models(job):
    g,k,h,m=job
    if g=='Shin2017A':
        bank=MaskBank.restore(study.filename(int(k),h).read_bytes())
        tags=study.KEEP[m];d=len(tags[0])-1
        x=study.read(int(k))[f'direct{m}'][1:].transpose(1,0,2,3,4).reshape(len(tags),40,d,d)
    else:
        b=legacy.Bank.restore((legacy.BANK/f'{k}-{h}.npz').read_bytes())
        assert b.kind==h and b.anchor is None
        tags=legacy.TAGS;bank=MaskBank(h,legacy.CHANNELS,tags,b.coefficients.ravel())
        x=legacy.subject(k)['direct']
    assert bank.kind==h and bank.packed.dtype==np.float64 and x.dtype==np.float64
    return bank,tags,x


def select(new=False):
    """Every changed sign, all binary32 unknowns, closest stable by two criteria."""
    chosen={};near={}
    for job in sorted(subjects()):
        panel,k,h,m=job
        with np.load(file(job))as z:
            for p in PREC:
                y=z[p+'_original'];a=z[p+'_score'];margin=z[p+'_bound']
                if new:
                    with np.load(file(job,NEW))as r:margin=r[p+'_bound']
                change=(a>0)!=(y>0)
                ok=np.abs(a)>margin
                group=panel,h,m,p
                def add(i,j,lab):
                    chosen.setdefault((job,p,int(i),int(j)),[]).append(lab)
                if not new:
                    for i,j in np.stack(np.where(change)).T:add(i,j,'changed')
                    if p=='float32':
                        for i,j in np.stack(np.where(~ok)).T:add(i,j,'unknown32')
                if ok.any():
                    for tag,criterion in [('score',abs(a)),('gap',abs(a)-margin)]:
                        hit=np.where(ok,criterion,np.inf)
                        i,j=map(int,np.unravel_index(hit.argmin(),hit.shape))
                        value=(float(hit[i,j]),job,p,i,j)
                        key=(group,tag)
                        near[key]=min(near.get(key,value),value)
    for (group,tag),(_,job,p,i,j)in near.items():
        chosen.setdefault((job,p,i,j),[]).append(tag)
    return [(key,tuple(value))for key,value in sorted(chosen.items())]
