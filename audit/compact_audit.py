"""S705 audit. Test the envelope on all retained decisions regardless of status."""
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from first_order import BASE,ROOT,tab
from rotation_decomposition import save
from typing_packets import digest
from rounding_margin import bank_score,radius
from portable_masks import MaskBank
import digital_lock as legacy
from digital_score import checked
import prefix_masks as study

OUT=BASE/'s705bounds'
TYPES=[np.float32,np.float16]


def series(panel,k,h,m,bank,tags,x,ref):
    fp=MaskBank.restore(bank.serialize())
    assert fp.packed.dtype==np.float64
    a=np.stack([fp.score(data,s)for data,s in zip(x,tags)])
    np.testing.assert_allclose(a,ref,atol=1.e-12,rtol=0)
    np.testing.assert_array_equal(a>0,ref>0)
    summary=[];records={}
    for dt in TYPES:
        low=fp.compact(dt)
        buf=low.serialize()
        b=MaskBank.restore(buf)
        assert np.all(np.abs(fp.packed-b.packed.astype(float))<=radius(b.packed))
        # Only the rounded state is present in bank_score. The float64
        # reference and differences are introduced after all predictions.
        score,envelope,cert=[np.stack(z)for z in zip(*(bank_score(b,data,s)for data,s in zip(x,tags)))]
        np.testing.assert_array_equal(score,np.stack([b.score(data,s)for data,s in zip(x,tags)]))
        change=(score>0)!=(a>0)
        error=abs(score-a)
        ok=np.isfinite(envelope)
        assert np.isfinite(error).all()and not np.isnan(envelope).any()
        assert (envelope>0).all()
        key=np.dtype(dt).name
        records[key+'_score']=score
        records[key+'_bound']=envelope
        records[key+'_original']=a
        org=sum(fp.coefficients(t).nbytes for t in tags)
        size=sum(b.coefficients(t).nbytes for t in tags)
        summary.append(dict(dataset=panel,head=h,missing=m,precision=key,people=1,decisions=a.size,
               masks=len(tags),original_bytes=org,weight_bytes=size,bank_bytes_all_masks=len(buf),
               changed=int(change.sum()),indeterminate=int((~cert).sum()),stable=int(cert.sum()),
               nonfinite=int((~ok).sum()),wrong_stable=int((cert&change).sum()),
               exceed=int((error>envelope).sum()),max_error=error.max(),max_fraction=(error/envelope).max(),
               max_excess=np.maximum(0,error-envelope).max()))
    save(OUT/f'{panel}-{k}-{h}-{m}.npz',**records)
    return summary


def old(job):
    panel,k=job
    x=legacy.subject(k)['direct']
    rows=[]
    with np.load(legacy.FALL/(k+'.npz'))as f:
        assert f['heads'].tolist()==list(legacy.HEADS)and f['methods'][0]=='bank'
        for j,h in enumerate(legacy.HEADS):
            b=legacy.Bank.restore((legacy.BANK/f'{k}-{h}.npz').read_bytes())
            assert b.kind==h and b.anchor is None
            portable=MaskBank(h,legacy.CHANNELS,legacy.TAGS,b.coefficients.ravel())
            rows.extend(series(panel,k,h,1,portable,legacy.TAGS,x,f['scores'][j,:,0]))
    return rows


def new(i):
    rows=[];r=study.read(i)
    with np.load(study.name(study.OUT,i))as a:
        for h in study.HEADS:
            bank=MaskBank.restore(study.filename(i,h).read_bytes())
            assert bank.kind==h and bank.sites==study.NAMES
            for m,tags in study.KEEP.items():
                d=len(tags[0])-1
                inputs=r[f'direct{m}'][1:].transpose(1,0,2,3,4).reshape(len(tags),40,d,d)
                rows.extend(series('Shin2017A',i,h,m,bank,tags,inputs,a[f'{h}{m}'][0]))
    return rows


def table(rows,key):
    a=pd.DataFrame(rows)
    groups=['dataset','head','missing','precision']
    reduce={k:'sum'for k in 'people decisions changed indeterminate stable nonfinite wrong_stable exceed'.split()}
    reduce.update({k:'max'for k in 'max_error max_fraction max_excess'.split()})
    size='masks original_bytes weight_bytes bank_bytes_all_masks'.split()
    reduce.update({k:'first'for k in size})
    g=a.groupby(groups)
    assert all((g[c].nunique()==1).all()for c in size)
    u=g.agg(reduce).reset_index()
    assert np.all(u.stable+u.indeterminate==u.decisions)
    u['certified_fraction']=u.stable/u.decisions
    tab(705,key,u)
    files=[p for p in OUT.glob('*.npz')if p.name.startswith('Shin2017A-')==(key=='transport')]
    assert len(files)*2==len(a)
    tab(705,key+'_seal',[digest(files)])
    n=258258 if key=='original'else 104400
    assert (u.groupby('precision').decisions.sum()==n).all()
    print(u.groupby(['head','precision'])[['decisions','changed','stable','wrong_stable','exceed']].sum().to_string())
    if u.wrong_stable.sum()or u.exceed.sum():raise ArithmeticError('Mismatch in stability audit')


def main(mode):
    if mode=='original':
        jobs=[]
        for panel in legacy.PANEL:
            checked(panel,676);legacy.seal_check(panel)
            jobs.extend((panel,k)for _,k in legacy.roster(panel))
        assert len(jobs)==121
        fn=old
    elif mode=='transport':
        study.confirm();study.verify()
        jobs=study.IDS;fn=new
    else:raise ValueError(mode)
    with ProcessPoolExecutor(4)as pool:
        a=[v for t in pool.map(fn,jobs)for v in t]
    table(a,mode)


if __name__=='__main__':main(sys.argv[1])
