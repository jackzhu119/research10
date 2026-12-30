"""S710 all-layout validation. No adaptive thresholds or outcome filtering."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from directional_margin import checked_score
from rounding_inputs import models,subjects,verify,file,NEW,PREC,tab,digest
from rotation_decomposition import save


def run(job):
    panel,token,head,count=job
    bank,tags,x=models(job);records={};stats=[]
    with np.load(file(job))as archive:
        for p in PREC:
            small=bank.compact(np.dtype(p))
            score,envelope,stable=[np.stack(a)for a in zip(*(checked_score(small,w,names)for w,names in zip(x,tags)))]
            records[p+'_bound']=envelope
            original=archive[p+'_original']
            previous=archive[p+'_bound']
            np.testing.assert_array_equal(archive[p+'_score'],score)
            prior=np.abs(score)>previous
            assert np.all(stable[prior])and np.all(envelope<=previous)and np.all(envelope>=0)
            diff=(score>0)!=(original>0)
            error=np.abs(score-original)
            assert not np.isnan(envelope).any()
            stats.append(dict(dataset=panel,missing=count,head=head,precision=p,people=1,
                decisions=score.size,changed=int(diff.sum()),previous=int(prior.sum()),stable=int(stable.sum()),
                newly_stable=int((stable&~prior).sum()),unresolved=int((~stable).sum()),
                wrong_stable=int((stable&diff).sum()),exceed=int((error>envelope).sum()),
                improved=int((envelope<previous).sum()),nonfinite=int((~np.isfinite(envelope)).sum()),
                max_excess=float(np.maximum(0.,error-envelope).max()),max_fraction=float((error/envelope).max())))
    save(file(job,NEW),**records)
    return stats


def main():
    verify();NEW.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4)as p:results=[r for a in p.map(run,subjects())for r in a]
    df=pd.DataFrame(results)
    g=['dataset','head','missing','precision']
    take={k:('max'if k.startswith('max_')else'sum')for k in df.columns if k not in g}
    t=df.groupby(g).agg(take).reset_index()
    t['stable_fraction']=t.stable/t.decisions
    assert len(t)==24 and (t.groupby('precision').decisions.sum()==362658).all()
    assert not (t.wrong_stable.sum()or t.exceed.sum())
    files=[file(job,NEW)for job in subjects()]
    tab(710,'seal',[digest(files)])
    tab(710,'limits',t)
    print(t.groupby(['precision','head'])[['decisions','changed','previous','stable','newly_stable','unresolved','wrong_stable','exceed']].sum().to_string())
    print('largest error over bound',t.max_fraction.max())


if __name__=='__main__':main()
