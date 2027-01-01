"""S777-778. Isolate real numeric phrases and compare matched donor substitutions."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from terminal_inflation import answers,clk,seal as priorseal,OUT as CURRENT,included
from context_baseline import (fc,PREV,fold,BASE,ROOT,tab,digest,cases,score,save,sel,
        physical,path,verify,ROSTER)
from evidence_rotation import split_max
from prior_device import Bank,windows

OUT=BASE/'s777held'
READ=BASE/'s777read'
PANELS=['J','H','I','M','K','Won']
NAMES=['mode','prior','reordered','joint']
META=['supported','support','seen','trained','vocab','copies','query_correct','matched','swaps']


def integrity():
    clk.check('JHIMK')
    verify()
    for g in 'JHIMK':
        label='S762/eeg_seal'if g=='I'else 'S761/seal'
        assert priorseal(g)==pd.read_csv(ROOT/f'results/{label}.csv').set_index('panel').loc[g].to_dict()
    assert fc.table(PREV)==pd.read_csv(ROOT/'results/S746/seal.csv').to_dict('records')


def raw(g):
    data=[]
    if g=='Won':
        for z in cases():
            if z[0]!=g:continue
            _,i,v,r=z
            y,u=physical(z)
            with np.load(path(z[:3],PREV))as a:
                t=a['answer'][sel(g,r)];o=a['issued'][sel(g,r)]
            assert np.array_equal(y,t[3:]) and np.array_equal(u,o[3:])
            data.append((i,len(data),'fixed',tuple(t),o,score(z)[None],fold(z)))
    else:
        for a in included(g):
            if a['phase']!='Test':continue
            y,_,o=answers(a)
            with np.load(clk.name(a,CURRENT))as q:
                w=q['evidence']
                np.testing.assert_array_equal(q['probability'][:,0],split_max(w))
            data.append((a['person'],a['index'],a['condition'],tuple(y),o,w,None))
    assert len({r[1]for r in data})==len(data)
    assert len({r[5].shape[-1]for r in data})==1
    for i,j,c,y,o,x,f in data:
        k=x.shape[-1];assert x.shape[1]==len(y)==len(o)>=4
        assert min(y)>=0 and max(y)<k and o.min()>=0 and o.max()<k
    return data


def name(g,j):return OUT/('%s-%04d.npz'%(g,j))


def reference(z,q,k):
    # A separate count over literal entries, not the predictive Bank.
    tab=Counter(b for a,b in z if a==q)
    if not tab:tab=Counter(b for _,b in z)
    votes=np.array([tab[v]==max(tab.values())for v in range(k)])
    return votes/votes.sum()


def literal(z,q,t,y,k):
    rows=[]
    for j,(_,r)in enumerate(z):
        if r!=y:continue
        w=z.copy();w[j]=(t,y)
        rows.append(reference(w,q,k))
    return np.mean(rows,axis=0)


def evaluate(bank,q,w):
    a=bank.previous(q)
    now=np.stack([bank.constrained(q,x)for x in w])
    return np.stack([np.tile(a[h],(len(w),1))for h in NAMES[:3]]+[now])


def prepare(g):
    rr=raw(g)
    ids=sorted({r[0]for r in rr});k=rr[0][5].shape[-1];reports=[]
    for f in [0,1]:
        donors=set(ids[f::2]);test=set(ids[1-f::2])
        assert not donors&test
        library=[y for i,j,c,y,o,w,u in rr if i in donors]
        tally=Counter(library)
        z=windows(library,k);bank=Bank(k,z)
        affected=0;number=0;total=0;checks=0;matches=0;terms=0
        for i,j,c,y,o,w,u in rr:
            if i not in test:continue
            if g=='Won':assert u==f
            exact=tally[y]
            other=[a for a in library if a!=y]
            assert len(other)==len(library)-exact
            z0=windows(other,k)if exact else z
            b=Bank(k,z0)if exact else bank
            assert bank.n.sum()-b.n.sum()==exact*(len(y)-3)
            result=[];meta=[];deletion=[]
            for h in range(3,len(y)):
                # Held answers for defining the split do not enter either model.
                q=tuple(o[h-3:h])
                out=np.stack([evaluate(a,q,w[:,h])for a in (bank,b)])
                for t,r in enumerate([z,z0]):
                    np.testing.assert_array_equal(reference(r,q,k),out[t,1,0])
                    np.testing.assert_array_equal(out[t,1],np.broadcast_to(out[t,1,0],out[t,1].shape))
                if not exact:np.testing.assert_array_equal(out[0],out[1])
                result.append(out)
                same=y[h-3:h];a=y[h];feasible=bool(exact and b.n[a])
                if feasible:
                    value=b.matched(q,same,a)
                    matches+=1;terms+=int(b.n[a])
                    # Check literal replacements on every eligible history.
                    np.testing.assert_allclose(value,literal(z0,q,same,a,k),atol=1.e-12,rtol=0)
                    checks+=1
                else:value=np.zeros(k)
                deletion.append(value)
                meta.append([[int(v.freq(q).any()),v.freq(q).sum(),int(v.n[a]>0),
                   v.n.sum(),int(np.count_nonzero(v.n)),exact,int(q==same),int(feasible),
                   int(b.n[a])if feasible else 0]for v in [bank,b]])
            result=np.stack(result)
            np.testing.assert_allclose(result.sum(-1),1.,atol=1e-13)
            save(name(g,j),fold=f,model=NAMES,prior=result,extra=meta,fields=META,matched=deletion)
            affected+=int(exact>0);number+=1;total+=len(y)
        assert checks==matches
        reports.append(dict(panel=g,fold=f,train_people=len(donors),test_people=len(test),
              donor_files=len(library),test_files=number,donor_unique=len(tally),shared=affected,
              keys=k,actions=total,eligible=total-3*number,matched=matches,swaps=terms))
    return reports


def seal():return digest(list(OUT.glob('*.npz')))


def main():
    integrity()
    with ProcessPoolExecutor(3)as pool:t=pd.DataFrame([q for b in pool.map(prepare,PANELS)for q in b])
    assert t.actions.sum()==6426+1512
    stamp=seal();assert stamp['files']==t.test_files.sum()
    tab(777,'seal',[stamp]);tab(777,'folds',t.to_dict('records'))
    print(t.to_string(index=False))


if __name__=='__main__':main()
