"""S582/3. No held labels in baseline warnings or paired score correction."""
import sys,json
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import pandas as pd
from rest_blind import heads,apply,OUT as PAST
from rest_mdm import (FULL,MOTOR,score,measured,normalize,subset,interpolate,projected_head)
from rest_compare import (BASE,ROOT,VIEWS,CHECK,tab,digest,roster)
from compact_transport import Compact,fit_shift
from rotation_decomposition import save

ROOT2=BASE/'s583blind'
TESTS=('personal','spline','refit','project')


def one(k):
    f=VIEWS/'inputs'/(k+'.npz')
    assert digest(f)==json.loads((CHECK/(k+'.json')).read_text())['inputs']
    H=heads()
    with np.load(PAST/(k+'.npz'))as a:d={z:a[z]for z in a.files}
    P=subset(FULL,MOTOR)
    with np.load(f)as w:
        raw=measured(w['task'],P)
        ref=measured(w['rest'],P)
        it=w['ordinal']<=20
    np.testing.assert_array_equal(it,d['prefix'])
    assert it.sum()==20 and it[:20].all()
    h=H['intact_inverse'];s=H['intact_scale'];bias=d['intact_rest']
    x=d['intact']-bias[:,None]
    np.testing.assert_allclose(x,score(raw,h,s)-bias[:,None],atol=1.e-10)
    ans={label+'_warning':d[label+'_rest'].mean()for label in ['full','intact']}
    discrepancy=0.;bias_error=0.
    for i,ch in enumerate(MOTOR):
        op=Compact(raw[it],h,s,bias,ch)
        # The future task is seen only as the surviving six-site contrasts.
        m=measured(raw,op.P)
        q=interpolate(i,'spline')
        small=measured(ref,op.P)
        u=dict(personal=op.raw(m),
            spline=score(measured(m,q),h,s)-bias[:,None],
            project=apply(m,small,projected_head(h,op.P),s),
            refit=apply(m,small,H[ch+'_inverse'],H[ch+'_scale']))
        for label,z in u.items():
            c=fit_shift(z[:,it],x[:,it])
            z0=z-c[:,None]
            if label=='personal':
                np.testing.assert_allclose(c,op.correction,atol=1.e-10)
                np.testing.assert_allclose(z0[:,~it],op.predict(m[~it]),atol=1.e-10)
            cold='taskcov'if label=='personal'else label
            residual=abs(z[:,~it]-d[ch+'_'+cold]).max()
            if residual>2.e-9:raise ValueError('original masked score changed')
            discrepancy=max(discrepancy,residual)
            bias_error=max(bias_error,abs((z0[:,it]-x[:,it]).mean(1)).max())
            ans[ch+'_'+label]=z0[:,~it]
            ans[ch+'_'+label+'_shift']=c
    out=ROOT2/(k+'.npz')
    assert all(np.isfinite(u).all()for u in ans.values())and bias_error<1.e-10
    save(out,**ans)
    return digest(out),float(discrepancy),float(bias_error)


def sets(tag):
    return [(n,k)for n,k in roster(tag)if not n.endswith('_pilot')and
            not n.startswith('Stieger')and not n.endswith('_train')]


def checksum(keys):
    return sha256(''.join(digest(ROOT2/(k+'.npz'))for k in keys).encode()).hexdigest()


def seal(tag):
    rows=[]
    for name,keys in sets(tag):
        with ProcessPoolExecutor(3)as ex:res=list(ex.map(one,keys))
        v=checksum(keys)
        assert v==sha256(''.join(q[0]for q in res).encode()).hexdigest()
        rows.append(dict(dataset=name,n=len(keys),seal=v,
            old_score_error=max(q[1]for q in res),prefix_residual=max(q[2]for q in res)))
    tab(583,'seal_'+tag,rows)
    print(pd.DataFrame(rows).drop(columns='seal').to_string(index=False))


def verified(tag):
    r=pd.read_csv(ROOT/f'results/S583/seal_{tag}.csv').set_index('dataset')
    for name,keys in sets(tag):
        assert r.loc[name,'n']==len(keys)and r.loc[name,'seal']==checksum(keys)
        yield name,keys


if __name__=='__main__':
    for tag in sys.argv[1:]:seal(tag)
