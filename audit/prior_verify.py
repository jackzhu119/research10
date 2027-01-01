"""Verify prior and neural estimates from the open independent reanalysis.

Gorenshtein et al., DOI 10.5281/zenodo.25157115 (CC BY 4.0 data).
This code does not execute any software included in the release.
"""
import hashlib,zipfile,io,sys
import pandas as pd,numpy as np
from scipy.special import softmax
from first_order import BASE,ROOT,tab
from prior_source import FILE
from typing_packets import digest
from rotation_decomposition import save

SYMBOLS='ABCDEFGHIJKLMNOPQRSTUVWXYZ 123456789'
ROOTSHA='1b1585145c86a0d2eeb61bd50cee0d856166a1867b88bc93721c20cac804415c'
PREFIX='LLM-BCI-Fusion-1.0.0/data/'
DATA=BASE/'s781verified'
SOURCE=DATA/'stream.npz'
INDEX=['relative_path','trial_number']
BETA=[.25,.5,1.,2.,4.]


def receipt():
    assert hashlib.sha256(FILE.read_bytes()).hexdigest()==ROOTSHA
    with zipfile.ZipFile(FILE)as z:
        manifest=z.read(PREFIX+'SHA256SUMS.txt').decode().strip().splitlines()
        expected={}
        for line in manifest:
            h,p=line.split(None,1)
            assert p not in expected
            expected[p]=h
            assert hashlib.sha256(z.read(PREFIX+p)).hexdigest()==h
        paths={f[len(PREFIX):]for f in z.namelist()if f.startswith(PREFIX)and not f.endswith('/')}
        assert paths==set(expected)|{'SHA256SUMS.txt'}
    return len(expected)


def parquet(n,cols=None):
    with zipfile.ZipFile(FILE)as z:
        b=z.read(PREFIX+'output/intermediate/'+n+'.parquet')
    return pd.read_parquet(io.BytesIO(b),columns=cols)


def selection():
    a=parquet('selections').sort_values(INDEX).reset_index(drop=True)
    assert not a.duplicated(INDEX).any()
    assert len(a)==3373 and a.relative_path.nunique()==662 and a.study_participant_id.nunique()==47
    assert a.context_prefix.nunique()==951 and a.notna().all().all()
    np.testing.assert_array_equal(a.target_symbol,[SYMBOLS[k-1]for k in a.target_code])
    np.testing.assert_array_equal(a.archive_correct,a.archive_selected_symbol==a.target_symbol)
    for p,b in a.groupby('relative_path'):
        q=''.join(b.target_symbol)
        assert len(q)==len(b)
        assert b.phrase_length.eq(len(q)).all()and b.intended_phrase.eq(q).all()
        assert b.context_prefix.tolist()==[q[:j]for j in range(len(q))]
        assert b.position_in_phrase.tolist()==list(range(len(q)))
        assert (np.diff(b.trial_number)>0).all()and b.study_participant_id.nunique()==1
    return a


def logp(col):
    a=np.stack(col).astype(np.float64)
    assert a.shape[1]==36 and a.min()>=0 and np.isfinite(a).all()
    err=np.abs(a.sum(1)-1).max()
    assert err<1.e-6
    return np.log(np.maximum(a,1.e-12)),err


def main():
    files=receipt()
    d=selection()
    model=['prior_model','beta','neural_argmax','prior_argmax','fused_argmax','p_fused_target',
          'fused_correct','neural_correct','prior_correct','phantom_agreement','prior_capture',
          'target_symbol','context_prefix','p_fused_emitted']
    a=parquet('attribution',INDEX+model)
    assert len(a)==421625 and not a.duplicated(INDEX+model[:2]).any()
    names=sorted(a.prior_model.unique())
    assert len(names)==25 and sorted(a.beta.unique())==BETA
    prefix=sorted(set(d.context_prefix));ix=pd.Index(prefix).get_indexer(d.context_prefix)
    assert ix.min()==0
    y=d.target_code.to_numpy()-1
    o=np.array([SYMBOLS.index(h)for h in d.archive_selected_symbol])
    n,err0=logp(d.p_neural);priors=[];rows=[];pred=[];unit=[]
    for name in names:
        p=parquet('prior_shards/'+name.replace('/','_'))
        assert p.prior_model.eq(name).all()
        assert not p.context_prefix.duplicated().any()and set(p.context_prefix)==set(prefix)
        l,err=logp(p.set_index('context_prefix').loc[prefix,'p_lm'])
        priors.append(l)
        for beta in BETA:
            r=a[(a.prior_model==name)&(a.beta==beta)].sort_values(INDEX)
            for k in INDEX+['target_symbol','context_prefix']:
                np.testing.assert_array_equal(d[k].to_numpy(),r[k].to_numpy())
            score=n*beta+l[ix];prob=np.maximum(softmax(score,axis=1),1.e-12)
            h=n.argmax(1);m=l[ix].argmax(1);f=score.argmax(1)
            assert np.array_equal(prob.argmax(1),f)
            for k,q in [('neural',h),('prior',m),('fused',f)]:
                np.testing.assert_array_equal(r[k+'_argmax'],q)
                np.testing.assert_array_equal(r[k+'_correct'],q==y)
            np.testing.assert_array_equal(r.phantom_agreement,(h!=y)&(f==y))
            np.testing.assert_array_equal(r.prior_capture,(h==y)&(f!=y))
            sent=prob.max(1);truth=prob[np.arange(len(y)),y]
            delta=max(abs(r.p_fused_target.to_numpy()-truth).max(),abs(r.p_fused_emitted.to_numpy()-sent).max())
            assert delta<1.e-13
            rows.append(dict(prior=name,beta=beta,rows=len(y),disagreements=0,
                       neural_sum_error=err0,prior_sum_error=err,max_probability_error=delta))
            if beta==1.:
                pred.append(f);unit.append(m)
                if name=='uniform':
                    np.testing.assert_array_equal(h,f)
                    np.testing.assert_allclose(l,-np.log(36),rtol=0,atol=1.e-10)
    data=dict(contexts=prefix,map=ix,models=names,neural=n,prior=np.stack(priors),
           fused=np.stack(pred),only=np.stack(unit),target=y,logged=o)
    save(SOURCE,**data)
    tab(781,'reproduction',rows);tab(781,'seal',[digest([SOURCE])])
    tab(781,'source',[dict(archive_sha256=ROOTSHA,verified_members=files,files=662,
          recorded_rows=len(d),people_within_studies=d.study_participant_id.nunique(),
          contexts=len(prefix),labels=36,priors=len(names),weights=len(BETA),checks=len(a),
          decisions=len(a)*3,probabilities=len(a)*2,disagreements=0,
          maximum_probability_error=max(t['max_probability_error']for t in rows))])
    print(pd.DataFrame(rows).iloc[:,2:].max())


if __name__=='__main__':main()
