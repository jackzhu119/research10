"""Post-fit target joins and external evaluation for S292b."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from response_pairs import STUDIES
from difference_code import design
from speller_native import ROOT
from spell_blind import source,project,make
from stats_common import describe,holm
from speller_decode import train

def labels(base,key,book):
    public=design(base)
    out={}
    for x in json.loads((base/'s282native'/'designs.json').read_bytes()):
        if x['dataset']!=STUDIES[key]:continue
        idx=x['run']*7+x['unit']
        B,g,letters=public[idx%50]
        u=book[f'P{idx%50:02}']
        np.testing.assert_array_equal(B,u.B)
        j=int(np.flatnonzero(letters==x['symbol']).item())
        np.testing.assert_array_equal(B[:,j],x['target'])
        k=x['subject'],x['session'],idx
        if k in out:raise ValueError('duplicate code')
        out[k]=j
    return out
def reference(base,book):
    with np.load(base/'s292fits/fit.npz',allow_pickle=False)as f:
        C=f['covariance']
        u={k:f[k]for k in f.files if k not in ('covariance','line_covariance')}
    rows=labels(base,'spell17',book)
    pos={}
    for (_,_,p),j in rows.items():assert pos.setdefault(p,j)==j
    ids,tags,x=source(base,'spell17',book)
    Y=np.concatenate([book[k].code[:,rows[i]]for i,k in zip(ids,tags,strict=True)])
    u['supervised']=train(np.vstack(project(x,tags,book)),Y).w
    w=u['supervised']
    q=[]
    for k,b in u.items():
        den=np.sqrt(w@C@w*(b@C@b))
        q.append(dict(model=k,cosine=w@C@b/den if den>0 else np.nan))
    return u,pd.DataFrame(q),pos

def decision(a,y):
    # Scores normalized by a single common factor per record.
    hi=a.max(1);correct=a[np.arange(len(a)),y]
    opt=(a>=hi[:,None]-1.e-12)
    v=(a>correct[:,None]+1.e-12).sum(1)
    t=(abs(a-correct[:,None])<=1.e-12).sum(1)
    return dict(hit=opt[np.arange(len(a)),y]/opt.sum(1),rank=1+v+(t-1)*.5,
        score=correct,ties=opt.sum(1))

def test(base,book,models,roster):
    audit=[]
    ids,tags,x=source(base,'spell18',book,audit=audit)
    labels0,k,z=source(base,'spell18',book,'pre')
    assert ids==labels0;np.testing.assert_array_equal(tags,k)
    A=np.stack([book[s].code for s in tags])
    A/=np.linalg.norm(A,axis=1,keepdims=True)
    X=project(x,tags,book)
    Z=project(z,tags,book)
    R=project(np.roll(x,34,axis=1),tags,book)
    del x,z
    preds={}
    for key,w in models.items():
        t={'pre':Z,'rotation':R}.get(key,X)@w
        denom=np.linalg.norm(t,axis=1,keepdims=True)
        t=np.divide(t,denom,out=np.zeros_like(t),where=denom>0)
        preds[key]=np.einsum('dij,di->dj',A,t)
    actual=labels(base,'spell18',book)
    y=np.array([actual[r]for r in ids])
    meta=pd.DataFrame(ids,columns=['person','visit','index0'])
    meta[['view_gap','median_isi']]=np.array(audit)
    meta['seen']=[j in roster for j in meta.index0]
    meta['known']=[roster.get(j,-1)==t for j,t in zip(meta.index0,y)]
    p=np.zeros_like(preds['full'])
    for i,j in enumerate(meta.index0):
        if j in roster:p[i,roster[j]]=1
    preds['roster']=p
    return pd.concat([meta.assign(model=k,**decision(q,y))for k,q in preds.items()],ignore_index=True)

def report(d,out):
    rows=[]
    for name,z in [('all',d),('same',d[d.known]),('different',d[d.seen&~d.known]),('beyond',d[~d.seen]),('short',d[d.view_gap<850]),('long',d[d.view_gap>=850])]:
        v=z.groupby(['person','model'])[['hit','rank','score','ties']].mean().groupby('model').mean()
        rows.append(v.join(z.groupby('model').agg(n=('person','nunique'),symbols=('person','size'))).assign(part=name))
    t=pd.concat(rows)
    print(t[t.part=='all'].round(6).to_string())
    t.to_csv(out/'transfer.csv')
    d[d.model=='full'].groupby(d.view_gap>=850).agg(people=('person','nunique'),records=('model','size'),min_view_gap=('view_gap','min'),max_view_gap=('view_gap','max'),min_median_isi=('median_isi','min'),max_median_isi=('median_isi','max')).to_csv(out/'clocks.csv',index_label='gap_at_least_850')
    print(t.loc[['full','em','llp','roster','supervised']].reset_index().query("part in ['short','long','beyond']").pivot(index='model',columns='part',values='hit').round(4))
    g=d.pivot_table(index='person',columns='model',values='hit')
    assert len(g)==12
    x=[]
    for key in ['flat','fixed','pre','rotation','average']:
        z=g.full-(1/32 if key=='flat'else g[key])
        h=describe(z)
        if not np.isfinite(h['p']):h['p']=1.
        x.append(dict(reference=key,**h))
    r=pd.DataFrame(x)
    for key in ('p','sign_p'):r['holm_'+key]=holm(r[key])
    r.to_csv(out/'tests.csv',index=False)
    print(r[['reference','estimate','lo','hi','negative','positive','holm_p','holm_sign_p']].round(6).to_string(index=False))
def run(base):
    book=make(base)
    u,tab,prev=reference(base,book)
    print(tab.round(6).to_string(index=False))
    out=ROOT/'results/S292'
    tab.to_csv(out/'correlation.csv',index=False)
    for k in ['calibration','diagnostic']:
        (out/f'{k}.csv').write_bytes((base/f's292fits/{k}.csv').read_bytes())
    z=test(base,book,u,prev)
    d=base/'s292out';d.mkdir(exist_ok=True)
    z.to_csv(d/'decisions.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    report(z,out)
if __name__=='__main__':run(Path(sys.argv[1]))
