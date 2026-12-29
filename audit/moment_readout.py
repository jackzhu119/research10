"""S628. Mask averages before people, separate reference directions."""
import numpy as np,pandas as pd
from moment_apply import OUT,BASE,ROOT,tab,locked,MASKS
from rest_compare import true_metrics,auc,assess,holm,read
from ready_score import person
from rest_ready import PRIMARY
from multiday_rest import truth

DEST=BASE/'s628score'
SITES=np.array(list(map(len,MASKS)))
MODELS=['moments','centroid','mdm']
FIELDS='ba auc lower left right gap accuracy agree corrected broken'.split()


def evaluate(key,y,block,tag,identities):
    rows=[]
    with np.load(block)as q:
        for kind in ('zero','ready'):
            if kind not in q:continue
            s=q[kind]
            assert s.shape==(3,len(MASKS),len(y))
            # Each agreement is with that model's own intact output.
            scores=true_metrics(y,s,s[:,:1])
            scores['auc']=auc(y,s)
            if kind=='ready':
                assert np.max(abs(scores['auc']-auc(y,q['zero'])))<1e-10
            for j,m in enumerate(MODELS):
                for n in [7,6,5]:
                    keep=SITES==n
                    row=dict(**identities,orientation=tag,condition=kind,model=m,sites=n,key=key,trials=len(y))
                    row.update({k:v[j,keep].mean()for k,v in scores.items()})
                    rows.append(row)
    return rows


def run():
    DEST.mkdir(exist_ok=True)
    records=[]
    for ds,ks in locked():
        if not ds.startswith('TESS'):
            for k in ks:
                name,i=person(k,ds)
                y=read(k)[0]
                records+=evaluate(k,y,OUT/'base'/(k+'.npz'),'native',dict(dataset=name,person=i))
        else:
            for r in ks:
                y=truth(r)[0]
                for tag,t in [('release',y),('course',1-y)]:
                    name='TESSmain'if r.d==1 else 'TESShigh'
                    records+=evaluate(r.code,t,OUT/'tess'/(r.code+'.npz'),tag,dict(dataset=name,person=r.person))
    data=pd.DataFrame(records)
    data.to_csv(DEST/'records.csv',index=False)
    g=['dataset','orientation','condition','sites']
    h=data.groupby(g+['model','person'],as_index=False)[FIELDS].mean()
    levels=[];tests=[]
    for desc,r in h.groupby(g):
        b=dict(zip(g,desc))
        f={k:q.sort_values('person').set_index('person')for k,q in r.groupby('model')}
        for k,v in f.items():
            levels.append(dict(**b,model=k,n=len(v),**v[FIELDS].mean().to_dict()))
        for ref in ('centroid','mdm'):
            delta=f['moments'][FIELDS]-f[ref][FIELDS]
            for metric in FIELDS:
                tests.append(dict(**b,reference=ref,metric=metric,**assess(delta[metric].values,628)))
    levels=pd.DataFrame(levels)
    e=pd.DataFrame(tests)
    # Confirm two frozen comparators using the entire S611 data table.
    for file_key,tag in [('current','native'),('external','release'),('external_course','course')]:
        old=pd.read_csv(ROOT/f'results/S611/levels_{file_key}.csv').rename(columns={'nsite':'sites','method':'model'})
        old['model']=old.model.replace({'bipolar':'centroid'})
        check=old[old.model.isin(['centroid','mdm'])].merge(levels[levels.orientation==tag],
                  on=['dataset','sites','model','condition','n'],suffixes=('_old','_new'),validate='1:1')
        assert len(check)==len(old[old.model.isin(['centroid','mdm'])])
        for col in FIELDS:np.testing.assert_allclose(check[col+'_old'],check[col+'_new'],atol=1.e-10)
    tab(628,'levels',levels);tab(628,'effects',e)
    p=e[(e.metric=='ba')&(e.sites==6)&(e.condition=='ready')&e.dataset.isin(PRIMARY)].copy()
    assert len(p)==6
    p['holm']=p.groupby('reference').p_sign.transform(lambda x:holm(x.values))
    tab(628,'comparisons',p)
    tab(628,'primary',p[p.reference=='mdm'])
    print(p[['dataset','reference','mean','lo','hi','better','worse','holm']].round(6).to_string(index=False))
    print(levels[levels.dataset.isin(PRIMARY)&(levels.sites==6)&(levels.condition=='ready')][
                    ['dataset','model','n','ba','auc','lower','agree']].round(5).to_string(index=False))


if __name__=='__main__':run()
