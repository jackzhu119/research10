"""S604. Exact decomposition of the repeated-format difference, by person."""
import numpy as np
import pandas as pd
from interface_transfer import key,ARMS,OUT,LOW,signature,ROOT,BASE,tab
from board_records import TRUTH
from board_assess import HERE
from neighbor_votes import compare
from unlit_score import score
from rest_compare import assess,holm
from speller_audit import top

READ=BASE/'s604score'


def comparisons(p):
    m=key('M',p)+'.npz';g=key('G',p)+'.npz'
    y=np.load(TRUTH/m)['y']
    np.testing.assert_array_equal(y,np.load(TRUTH/g)['y'])
    with np.load(LOW/m)as x:a=x['table'];t=x['tick']
    for h in ARMS:
        for j in ARMS:
            with np.load(OUT/f'{p}-{h}{j}.npz')as v:z=dict(v)
            s=z['regular']
            correct=top(np.einsum('nr,nrk->nk',s,a),y)
            prob=[]
            for r in range(6):
                _,rows=compare(a[r],s[r],t[r],y[r])
                q,=[c for c in rows if c['region']=='side'and c['match']=='exact']
                prob.append(q['probability'])
            yield dict(p=p,arm=h+j,direct=np.mean(prob),unlit=score(z,y)['probability'],
                       classification=correct.mean())


def run():
    assert signature()==pd.read_csv(ROOT/'results/S604/seal.csv').iloc[0].to_dict()
    d=pd.DataFrame([u for p in range(1,11)for u in comparisons(p)])
    READ.mkdir(exist_ok=True)
    d.to_csv(READ/'measurements.csv',index=False)
    tab(604,'table',d.groupby('arm').agg(people=('p','size'),direct=('direct','mean'),
               unlit=('unlit','mean'),classification=('classification','mean')).reset_index())
    tests=[]
    for k in ['direct','unlit','classification']:
        v=d.pivot(index='p',columns='arm',values=k)
        prior=pd.read_csv(HERE/('unlit.csv'if k=='unlit'else 'standard.csv'))
        for h,name in ARMS.items():
            a=prior[prior.panel==name].groupby('person')['probability'if k!='classification'else'accuracy'].mean()
            np.testing.assert_allclose(a,v[h+h],atol=1.e-13)
        x=v.MM-v.MG;y=v.GM-v.GG
        change=(x+y)/2;fit=(v.MM-v.GM+v.MG-v.GG)/2
        np.testing.assert_allclose(fit+change,v.MM-v.GG,atol=1.e-14)
        for t,z in [('evaluation',change),('fit',fit),('trained_M',x),('trained_G',y),
                    ('interaction',x-y),('original',v.MM-v.GG)]:
            main=t in ('evaluation','fit')and k!='classification'
            tests.append(dict(metric=k,effect=t,primary=int(main),**assess(z,604)))
    g=pd.DataFrame(tests)
    ix=g.primary==1
    assert ix.sum()==4
    g.loc[ix,'p_holm']=holm(g.loc[ix,'p_sign'])
    tab(604,'effects',g)
    print(d.groupby('arm').mean().round(5).to_string())
    print(g[ix].round(6).to_string(index=False))


if __name__=='__main__':run()
