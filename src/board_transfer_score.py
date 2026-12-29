"""S603. No model selection, source-only transport. Rows are paired by participant."""
import numpy as np
import pandas as pd
from board_transfer import BASE,ROOT,tab,signature,OUT,PERSONAL
from board_records import TRUTH
from unlit_score import score
from rest_compare import assess,holm

READ=BASE/'s603score'


def run():
    assert signature()==pd.read_csv(ROOT/'results/S603/seal.csv').iloc[0].to_dict()
    rows=[];paired={};contrast=[]
    for q in pd.read_csv(OUT/'readouts.csv').itertuples():
        y=np.load(TRUTH/(q.key+'.npz'))['y']
        with np.load(OUT/(q.key+'.npz'))as z:a=dict(z)
        with np.load(PERSONAL/(q.key+'.npz'))as z:b=dict(z)
        ref=score(b,y)
        s=score(a,y)
        rows.append(dict(panel=q.panel,person=q.person,key=q.key,personal=ref['probability'],**s))
        if q.panel in ['matrix','geo']:paired[q.panel,q.person]=(y,a)
    d=pd.DataFrame(rows)
    for i in range(1,11):
        y,m=paired['matrix',i];u,g=paired['geo',i]
        np.testing.assert_array_equal(y,u);np.testing.assert_array_equal(m['number'],g['number'])
        p=score(dict(margin=m['margin']-g['margin'],number=m['number'],active=True),y)
        contrast.append(dict(person=i,**p))
    t=pd.DataFrame(contrast)
    READ.mkdir(exist_ok=True)
    d.to_csv(READ/'transport.csv',index=False)
    t.to_csv(READ/'difference.csv',index=False)
    summary=[];users={};out=[]
    for p,j in d.groupby('panel'):
        u=j.groupby('person').mean(numeric_only=True)
        users[p]=u.probability
        vals=u.probability
        summary.append(dict(panel=p,commands=j.commands.sum(),queries=j.queries.sum(),compared=j.compared.sum(),
                   conditional=j.hits.sum()/j.compared.sum(),probability=vals.mean(),personal=u.personal.mean(),
                   diff_personal=(vals-u.personal).mean(),**assess(vals-.5,603)))
        if p not in ['matrix','geo']:out.append(dict(panel=p,**assess(vals-.5,603)))
    out.append(dict(panel='matrix_minus_geo',**assess(users['matrix']-users['geo'],603)))
    assert len(out)==4
    stats=pd.DataFrame(out)
    stats['p_holm']=holm(stats.p_sign)
    tab(603,'transfer',summary);tab(603,'primary',stats)
    tab(603,'paired',[dict(queries=t.queries.sum(),compared=t.compared.sum(),
        probability=t.probability.mean(),conditional=t.hits.sum()/t.compared.sum(),**assess(t.probability-.5,603))])
    print(pd.DataFrame(summary)[['panel','commands','probability','personal','conditional']].round(4).to_string(index=False))
    print(stats.round(5).to_string(index=False))


if __name__=='__main__':run()
