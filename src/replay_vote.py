"""S592: one executable decision by equal fold averaging. Secondary readout."""
from hashlib import sha256
import json
import numpy as np
import pandas as pd
from replay_engine import AUDIT,sessions,digest,ROOT,VIEWS,CHECK,tab
from rest_compare import true_metrics,assess
from fixed_side import weak,recall
from side_forecast import mark


def evaluate(k):
    labels=VIEWS/'labels'/(k+'.npz')
    assert digest(labels)==json.loads((CHECK/(k+'.json')).read_bytes())['truth']
    with np.load(labels)as z:y=z['y'].astype(int)
    with np.load(AUDIT/'scores'/(k+'.npz'))as w:g=dict(w)
    x=g['intact'][20:]
    q=y[20:]
    res={}
    for h in ['full','intact']:
        v=g[h+'_zero']
        gap=(v[y==1]>0).mean()-(v[y==0]<=0).mean()
        res[h+'_warning_hit']=.5+.5*mark(g[h+'_warning'])*mark(np.asarray(gap))
        for name in (h,h+'_zero'):
            m=true_metrics(q,g[name][20:],x)
            res[name+'_ba']=float(m['ba'])
            res[name+'_min']=float(m['lower'])
        if set(y[:20])=={0,1}:
            a=weak(recall(y[:20],v[None,:20]),q,v[None,20:],g[h][None,20:])
            for t in ['weak','other']:res[h+'_'+t]=a['cal_'+t]-a['zero_'+t]
    for name,a in [('paired',g['paired']),('spline',g['controls'][:,0]),('refit',g['controls'][:,1])]:
        assert a.shape==(7,len(x))
        m=true_metrics(q,a,x)
        for t in ('ba','agree','lower'):
            res[name+'_'+t]=m[t].mean()
    return res


def run():
    frame=pd.read_csv(ROOT/'results/S592/replay.csv').set_index('dataset')
    todo=sessions()
    for name,b in frame.iterrows():
        keys=[k for g,k in todo if g==name]
        h=sha256(''.join(digest(AUDIT/'scores'/(k+'.npz'))for k in keys).encode()).hexdigest()
        assert h==b.seal and len(keys)==b.sessions
    rows=[]
    for g,k in todo:
        group='Graz'if g.startswith('Graz')else g
        rows.append(dict(group=group,person=k.split('-')[1],key=k,**evaluate(k)))
    df=pd.DataFrame(rows)
    df.to_csv(AUDIT/'ensemble.csv',index=False)
    b=df.groupby(['group','person'],as_index=False).mean(numeric_only=True)
    data=[];s=[]
    for group,u in b.groupby('group'):
        data.append(dict(dataset=group,n=len(u),prefix_n=u.full_weak.count(),
          **u.mean(numeric_only=True).to_dict()))
        for tag,a,c in [('agree','paired_agree','spline_agree'),('ba','paired_ba','refit_ba'),
                 ('full_min','full_min','full_zero_min'),('full_ba','full_ba','full_zero_ba')]:
            s.append(dict(dataset=group,metric=tag,**assess((u[a]-u[c]).values,592)))
    tab(592,'ensemble',data)
    tab(592,'difference',s)
    print(pd.DataFrame(s).pivot(index='dataset',columns='metric',values='mean').round(6))
    print(frame[['n','later','comparisons','changes','removed','raw_comparisons','six_inputs']].sum())


if __name__=='__main__':run()
