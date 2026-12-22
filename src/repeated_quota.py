"""S182. Long, measured runs with repeated counts. No test labels in predictions."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from multisite_source import sha
from order_generalize import read
from translation import train
from quota import infer
from joint_replay import replay,evaluate,FIELDS,delta_table
from stats_common import holm

def predictions(r,G,g,n,previous):
    s,u,c=replay(r,G,g,n,previous)
    if not previous:
        direct=infer((g*(r-.5*np.diag(G))).reshape(-1,sum(n),len(n)),n)
        np.testing.assert_allclose(s['quota'],direct['prefix'].reshape(r.shape),atol=1e-9)
    return s,u,c

def records(root,log):
    checks=pd.read_csv(root/'s156/receipts.csv').set_index('file')
    for study,n in [('Graz',(12,)*4),('EyeME',(20,20))]:
        b=read(root/'new'/(study+'Inputs'))
        for i in sorted({p for (_,p,d,r) in b if d>1}):
            tr=[x for (_,p,d,r),x in sorted(b.items()) if p==i and d==1]
            te=[(d,r,x) for (_,p,d,r),x in sorted(b.items()) if p==i and d>1]
            assert len(tr)==(6 if study=='Graz' else 1)
            a=np.concatenate([x['digest'] for x in tr]);z=np.concatenate([x['digest'] for d,r,x in te])
            assert not set(a).intersection(z)
            y=np.concatenate([x['y'] for x in tr])
            concordant=len(y)==len(tr)*sum(n)
            assert concordant==((study,i)!=('EyeME',4))
            for signal in ['task','pre']:
                m=train(np.concatenate([x[signal] for x in tr]),y,len(n))
                tag=dict(study=study,person=i,signal=signal,concordant=concordant)
                stem=f'{study}-{i:02}-{signal}'
                np.savez_compressed(log/(stem+'-fit.npz'),**vars(m.model),scale=m.a,G=m.G,
                    center=m.center,held=m.held,fold=m.fold,y=y)
                raw=np.concatenate([m.predict(x[signal]) for d,r,x in te])
                data={}
                for j,(d,r,x) in enumerate(te):
                    t=slice(sum(n)*j,sum(n)*(j+1))
                    if study=='Graz' and signal=='task':
                        f=root/f's156/Graz-{i:02}-{d}-{r}.npz'
                        assert sha(f)==checks.loc[f.name,'sha256']
                        with np.load(f) as old:
                            np.testing.assert_allclose(old['g'],m.G*m.a,atol=1.e-9)
                            np.testing.assert_allclose(old['r'],raw[t]*m.a,atol=1.e-9)
                            np.testing.assert_array_equal(old['y'],x['y'])
                    data[f'r{j}']=raw[t];data[f'y{j}']=x['y']
                for base in ['cal','previous']:
                    # A separate call for each run ensures centering never crosses it.
                    for j,(d,r,x) in enumerate(te):
                        s,u,c=predictions(data[f'r{j}'],m.G,m.a,n,base=='previous')
                        for name,v in s.items():data[f'{base}_{j}_{name}']=v
                        yield evaluate(x['y'],s,u,c,n).assign(**tag,base=base,day=d,run=r)
                np.savez_compressed(log/(stem+'.npz'),**data)

def summarize(t,dest):
    keys=['study','base','signal','method']
    def calc(z):
        q=z.groupby(keys+['person'])[FIELDS].mean()
        return q.groupby(keys).mean().join(z.groupby(keys).agg(people=('person','nunique'),n=('total','size'),max_steps=('steps','max')))
    z=t[t.concordant]
    s=calc(z);s.to_csv(dest/'scores.csv')
    calc(t.query('study=="EyeME"')).to_csv(dest/'all_eye.csv')
    z.groupby(keys+['position','person'])[FIELDS].mean().groupby(keys+['position']).mean().to_csv(dest/'position.csv')
    core=z.query('base=="previous" and signal=="task"')
    data=[]
    for study,a in core.groupby('study'):
        g=a.groupby(['person','method'])[FIELDS].mean()
        data.extend([dict(study=study,**v) for v in delta_table(g)])
    e=pd.DataFrame(data)
    test=e.measure.eq('joint')&e.against.ne('unary')
    assert test.sum()==4
    for k in ['p','sign_p']:e.loc[test,'holm_'+k]=holm(e[k][test])
    e.to_csv(dest/'effects.csv',index=False)
    print(s.reset_index().query('base=="previous" and signal=="task"').round(6).to_string(index=False))
    print(e[test][['study','against','estimate','lo','hi','positive','holm_p','holm_sign_p']].round(8).to_string(index=False))

def run(root,log,dest):
    for f in [log,dest]:f.mkdir(parents=True,exist_ok=True)
    t=pd.concat(records(root,log),ignore_index=True)
    t.to_csv(log/'scores.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    summarize(t,dest)
if __name__=='__main__':run(*map(Path,sys.argv[1:4]))
