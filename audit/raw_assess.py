"""Read native command outcomes after S790 sealing. No intent label in free spelling."""
from hashlib import sha256
import numpy as np
import pandas as pd
from raw_deadline import ROOT,OUT,EVAL,MODES,FILTERS,raw,records,verify_inputs,sealed,tab,digest
from free_value import state,HOME,ID,SAVE as REF
from layout_readout import paired,correct

def load_one(i):
    with np.load(OUT/f'{i:02}.npz')as f:
        p=f['prob'];t=pd.DataFrame({k:f[k]for k in f if k!='prob'})
    assert t.person.eq(i).all()and p.shape==(len(t),3,36)
    assert np.isfinite(p).all()and p.min()>=0
    np.testing.assert_allclose(p.sum(-1),1,rtol=0,atol=1.e-14)
    for a,b,k in [(0,1,'cut'),(0,2,'suffix'),(1,2,'boundary')]:
        z=abs(p[:,a]-p[:,b]).sum(1)/2
        np.testing.assert_array_equal(z>0,t['changed_'+k].to_numpy())
        if k!='boundary':np.testing.assert_allclose(z,t['tv_'+k])
    training,ext=records(i)
    key=np.full(len(t),-1)
    for (task,src),w in t.groupby(['task','source_id']):
        if task=='copy':
            v=raw(training[src])
            assert v['phase']=='copy'and v['prompt']==1 and v['run']>3
            assert w.condition.eq(v['condition']).all()and v['person']==i
            cue=v['cue']
            np.testing.assert_array_equal(v['mask'][np.arange(len(v['trial'])),cue[v['trial']]],v['y'])
            key[w.index]=cue[w.trial]
        else:
            assert task=='free'
            v=dict(ext)[src]
            buf=(HOME/ID/v['file']).read_bytes()
            assert sha256(buf).hexdigest()==v['sha256']
            _,s=state(buf)
            q=s['PhaseInSequence']==2
            a=np.flatnonzero(np.diff(q.astype(int),prepend=0)>0)
            b=np.flatnonzero(np.diff(q.astype(int),append=0)<0)+1
            assert len(a)==len(b)and np.all(b>a)
            for j,g in w.groupby('trial'):
                stop=a[j+1]if j+1<len(a)else len(q)
                codes=np.unique(s['SelectedTarget'][b[j]:stop])
                k,=codes[codes>0]
                key[g.index]=int(k)-1
    assert min(key)>=0 and max(key)<36
    for r,m in enumerate(MODES):t['score_'+m]=p[np.arange(len(t)),r,key]
    # Retain credits and contrasts, no target sequence.
    return t

def summarize(g):
    return g.groupby(['person','condition'])[['score_whole','score_cut','score_suffix']].mean()

def main():
    verify_inputs()
    assert sealed()==pd.read_csv(ROOT/'results/S790/seal.csv').iloc[0].to_dict()
    d=pd.concat([load_one(i)for i in range(1,12)],ignore_index=True)
    keys=['person','task','source_id','trial']
    sizes=d.groupby(keys)
    assert len(d)==11916 and len(sizes)==1986 and set(sizes.size())=={6}
    assert not d.duplicated(keys+['budget','method']).any()
    assert (d.suffix>0).all()
    for name,time in [('early',218),('eighteen',698)]:
        assert d.query('budget==@name').deadline.eq(time).all()
    u=d.query('task=="free" and method=="none"').rename(columns={'source_id':'file','budget':'when'})
    cols=['person','file','trial','condition','when']
    a=u.merge(pd.read_csv(REF/'decisions.csv'),on=cols,validate='one_to_one')
    assert len(a)==3312
    np.testing.assert_allclose(a.score_whole,a.eeg,atol=1.e-14,rtol=0)
    controls=d.query('method!="offline"')
    assert not controls.filter(regex='^(tv_|max_margin|changed_)').to_numpy().any()
    EVAL.mkdir(exist_ok=True)
    d.to_csv(EVAL/'cases.csv',index=False)
    tab(790,'readout',[digest([EVAL/'cases.csv'])])
    rows=[];tests=[];people=[]
    for (task,budget,method),w in d.groupby(['task','budget','method']):
        assert len(w)==(330 if task=='copy'else 1656)
        z=summarize(w)
        person=z.reset_index()
        assert len(z)==(33 if task=='copy'else 31)
        for k,v in zip(['task','budget','method'],[task,budget,method]):person[k]=v
        people.append(person)
        complete=z.index.get_level_values(0).value_counts()
        complete=complete[complete==3].index
        for c in ['all','complete','rc','cb','comb']:
            if c=='complete':g=w[w.person.isin(complete)]
            else:g=w if c=='all'else w[w.condition==c]
            scores=summarize(g).groupby('person').mean()
            a,b,h=scores.to_numpy().T
            desc=dict(task=task,budget=budget,method=method,layout=c,commands=len(g))
            if (task,budget)in [('copy','eighteen'),('free','early')]and method=='offline'and c!='complete':
                tests.append(dict(**desc,full=a.mean(),prefix=b.mean(),**paired(a-b,790)))
            for ref,x in [('cut',b),('suffix',h)]:
                v=g.score_whole-g['score_'+ref]
                mar=g['max_margin_'+ref]
                rows.append(dict(**desc,versus=ref,people=len(a),whole=a.mean(),other=x.mean(),
                    difference=(a-x).mean(),changed=int(g['changed_'+ref].sum()),
                    changed_count_people=g.loc[g['changed_'+ref]>0,'person'].nunique(),
                    tie_tv_mean=g['tv_'+ref].mean(),margin_diff_max=mar.max(),margin_diff_median=mar.median(),
                    margin_diff_positive=int((mar>0).sum()),higher=int((v>1.e-12).sum()),
                    lower=int((v< -1.e-12).sum()),boundary=int(g.changed_boundary.sum())))
    assert len(tests)==8
    correct(tests);tab(790,'primary',tests)
    q=pd.DataFrame(rows)
    tab(790,'prefix',q.query('versus=="cut"').to_dict('records'))
    tab(791,'same_length',q.query('versus=="suffix"').to_dict('records'))
    pd.concat(people).to_csv(EVAL/'participants.csv',index=False)
    print(pd.DataFrame(tests).drop(columns=['method']).round(6).to_string(index=False))
    print(q.query('method=="offline" and layout=="all"').drop(columns=['method','layout']).round(6).to_string(index=False))

if __name__=='__main__':main()
