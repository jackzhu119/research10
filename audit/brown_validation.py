"""Validate an auxiliary context release and quantify teacher forcing."""
import numpy as np,pandas as pd
from layout_readout import paired,correct
from brown_supplement import (load,SYMBOLS,ROOT,BASE,tab,digest,NAMES,A,OUT)
from prefix_replay import SEQUENCE,READ,seal,starts,replay

S=BASE/'s784score'
WITNESS='decoded_history_check'
REFERENCE=.7272457752742366
TEACHER=.8075896827749778


def trajectory(m,known,feed,z,l):
    with np.load(A/f'{l}_{feed}.npz')as d:
        contexts=d['extra'].tolist()
        assert not set(contexts)&known.keys()
        supplement=dict(zip(contexts,np.log(np.maximum(d['prob'],1.e-12))))
    assert len(contexts)==len(supplement)
    mapping=known|supplement
    active=set()
    extra=[]
    for _,d in m.groupby('file'):
        ix=d.row.to_numpy()
        o=z['logged'][ix]if feed=='numeric'else None
        pred,covered=replay(z['neural'][ix],mapping,SYMBOLS,o)
        assert covered.all()
        prefix=''
        for i,k in enumerate(ix):
            active.add(prefix)
            extra.append((k,pred[i],int(prefix in supplement)))
            prefix+=SYMBOLS[pred[i]if o is None else o[i]]
    assert active-known.keys()==supplement.keys()
    return np.array(extra)


def score():
    assert digest(list(A.glob('*.npz')))==pd.read_csv(ROOT/'results/S784/seal.csv').iloc[0].to_dict()
    assert seal()==pd.read_csv(ROOT/'results/S782/seal.csv').iloc[0].to_dict()
    assert digest([READ/f for f in ('files.csv','uncertain.csv','released.csv')])==pd.read_csv(ROOT/'results/S782/readout.csv').iloc[0].to_dict()
    existing=pd.read_csv(READ/'uncertain.csv')
    old=existing.set_index(['file','prior','feedback'])
    a,z=load()
    y=z['target']
    nr=z['neural'].argmax(1)
    m=a[a.full_file]
    with np.load(OUT)as u:p=dict(zip(u['names'].tolist(),u['prediction']))
    with np.load(SEQUENCE)as q:previous=q['policy'];last=q['known']
    self_reference=p['external_check:ngram5_kn:self']
    lin=z['models'].tolist().index('ngram5_kn')
    original_5=(.5*z['neural']+z['prior'][lin,z['map']]).argmax(1)
    published=[dict(assessments=len(y),decoded=(self_reference==y).mean(),teacher=(original_5==y).mean(),
       external_decoded=REFERENCE,external_teacher=TEACHER)]
    np.testing.assert_allclose([published[0]['decoded'],published[0]['teacher']],[REFERENCE,TEACHER],rtol=0,atol=1.e-13)
    ix=np.full(len(a),-1);ix[m.row]=np.arange(len(m))
    rows=[];check=[]
    for l,model in enumerate(NAMES):
        pos=z['models'].tolist().index(model)
        declared=z['fused'][pos]
        # Existing release log-scores and nothing else, except the additional histories.
        lib=dict(zip(z['contexts'].tolist(),z['prior'][pos]))
        choices={};refs={};need={}
        for j,feed in enumerate(['self','numeric']):
            key='declared:'+model+':'+feed
            values=trajectory(m,lib,feed,z,l)
            np.testing.assert_array_equal(values[:,0],m.row)
            np.testing.assert_array_equal(values[:,1],p[key][m.row])
            changes=values[:,2].astype(bool)
            assert np.array_equal(changes,~last[j,pos])
            output=p[key]
            choices[feed]=output;refs[feed]=previous[j,pos]
            need[feed]=changes
            check.append(dict(model=model,feed=feed,choices=len(m),
                extra_access=int(changes.sum()),files_with_additional_access=m.loc[changes,'file'].nunique(),
                mismatches=0,bounds_violations=0))
        for f,b in m.groupby('file'):
            h=b.iloc[0];idx=b.row.to_numpy();t=ix[idx]
            target=y[idx]
            teacher=declared[idx]==target
            own=choices['self'][idx]==target
            logged=choices['numeric'][idx]==target
            neural=nr[idx]==target
            ee=starts(neural);full=starts(teacher);issued=starts(own)
            for k in ('prefix','useful','full'):assert issued[k]==full[k]
            for feed,out in [('self',own),('logged',logged)]:
                r=old.loc[f,model,feed]
                assert r.lower-1.e-12<=out.mean()<=r.upper+1.e-12
            first=np.flatnonzero(~own);stop=first[0]+1 if len(first)else len(own)
            np.testing.assert_array_equal(choices['self'][idx[:stop]],declared[idx[:stop]])
            rows.append(dict(panel=h.panel,person=h.person,file=f,n=len(idx),model=model,
               canonical=int(b.canonical.all()),own_cal=int(not b.calibration_fallback.any()),
               teacher=teacher.mean(),self=own.mean(),numeric=logged.mean(),neural=neural.mean(),
               default=(refs['self'][t]==target).mean(),supplement=need['self'][t].mean(),
               complete=issued['full'],prefix=issued['prefix'],eeg_complete=ee['full'],eeg_prefix=ee['prefix'],
               protected=int(issued['full']>ee['full']),spoiled=int(issued['full']<ee['full']),
               teacher_only=(teacher&~own).mean(),self_only=(own&~teacher).mean(),
               before_repair=(own[:stop].sum()-neural[:stop].sum())/len(idx),
               after_repair=(own[stop:].sum()-neural[stop:].sum())/len(idx)))
    d=pd.DataFrame(rows);S.mkdir(exist_ok=True)
    d.to_csv(S/'files.csv',index=False)
    tests=[];report=[];orders=[]
    measures=['teacher','self','neural','numeric','default','supplement','teacher_only',
              'self_only','before_repair','after_repair']
    for view,df in [('complete',d),('length6',d[d.n==6]),('standard',d[d.canonical==1]),('own',d[d.own_cal==1])]:
        for (g,k),b in df.groupby(['panel','model']):
            w=b.copy()
            w[measures]=w[measures].mul(w.n,axis=0)
            t=w.groupby('person').sum(numeric_only=True)
            t[measures]=t[measures].div(t.n,axis=0)
            v=b.groupby('person')[['complete','prefix','eeg_complete','eeg_prefix']].mean()
            np.testing.assert_allclose(t.teacher-t.self,t.teacher_only-t.self_only,rtol=0,atol=1.e-13)
            np.testing.assert_allclose(t.self-t.neural,t.before_repair+t.after_repair,rtol=0,atol=1.e-13)
            meta=dict(panel=g,model=k,files=len(b),commands=b.n.sum())
            report.append(dict(**meta,cohort=view,people=len(t),**t[measures].mean().to_dict(),
                  **v.mean().to_dict(),rescued=b.protected.sum(),spoiled=b.spoiled.sum()))
            if view!='complete':continue
            for p1,p2 in [('teacher','self'),('self','neural')]:
                tests.append(dict(**meta,first=p1,second=p2,left=t[p1].mean(),right=t[p2].mean(),
                   **paired(t[p1]-t[p2],784)))
            orders.append(dict(**meta,people=len(t),ahead_before=(t.teacher>t.neural+1.e-12).sum(),
                    ahead_after=(t.self>t.neural+1.e-12).sum(),
                    before_only=((t.teacher>t.neural+1.e-12)&(t.self<t.neural-1.e-12)).sum(),
                    after_only=((t.teacher<t.neural-1.e-12)&(t.self>t.neural+1.e-12)).sum()))
    assert len(tests)==16
    correct(tests)
    for k,b in [('external',published),('primary',tests),('levels',report),('rank',orders),
                ('verification',check),('readout',[digest([S/'files.csv'])])]:tab(784,k,b)
    print(pd.DataFrame(tests)[['panel','model','first','second','left','right','change','wins','losses','holm']].round(6).to_string(index=False))
    print(pd.DataFrame(check).iloc[:,:5].to_string(index=False))


if __name__=='__main__':score()
