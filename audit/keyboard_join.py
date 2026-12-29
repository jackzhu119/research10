"""S637. Fixed EEG and identical test pairs. Vary only access to same-command training roles.
Not a claim about actual study practice. Transductive waveform grouping.
"""
import sys
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import pandas as pd,numpy as np
from first_order import ROOT,BASE,tab
from keyboard_clocks import GRAPH,files,signature
from keyboard_predict import PILOT,join,PRED,VIEW,material,read,save,digest,inventory
from keyboard_repair import key
from keyboard_exposure import OUT as EXACT,seal as exact_seal
from role_link import addresses,crossfit,same_pairs
from rest_compare import assess,holm

PLAN=BASE/'s637groups'
STORE=BASE/'s637out'
MODES=('native','shared','independent','given')
TAG=('same','quota','code')


def design(s,k):
    q=material(VIEW[s],k)
    return q['design'][~q['train']]


def prepare(job):
    s,i,v=job;k=join(*job)
    a=design(s,k)
    r,w,c=a.shape
    assert c==36 and w in (18,180)
    x=read(GRAPH/k)
    f=np.random.default_rng([626,i,v]).permutation(r*w)%5
    data=dict(fold=f)
    for mode in MODES:
        if mode=='given':
            g=np.repeat(np.arange(r),w)
            t=np.tile(np.arange(w),r)
            valid=True
        else:
            p=mode+'_distinct_'
            g=x[p+'group'];t=x[p+'time']
            valid=str(x[p+'status'])=='certified'
        # Only clocks from a score-free waveform reconstruction, or supplied groups.
        data[mode]=np.array(addresses(g,t,a.reshape(-1,c),w,valid),int).reshape(-1,w)
    assert len(data['given'])==r
    save(PLAN/k,**data)


def verify(write=False):
    signature();exact_seal()
    total=[]
    for s in PILOT:
        inventory(s)
        row=digest([PLAN/join(*j)for j in files(s)])
        total.append(dict(panel=s,**row))
    if write:tab(637,'seal',total)
    else:assert total==pd.read_csv(ROOT/'results/S637/seal.csv').to_dict(orient='records')


def forecast():
    for s in PILOT:
        for j in files(s):prepare(j)
    verify(True)


@lru_cache(60)
def prediction(name):
    with np.load(EXACT/(name+'.npz'))as a:return a['forced']


def readout(task):
    s,i,v=task;k=join(*task)
    a=design(s,k)
    r,w,c=a.shape
    plan=read(PLAN/k);fold=plan['fold']
    scores=read(PRED[s]/k)['scores']
    assert np.isfinite(scores).all()and scores.shape==(r,w)
    answers=read(VIEW[s]/'scoring'/k)['answer']
    rows=a.reshape(r*w,c)
    # Role oracle issues ONLY training rows to the specified diagnostic.
    def oracle(ix):
        return rows[ix,answers[ix//w]]
    info=dict(study=s,group='pilot'if i==PILOT[s]else 'held',person=i,visit=v)
    output=[];pair_tables=[]
    for mode in MODES:
        data=crossfit(rows,plan[mode],fold,oracle)
        output.append((mode,data))
    # Scoring starts after all predictions for this recording.
    y=a[np.arange(r),:,answers]
    pred=[prediction(key(b)+'_source'if s=='eye'else 'rectangular_won')[q]for b,q in zip(a,answers)]
    for mode,result in output:
        known=result['covered']
        for rule in TAG:
            label=result[rule].reshape(y.shape)
            ok=label>=0
            error=ok&(label!=y)
            pair=same_pairs(scores,y,fold.reshape(y.shape),label)
            b=dict(**info,access=mode,method=rule)
            d=pd.DataFrame(dict(**b,command=np.arange(r),rows=w,predicted=pred,
                   linked=known.reshape(r,w).sum(1),identifiable=(result['size'].reshape(r,w)==1).sum(1),
                   contradictory=result['contradictory'].reshape(r,w).sum(1),
                   forced=ok.sum(1),errors=error.sum(1),positives=y.sum(1),
                   forced_positive=((y==1)&ok).sum(1),forced_negative=((y==0)&ok).sum(1),
                   **pair))
            if mode=='given':
                assert not error.any()
                assert d.damaged.sum()==0
            if not known.any():
                assert not ok.any()
                np.testing.assert_array_equal(d.joint_hits,d.eeg_hits)
            pair_tables.append(d)
    all_table=pd.concat(pair_tables,ignore_index=True)
    all_table.to_csv(STORE/(k+'.csv'),index=False)
    return all_table


def do(workers):
    verify()
    STORE.mkdir(exist_ok=True)
    jobs=[j for s in PILOT for j in files(s)]
    with ProcessPoolExecutor(workers)as p:
        frames=list(p.map(readout,jobs))
    report(pd.concat(frames,ignore_index=True))


def report(dt):
    tests=[];levels=[];counts=[]
    dims=['study','group','access','method']
    fields='rows linked identifiable contradictory forced errors positives forced_positive forced_negative pairs eeg_hits forced_hits joint_hits repaired damaged determined empty'.split()
    t=dt.groupby(dims+['person'])[fields].sum().reset_index()
    assert (t.pairs>0).all()
    for z in ['eeg','forced','joint']:t['auc_'+z]=t[z+'_hits']/t.pairs
    t['rise']=t.auc_joint-t.auc_eeg
    t['coverage']=t.forced/t.rows
    t['hit']=t.forced_positive/t.positives
    t['reject']=t.forced_negative/(t.rows-t.positives)
    t['forced_error']=t.errors/t.rows
    t['unique_key']=t.identifiable/t.rows
    t.to_csv(STORE/'person.csv',index=False)
    for desc,g in t.groupby(dims):
        b=dict(zip(dims,desc))
        counts.append(dict(**b,people=len(g),**g[fields].sum().to_dict()))
        metric='auc_eeg auc_forced auc_joint coverage hit reject forced_error unique_key'.split()
        levels.append(dict(**b,**g[metric].mean().to_dict(),**assess(g.rise,637)))
        if b['access']=='native'and b['group']=='held'and b['method']=='code':
            tests.append(levels[-1])
    assert len(tests)==2
    for row,p in zip(tests,holm([r['p_sign']for r in tests])):row['holm']=p
    paircheck=dt.groupby(['study','person','visit','command'])
    assert (paircheck.pairs.nunique()==1).all()and(paircheck.eeg_hits.nunique()==1).all()
    comparison=[]
    for (s,group),d in dt[dt.method=='code'].groupby(['study','group']):
        w=d[d.access=='given']
        ref=w.groupby('person').predicted.mean()
        emp=w.groupby('person').forced.sum()/w.groupby('person').rows.sum()
        comparison.append(dict(study=s,group=group,n=len(ref),commands=len(w),folds=5,
          no_pairs=(w.pairs==0).sum(),empty_folds=int(w['empty'].sum()),
          observed_balanced=emp.mean(),expected_iid=ref.mean(),bias=(emp-ref).mean(),
          mae=(emp-ref).abs().mean(),blocked_forced=0,blocked_auc=.5))
    tab(637,'counts',counts);tab(637,'levels',levels);tab(637,'comparison',comparison)
    tab(637,'primary',tests)
    q=pd.DataFrame(tests)
    print(q[['study','n','coverage','auc_forced','auc_eeg','auc_joint','mean','lo','hi','holm']].round(6).to_string(index=False))
    print(pd.DataFrame(comparison).round(6).to_string(index=False))


if __name__=='__main__':
    if sys.argv[1]=='freeze':forecast()
    elif sys.argv[1]=='pilot':
        STORE.mkdir(exist_ok=True)
        for j in [('eye',1,1),('won',4,8)]:
            prepare(j);q=readout(j)
            assert len(q)==(30 if j[0]=='eye'else 7)*12
            print(j,'shape OK')
    elif sys.argv[1]=='score':do(int(sys.argv[2]))
    else:raise ValueError('mode')
