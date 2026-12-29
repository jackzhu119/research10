"""S613. Check a prospective metadata prediction, then test identifiability separately."""
import sys,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from tess_features import Parts,CHECK,BASE,ROOT,tab
from tess_trace import TRACE,lookup,log_fields
from feedback_audit import certify,prefixes,syntax
from rest_sources import digest
from rotation_decomposition import save

HERE=BASE/'s613audit'


def details(d):
    """Original log counters, including the repeated subgroup's spelling change."""
    f=HERE/f'log{d}.csv'
    HERE.mkdir(exist_ok=True)
    if not f.exists():
        r=pd.read_csv(TRACE/f'summary{d}.csv')
        r=r[r.status=='available']
        rows=[]
        if d==3:
            # S608 had columns for the short spelling only. The pre-alias
            # S612 parser required those exact fields for every available run.
            original=pd.read_csv(CHECK/f'audit{d}.csv').set_index('code')
            for a in r.itertuples():
                b=original.loc[a.code]
                rows.append(dict(code=a.code,predicted='cross',h0=b.lh_threhsold_hits,h1=b.rh_threhsold_hits,
                    w0=b.lh_wronghits,w1=b.rh_wronghits))
        else:
            with zipfile.ZipFile(Parts(d))as z:
                names=set(z.namelist())
                for a in r.itertuples():
                    e=z.infolist()[a.j]
                    log,_,term=lookup(e,names,e.filename[:-4])
                    assert term==a.link
                    raw=log_fields(z.read(log))
                    key=syntax(raw.keys())
                    w='threhsold_wronghits' if key=='same' else 'wronghits'
                    rows.append(dict(code=a.code,predicted=key or 'unknown',
                        h0=raw['lh_threhsold_hits'],h1=raw['rh_threhsold_hits'],
                        w0=raw['lh_'+w],w1=raw['rh_'+w]))
        pd.DataFrame(rows).to_csv(f,index=False)
    return pd.read_csv(f).set_index('code')


def row(r,b):
    with np.load(TRACE/f'd{r.d}'/(r.code+'.npz'))as h:values={k:h[k]for k in h.files}
    with np.load(CHECK/f'd{r.d}'/(r.code+'.npz'))as h:y=h['y'].astype(int);hit=(h['result']==3).astype(int)
    h=np.array([b.h0,b.h1]);w=np.array([b.w0,b.w1])
    assert np.array_equal(h,h.astype(int))and np.array_equal(w,w.astype(int))
    theta,p,n=[values[k]for k in ('criteria','p','length')]
    only=prefixes(p,n,theta)
    checks=certify(p,n,theta,y,hit,h.astype(int),w.astype(int))
    pred=next((v for v in checks if v.alignment==b.predicted),None)
    viable=[v for v in checks if v.complete]
    strict=[v for v in checks if v.strict]
    same_choice=len({v.choice for v in viable})==1
    same_counts=len({(v.hits,v.wrong,v.timeouts)for v in viable})==1
    signed=int(np.sum(hit[y==1])-np.sum(hit[y==0]))
    candidate=dict(d=r.d,code=r.code,person=r.person,link=r.link,prediction=b.predicted,trials=len(y),
        hits=int(hit.sum()),miss=int(w.sum()),timeout=int(len(y)-hit.sum()-w.sum()),
        prefix=len(only),prefix_predicts=int(len(only)==1 and only[0]==b.predicted),
        compatible=len(viable),which='|'.join(v.alignment for v in viable),strict=len(strict),
        singleton_ps=int(len(viable)==1 and viable[0].strict),nonzero_imbalance=int(signed!=0),
        same_direction=int(np.sign(signed)==np.sign(b.h1-b.h0)),different_criteria=int(theta[0]!=theta[1]),
        same_choice=int(same_choice),same_counts=int(same_counts),
        predicted_complete=int(pred is not None and pred.complete),predicted_strict=int(pred is not None and pred.strict),
        errors_if_same=checks[0].mismatched,errors_if_cross=checks[1].mismatched,
        predicted_errors=pred.mismatched if pred else np.nan,
        prediction_early=pred.earlier if pred else np.nan,first_bad=int(pred is not None and not pred.prefix))
    if same_choice:
        a=np.array(viable[0].choice)
        assert np.array_equal(hit,a==y)
        assert (a<0).sum()==candidate['timeout']
        dur=values['duration'];timeouts=dur[a<0]
        candidate.update(timeout_min=timeouts.min()if len(timeouts)else np.nan,
             timeout_max=timeouts.max()if len(timeouts)else np.nan,
             nonhits_before_seven=int(np.sum((hit==0)&(dur<7))),
             early_timeouts=int(np.sum(timeouts<7)),late_errors=int(np.sum((a>=0)&(hit==0)&(dur>=7))),
             below_one=int(np.sum(dur<1)))
        save(HERE/f'd{r.d}'/(r.code+'.npz'),y=y,choice=a,duration=dur)
    return candidate


def table(q):
    a=q[q.compatible>0]
    h=a[a.same_choice==1]
    total=h.trials.sum()
    return dict(people=q.person.nunique(),runs=len(q),trials=q.trials.sum(),
        syntax_pass=q.predicted_complete.sum(),syntax_strict=q.predicted_strict.sum(),
        syntax_unknown=(q.prediction=='unknown').sum(),syntax_status_errors=q.predicted_errors.sum(min_count=1),
        syntax_earlier=q.prediction_early.sum(min_count=1),same_errors=q.errors_if_same.sum(),cross_errors=q.errors_if_cross.sum(),
        unique=(q.compatible==1).sum(),both=(q.compatible==2).sum(),neither=(q.compatible==0).sum(),
        strict_unique=(q.strict==1).sum(),robust_unique=q.singleton_ps.sum(),prefix_unique=(q.prefix==1).sum(),
        prefix_both=(q.prefix==2).sum(),prefix_neither=(q.prefix==0).sum(),prefix_predicts=q.prefix_predicts.sum(),
        unequal=q.different_criteria.sum(),unique_response=q.same_choice.sum(),unique_counts=q.same_counts.sum(),
        nonzero=q.nonzero_imbalance.sum(),reversed=((q.nonzero_imbalance==1)&(q.same_direction==0)).sum(),
        identified_trials=total,hits=h.hits.sum(),wrong=h.miss.sum(),timeout=h.timeout.sum(),
        early_timeouts=h.early_timeouts.sum(),late_errors=h.late_errors.sum(),
        timeout_min=h.timeout_min.min(),timeout_max=h.timeout_max.max(),
        hit_rate=h.hits.sum()/total if total else np.nan,
        correct_per_command=h.hits.sum()/(h.hits.sum()+h.miss.sum())if h.hits.sum()+h.miss.sum()else np.nan)


def run(d):
    b=details(d)
    v=pd.read_csv(TRACE/f'summary{d}.csv')
    r=pd.DataFrame([row(t,b.loc[t.code])for t in v[v.status=='available'].itertuples()])
    r.to_csv(HERE/f'records{d}.csv',index=False)
    totals=[];by=[]
    for key,q in r.groupby('link'):
        totals.append(dict(archive=d,link=key,**table(q)))
        for name,s in q.groupby('prediction'):by.append(dict(archive=d,link=key,prediction=name,**table(s)))
    tab(613,'checks'+str(d),totals)
    tab(613,'schema'+str(d),by)
    print(pd.DataFrame(by)[['archive','link','prediction','runs','trials','syntax_pass','syntax_status_errors',
          'unique','both','neither','robust_unique','prefix_unique','unique_response','hits','wrong','timeout']].to_string(index=False))


if __name__=='__main__':
    for d in sys.argv[1:]:run(int(d))
