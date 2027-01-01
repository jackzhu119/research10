"""S787-788. Localize clock-associated credit gains inside binary code classes."""
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from hashlib import sha256
from itertools import chain
import sys
import numpy as np,pandas as pd
from prefix_symmetry import group
from stop_clock import clocks
from layout_readout import paired,correct
from clinical_clock import (BASE,ROOT,tab,digest,PLAN,NUM,native,path,seal,METHODS,split_max)
from prior_link import JOIN,RECORDS,SUMMARY
import eye_first as gaze
import terminal_inflation as routine
import free_value as free

OUT=BASE/'s787classes'
BASIC=METHODS+['cutoff']
FOCAL={('J','PB'),('J','RC'),('H','CBGazeNo'),('M','CB'),('I','PB'),('I','CB')}
COLUMNS=['keys','classes','uniform','choices','symptoms','all_same','not_displayed','future_mask',
    'mass','within','between','gain','baseline','clock','cutoff','last','tv','max_single','cut_tv',
    'eeg_tv','first_tv','cutoff_tv','last_tv','clock_three','within_three','third_delta',
    'zero_class','output_baseline','output_clock','output_inside','baseline_error']


def check(num,k):
    return pd.read_csv(ROOT/f'results/S{num}/{k}.csv').iloc[0].to_dict()


def one(meta,m,step,evidence,p,coefficient,o,goal=None,eye=None):
    n,k=m.shape
    cutoff=2*step+154
    t=np.arange(n)*step
    shown=t<cutoff;early=m[shown]
    assert len(early)==(5 if step==64 else 7)and n*step>cutoff
    now,_,_=clocks(early,t[shown],int(cutoff),256)
    used,_,_=clocks(m,t,int(n*step),256)
    assert 0<=now<len(early) and used>=now
    a=np.stack([np.zeros(k),m[0],m[-1],m[used],m[now]])
    pred=split_max(evidence+coefficient*a)
    np.testing.assert_array_equal(pred[:4],p)
    if eye is not None:
        np.testing.assert_array_equal(eye[1],p[0])
        pred=np.vstack([pred,eye[0],eye[2]])
    z=group(early,pred);b=group(m[:3],pred)
    # Direct equal-pattern table, entirely separate grouping check.
    eq=np.all(early[:,:,None]==early[:,None,:],axis=0)
    exp=pred@eq/eq.sum(0)
    np.testing.assert_allclose(exp,z['projected'],rtol=0,atol=1.e-13)
    np.testing.assert_array_equal(eq.sum(0),z['size'])
    tv=z['tv'];res=z['residual'];projected=z['projected']
    np.testing.assert_allclose(tv[[0,1,4]],0.,rtol=0,atol=1.e-12)
    np.testing.assert_allclose(pred[0],b['projected'][0],rtol=0,atol=1.e-12)
    statement='intended' if goal is not None else 'issued'
    key=goal if goal is not None else o
    x=pred[:,key]
    gain=x[3]-x[0];within=res[3,key]-res[0,key]
    between=projected[3,key]-projected[0,key]
    assert abs(gain-within-between)<1.e-12
    if t[used]<cutoff:
        assert tv[3]<1.e-12
    if t[-1]<cutoff:
        assert tv[2]<1.e-12
    off=not early[:,key].any()
    if off:assert z['size'][key]==(~early.any(0)).sum()
    out=dict(**meta,reference=statement,keys=k,classes=z['classes'],uniform=z['uniform_code'],
      choices=z['size'][key],symptoms=int(tv[3]>1.e-12),all_same=int(z['size'][key]>1),
      not_displayed=int(off),future_mask=int(t[used]>=cutoff),
      mass=projected[3,key],within=within,between=between,gain=gain,
      baseline=x[0],clock=x[3],cutoff=x[4],last=x[2],
      tv=tv[3],max_single=z['max_single'][3],cut_tv=np.abs(pred[3]-pred[4]).sum()*.5,
      eeg_tv=tv[0],first_tv=tv[1],cutoff_tv=tv[4],last_tv=tv[2],
      clock_three=b['tv'][3],within_three=b['residual'][3,key],
      third_delta=x[3]-b['projected'][3,key],zero_class=int((~early.any(0)).sum()),
      output_baseline=pred[0,o],output_clock=pred[3,o],output_inside=res[3,o],
      baseline_error=abs(projected[0,key]-pred[0,key]))
    if eye is not None:
        out.update(gaze_alert=int(tv[5]>1.e-12),gaze_tv=tv[5],gaze=x[5],gaze_within=res[5,key],
                   gaze_group=projected[5,key],assisted_alert=int(tv[6]>1.e-12),
                   assisted=x[6],assisted_group=projected[6,key],assisted_within=res[6,key])
    return out


def clinical(g):
    n=NUM[g]
    f=PLAN/(g+'.csv')
    assert dict(meta=digest([f])['sha256'],**seal(g))==check(n,'seal')
    assert digest([JOIN,SUMMARY,RECORDS])==check(781,'readout')
    source=pd.read_csv(JOIN)
    meta=native(g);states=pd.read_csv(f)
    rows=[]
    for k,a in states.groupby('file'):
        label=source[source.relative_path==meta[k][0]].sort_values('trial_number')
        assert a.unseen.all()and len(a)==len(label)
        with np.load(path(g,k))as z:
            m=z['masks'];j=z['trial'];w=z['w'][0];p=z['prob'][0];beta=float(z['coefficient'])
        for i,(s,y)in enumerate(zip(a.itertuples(),label.itertuples())):
            t=dict(panel=g,condition=s.condition,person=s.person,visit=s.visit,file=k,action=i)
            rows.append(one(t,m[j==i],64,w[i],p[:,i],beta,y.native_output,y.code))
    return rows


def earlier(g):
    prior='S761/seal'if g!='I'else 'S762/eeg_seal'
    assert routine.seal(g)==pd.read_csv(ROOT/f'results/{prior}.csv').set_index('panel').loc[g].to_dict()
    out=[]
    if g=='H':
        q=check(755,'seal')
        assert all(q[x]==v for x,v in gaze.seal().items())
    for a in routine.included(g):
        if a['phase']!='Test':continue
        y,_,o=routine.answers(a)
        if g=='H':
            with np.load(gaze.name(a,gaze.OUT))as b:
                names=b['methods'].tolist()
                h=b['predicted'][[names.index(w)for w in ['gaze','three','jthree']]]
        with np.load(routine.clk.name(a,routine.OUT))as z:
            p=z['probability'][0];beta=float(z['coefficient']);u=z['evidence'][0]
        for j,(m,t,end)in enumerate(routine.clk.source(a)):
            assert (np.diff(t)==32).all() and end-t[-1]==32
            meta=dict(panel=g,condition=a['condition'],person=a['person'],visit=a['session'],file=a['index'],action=j)
            out.append(one(meta,m,32,u[j],p[:,j],beta,o[j],y[j],h[:,j]if g=='H'else None))
    return out


def separate(item):
    i,a=item
    r=(free.HOME/free.ID/a['file']).read_bytes()
    assert sha256(r).hexdigest()==a['sha256']
    _,states=free.state(r)
    stem=a['file'].split('/')[-1].removesuffix('.dat')+'.npz'
    with np.load(free.DATA/'design'/stem)as f:
        m=f['display']
    with np.load(free.OUT/f'{i:02}.npz')as f:
        q=f['prob'];w=f['evidence'];ix=f['indices'];pos=f['position'];person=int(f['person'])
    c=states['PhaseInSequence']==2
    first=np.flatnonzero(np.diff(c.astype(int),prepend=0)>0)
    end=np.flatnonzero(np.diff(c.astype(int),append=0)<0)+1
    t=np.flatnonzero(np.diff(states['StimulusBegin'],prepend=0)>0)
    y=states['SelectedTarget']
    beta=check(773,'plan')['coefficient']
    labels=pd.read_csv(free.prior/'audit.csv')
    b=labels[labels.file==i].set_index('trial')
    rows=[]
    for l,j in enumerate(ix):
        last=first[j+1]if j+1<len(first)else len(y)
        keys=np.unique(y[end[j]:last]);keys=keys[keys>0]
        if not len(keys):continue
        assert len(keys)==1 and b.loc[j,'valid']
        r=(t>=first[j])&(t<end[j])
        assert (np.diff(t[r])==32).all() and end[j]-t[r][-1]==32
        assert pos[l,2]==r.sum()
        meta=dict(panel='ds005028',condition=b.loc[j,'condition'],person=person,visit=0,file=i,action=j)
        rows.append(one(meta,m[r],32,w[l,0],q[l,0],beta,keys[0]-1))
    return rows


def tables(d,n):
    reports=[];tests=[];details=[]
    for (g,c),t in d.groupby(['panel','condition']):
        for variant,b in [('all',t),('never',t[t.not_displayed==1]),('future',t[t.future_mask==1]),
                    ('visible',t[t.future_mask==0])]:
            if not len(b):continue
            u=b.groupby(['person','visit'])[COLUMNS].mean().groupby('person').mean()if n==787 else b.groupby('person')[COLUMNS].mean()
            meta=dict(panel=g,condition=c,cohort=variant,reference=t.reference.iloc[0],
                      actions=len(b),people=len(u),alarms=b.symptoms.sum(),unexposed=b.not_displayed.sum())
            reports.append(dict(**meta,**u.mean().to_dict()))
            stat=paired(u.within,n)
            if (n==787 and g=='N'and variant in ['all','never'])or(n==788 and variant=='all'and ((g,c)in FOCAL or g=='ds005028')):
                tests.append(dict(**meta,**stat))
            stat.pop('p')
            details.append(dict(**meta,**stat))
    if n==787:
        f=d[d.panel=='F']
        for k,t in [('all',f),('never',f[f.not_displayed==1])]:
            p=t.groupby(['person','visit','condition']).within.mean().unstack().dropna()
            assert len(p)==30 and p.index.get_level_values(0).nunique()==10
            b=((p.Dyn+p.DynBigram)*.5-p.Static).groupby(level=0).mean()
            tests.append(dict(panel='F',condition='dynamic_minus_static',cohort=k,reference='intended',
                          actions=len(t),people=len(b),alarms=t.symptoms.sum(),unexposed=t.not_displayed.sum(),
                          **paired(b,n)))
    else:
        q=[]
        for c,t in d[d.panel=='H'].groupby('condition'):
            fields=[x for x in t if x.startswith(('gaze','assisted'))]
            b=t.groupby('person')[fields].mean()
            q.append(dict(condition=c,people=len(b),actions=len(t),**b.mean().to_dict()))
        tab(n,'specificity',q)
    assert len(tests)==(6 if n==787 else 9)
    correct(tests)
    for key,table in [('primary',tests),('levels',reports),('details',details)]:tab(n,key,table)
    print(pd.DataFrame(tests)[['panel','condition','cohort','actions','change','lo','hi','wins','losses','holm']].round(5).to_string(index=False))
    x=pd.DataFrame(reports);print(x[x.cohort=='all'][['panel','condition','baseline','gain','between','within','tv']].round(5).to_string(index=False))


def main(n):
    OUT.mkdir(exist_ok=True)
    f=OUT/f'{n}.csv'
    if n==787:
        d=pd.DataFrame(clinical('F')+clinical('N'))
        assert len(d)==1559
    else:
        assert n==788
        assert free.stamp()==check(773,'seal')
        with ProcessPoolExecutor(3)as p:
            a=list(chain.from_iterable(p.map(earlier,'JHIMK')))
            b=list(chain.from_iterable(p.map(separate,enumerate(free.tasks()))))
        assert len(a)==6426 and len(b)==1656
        d=pd.DataFrame(a+b)
    assert (d[['eeg_tv','first_tv','cutoff_tv','baseline_error']].abs()<1.e-12).all().all()
    assert abs(d.gain-d.within-d.between).max()<1.e-12
    d.to_csv(f,index=False);tab(n,'readout',[digest([f])])
    tables(d,n)


if __name__=='__main__':main(int(sys.argv[1]))
