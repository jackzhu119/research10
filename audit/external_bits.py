"""S678. Three independent recording sources and a frozen population model.

All recorded output-only nominations are generated before consulting the
corresponding assessment labels. An independent baseline in Cho has uncertain
chronology with respect to the imagery recordings.
"""
import sys,json
import numpy as np,pandas as pd
from rest_ready import (BASE,ROOT,VIEWS,CHECK,digest,save,tab,load_head,
                        measured,subset,MOTOR,FULL)
from direct_six import PRIOR,aggregate
from cue_check import direction,audit
from impact_value import finish,stats

OUT=BASE/'s678bits'
READ=BASE/'s678metrics'
SOURCES={'PhysioNet1_MI':[f'phy-{j:03d}'for j in range(1,110)],
         'Cho1_MI':[f'cho-{j:02d}'for j in range(2,53)],
         'Dreyer1_MI':[f'dreyer-{j:02d}'for j in range(2,88)]}


def verified(k,labels=False):
    m=json.loads((CHECK/(k+'.json')).read_text())
    f=VIEWS/('labels'if labels else'inputs')/(k+'.npz')
    assert m['key']==k and digest(f)==m['truth'if labels else 'inputs']
    with np.load(f)as a:return dict(a)


def freeze(k):
    a=verified(k)
    p=subset(FULL,MOTOR)
    q,x=[measured(a[v],p)for v in ['rest','task']]
    np.testing.assert_array_equal(a['ordinal'],np.arange(len(x))+1)
    assert len(q)==20 and np.all(np.isfinite(q))
    head=load_head(7)
    quiet=head.raw(q).mean(0)
    # Interface takes a bit vector only.
    bits=quiet>0
    check=direction(bits,1)
    assert check==np.sign(sum(map(int,bits))-10)
    task=head.raw(x).mean(0)
    with np.load(PRIOR/(k+'.npz'))as z:
        restored=z['intact']+quiet.sum()/52.
        mixed=z['mixed'].item()
    err=np.max(abs(task-restored))
    assert err<1.e-9 and np.array_equal(task>0,restored>0)
    save(OUT/(k+'.npz'),bits=bits,chosen=check,output=task>0)
    return len(task),err,mixed


def files(folder,g):
    return [folder/(k+'.npz')for k in SOURCES[g]]


def lock():
    results=[]
    for g,keys in SOURCES.items():
        a=pd.read_csv(ROOT/'results/S650/seal.csv').set_index('dataset')
        assert aggregate(files(PRIOR,g))==a.loc[g].to_dict()
        n,e,r=zip(*[freeze(k)for k in keys])
        results.append(dict(panel=g,people=len(keys),events=sum(n),worst=max(e),different_task_rate=sum(r),
                            **aggregate(files(OUT,g))))
    tab(678,'seal',results)


def participant(k):
    y=verified(k,True)['y'].astype(int)
    with np.load(OUT/(k+'.npz'))as a:
        v=direction(a['bits'],1);p=a['output']
        assert v==a['chosen']
    assert set(y)=={0,1}
    r=audit(y,p,v)
    # First scheduled command needs no new cue-selection policy.
    r['scheduled_first']=int(p[0]!=y[0]);r['events']=len(y)
    r['first_class']=y[0];r['first_position']=r['first_index']
    r['false_alarm']=int(r['hit']==0)
    r['tail_supported']=int(set(y[20:])=={0,1})
    if r['tail_supported']:
        z=audit(y[20:],p[20:],v)
        w=audit(y[20:],p[20:],direction(p[:20],1))
        r.update(tail=z['error'],prefix=w['error'],tail_random=z['random'])
    return r


def main():
    READ.mkdir(exist_ok=True)
    pri=[];lev=[];cont=[]
    for g,keys in SOURCES.items():
        a=pd.read_csv(ROOT/'results/S678/seal.csv').set_index('panel').loc[g]
        b=aggregate(files(OUT,g))
        assert b==a[list(b)].to_dict()
        t=pd.DataFrame([participant(k)for k in keys])
        assert t.events.sum()==a.events
        t.to_csv(READ/(g+'.csv'),index=False)
        hit=stats(t.hit,678)
        lev.append(dict(panel=g,n=len(t),events=t.events.sum(),ties=t.tie.sum(),
            equal_recall=t.tie_outcome.sum(),wrong_direction=t.false_alarm.sum(),
            hits=hit['mean'],hit_lo=hit['lo'],hit_hi=hit['hi'],
            selected_error=t.error.mean(),random_error=t.random.mean(),constant_best=max(t.left.mean(),t.right.mean()),
            first_selected=t.first_error.mean(),first_random=t.first_random.mean(),first_command=t.scheduled_first.mean(),
            first_constant_best=max(t.first_left.mean(),t.first_right.mean()),
            position=t.first_position.mean(),random_position=t.random_index.mean(),tail_supported=t.tail_supported.sum()))
        for value,base in [('error','random'),('error','left'),('error','right'),('first_error','first_random'),
                            ('first_error','first_left'),('first_error','first_right'),
                            ('first_error','scheduled_first'),('tail','prefix'),('tail','tail_random')]:
            sub=t[[value,base]].dropna()
            diff=sub[value]-sub[base]
            r=dict(panel=g,metric=value,control=base,selected=sub[value].mean(),
                   baseline=sub[base].mean(),**stats(diff,678))
            if base in ['random','first_random']:pri.append(r)
            cont.append({k:v for k,v in r.items()if k!='p_sign'})
    assert len(pri)==6
    finish(678,pri);tab(678,'levels',lev);tab(678,'controls',cont)


if __name__=='__main__':
    if sys.argv[1]=='lock':lock()
    elif sys.argv[1]=='read':main()
    else:raise ValueError()
