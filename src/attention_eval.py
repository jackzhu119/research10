"""S286. Transfer a response filter across distinct tasks and display scales.

If the alternatives are (object,letter) and (letter,object), the signed
linear evidence difference is exactly (o-l)' (X1-X2) w. It is also the
difference of two single-visit linear scores. With the same linear filter,
there is no decision benefit attributable solely to subtraction. The
benefit under study is in what can be learned or canceled. Empirical
comparisons with a separately fitted filter address a different question.
"""
import numpy as np
import pandas as pd
from pathlib import Path
import sys
from attention_design import DATA,tables,unpack,ROOT
from response_pairs import read,Pair,anchor,STUDIES,SCALP
from response_test import labels,supervised
from stats_common import describe,holm

def calculate(u,d,w,rotation=0):
    a=np.roll(d.B[:,0].astype(float)-d.B[:,1],rotation)
    n=len(w)
    x,z=u.x[:,:n],u.z[:,:n]
    one=float(a@(x@w));two=float(a@(z@w))
    joint=float(a@((x-z)@w))
    np.testing.assert_allclose(one-two,joint,rtol=1.e-10,atol=1.e-9)
    if not a.any():assert one==two==joint==0
    return one,two,joint

def outcome(vals,i,first,label,meta):
    x,z,t=vals
    s=1-2*int(label)
    h=lambda a:.5+.5*np.sign(a)
    return dict(**meta,model=first,score=t,correct=h(t*s),own_first=h(x*s),own_second=h(-z*s),
        separate=(h(x*s)+h(-z*s))/2,aligned=t*s,phase_logit=t*(-1)**int(i))

def learn(base,study):
    keys,q,d=read(base,study)
    v=labels(base,study,keys,q,d)
    b=3*len(SCALP)
    early=[Pair(z.display,z.x[:,:b],z.z[:,:b])for z in q]
    return dict(paired=supervised(q,v,d).w,early=supervised(early,v,d).w,
        separate=supervised(q,v,d,False).w)
def history(base,k):
    ref=pd.read_csv(base/'s286a/receipts.csv')
    prev=ref[ref.dataset!=k]
    out={};summary=[]
    for f,b in tables(base,k):
        p=f.split('/')[0]
        d=unpack(b)
        starts=d.time_stimon.to_numpy(float).reshape(96,36)
        rts=d.rt.to_numpy(float);rts=rts[np.isfinite(rts)&(rts>0)]
        # Deployment interpretation not assigned to a keypress timestamp.
        # One keypress can fall in more than one presentation window.
        delays=np.sort(rts)
        def number(a,b):
            return np.searchsorted(delays,starts+b)-np.searchsorted(delays,starts+a)
        response=(number(.2,1.)>0)
        phase=int(d.condition.iloc[0])
        choice=d.is2back.to_numpy(int).reshape(96,36)
        for a,e in [(0,.35),(.35,.75),(.75,1.),(.2,1.)]:
            seen=number(a,e)>0
            summary.append(dict(dataset=k,person=p,start=a,end=e,
               on=seen[choice==1].mean(),off=seen[choice==0].mean(),positive_times=len(rts),
               distinct_times=len(np.unique(rts))))
        script=ref[(ref.dataset==k)&(ref.person==p)].script.iloc[0]
        lib=prev[prev.script==script]
        common=len(lib)>0
        score=lambda freq:.5+np.sign(freq-.5)*(phase-.5)
        out[p]=dict(press=response,phase=phase,shared=common,
              majority=score(prev.phase.mean()),script=score(lib.phase.mean())if common else .5)
    return out,pd.DataFrame(summary)

def evaluate(base,study,weights):
    keys,post,d=read(base,study)
    k0,pre,_=read(base,study,'pre')
    assert k0==keys
    # No button times or experimental cue labels until after all EEG scores.
    signals=[]
    for u,v in zip(post,pre,strict=True):
        assert u.display==v.display
        design=d[u.display]
        r={'anchor':calculate(u,design,anchor())}
        for name,bank in weights.items():
            w=bank['paired']
            for view,score in [('paired',w),('early',bank['early']),('separate',bank['separate'])]:
                r[name+'_'+view]=calculate(u,design,score)
            r[name+'_rotation']=calculate(u,design,w,18)
            r[name+'_pre']=calculate(v,design,w)
        signals.append(r)
    answers=labels(base,study,keys,post,d)
    record,rt=history(base,STUDIES[study])
    rows=[]
    for (person,i,j),u,(y,z),values in zip(keys,post,answers,signals,strict=True):
        assert y+z==1
        base0=record[person]
        assert (base0['phase']^int(i%2))==y
        b=d[u.display].B
        m=b[:,0].astype(float)-b[:,1]
        press=base0['press']
        fire=press[[i,j]]
        a=fire@m
        values['button']=(a[0],a[1],a[0]-a[1])
        tag=dict(study=study,person=person,first_index=i,second_index=j,
             contrast=int(np.sum(m!=0)),press=int(fire[:,m!=0].sum()),phase=base0['phase'],
             shared=base0['shared'],script=base0['script'],majority=base0['majority'])
        for label,score in values.items():rows.append(outcome(score,i,label,y,tag))
    return pd.DataFrame(rows),rt

def report(w,rt,out):
    key=['study','model']
    fields=['correct','own_first','own_second','separate','aligned']
    r=[]
    for subset,s in [('all',w),('nonzero',w[w.contrast>0]),('tie',w[w.contrast==0]),
            ('keypress',w[(w.press>0)&(w.contrast>0)]),('no_keypress',w[(w.press==0)&(w.contrast>0)]),
            ('shared',w[w.shared]),('unseen',w[~w.shared])]:
        a=s.groupby(key+['person'])[fields].mean().groupby(key).mean()
        r.append(a.join(s.groupby(key).agg(records=('person','nunique'),pairs=('correct','size'))).assign(part=subset))
    scores=pd.concat(r)
    scores.to_csv(out/'transfer.csv')
    print(scores[scores.part=='all'].round(5).to_string())
    q=w.groupby(key+['person']).agg(logit=('phase_logit','sum'),phase=('phase','first'),
        schedule=('script','first'),majority=('majority','first'),shared=('shared','first'))
    q['recovered']=.5+.5*np.sign(q.logit)*(1-2*q.phase)
    h=q.groupby(key).agg(records=('logit','size'),phase_recovered=('recovered','mean'),
              across_script=('schedule','mean'),prior=('majority','mean'))
    h.to_csv(out/'phase.csv');print(h.round(5).to_string())
    rt.groupby(['dataset','start','end']).mean(numeric_only=True).to_csv(out/'response.csv')
    tests=[]
    for study,v in w.groupby('study'):
        a=v.groupby(['person','model']).correct.mean().unstack()
        comparisons=[('speller-flat',a.spell_paired-.5),('speller-rotation',a.spell_paired-a.spell_rotation)]
        if study=='rsvp2':
            comparisons.extend([('rsvp-flat',a.rsvp_paired-.5),('rsvp-separate',a.rsvp_paired-a.rsvp_separate)])
        for label,z in comparisons:tests.append(dict(study=study,contrast=label,**describe(z)))
    t=pd.DataFrame(tests)
    for k in ('p','sign_p'):t['holm_'+k]=holm(t[k])
    t.to_csv(out/'tests.csv',index=False)
    print(t[['study','contrast','estimate','lo','hi','positive','negative','holm_p','holm_sign_p']].round(6).to_string(index=False))
def run(base):
    out=ROOT/'results/S286';d=base/'s286';d.mkdir(exist_ok=True)
    weights=dict(spell=learn(base,'spell17'))
    a,t=evaluate(base,'rsvp1',weights)
    weights['rsvp']=learn(base,'rsvp1')
    b,r=evaluate(base,'rsvp2',weights)
    w=pd.concat([a,b],ignore_index=True);rt=pd.concat([t,r],ignore_index=True)
    w.to_csv(d/'scores.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    rt.to_csv(d/'response.csv',index=False)
    np.savez(d/'directions.npz',**{s+'_'+k:f for s,v in weights.items()for k,f in v.items()})
    report(w,rt,out)
if __name__=='__main__':run(Path(sys.argv[1]))
