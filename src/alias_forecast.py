"""S599. Same-mask alternative evidence with a fixed observation deadline.
No test flags or instruction are used, even to select the offered pairs.
"""
import numpy as np
import pandas as pd
from alias_resolver import fingerprints,credits,resolve
from guard_score import fits,read,TAGS,BASE,ROOT,tab
from rotation_decomposition import save
from typing_packets import digest

OUT=BASE/'s599out'
MODES=['guard','eeg','prior']


def equal(a):
    return (a[:,:,None]==a[:,None,:]).all(0)


def unassisted(v):
    mask=v>=v.max()-1.e-10
    return mask/mask.sum()


def predict(z,j,lee,verify):
    period=int(z['period'])
    a=z['layout'][j,:period].astype(int)
    score=z['scores'][[5,0,1],j,:period]
    t=z['tick'][j]
    clock=900 if lee else 154
    assert len(t)>period
    eps=np.arange(period)
    mask=np.ones((36,36),bool)
    aux=[];nslots=[];inform=[]
    for k in range(1,period+1):
        stop=t[:k].max()
        valid=(eps<k)&(t[:period]+clock<=stop)
        if stop>=t[k:].min():valid[:]=False
        mask&=a[k-1,:,None]==a[k-1,None,:]
        m=fingerprints(a,valid)
        # A candidate's auxiliary vector never uses a direct positive.
        assert not m[a==1].any()and not m[~valid].any()
        m2=np.rint(m*720720).astype(int)  # common multiple for comparisons up to 16 slots
        differ=(m2[:,:,None]!=m2[:,None,:]).any(0)
        aux.append(score[0]@m)
        nslots.append(valid.sum())
        inform.append((mask&differ).sum(1))
    data=dict(layout=a,aux=np.stack(aux),inform=np.stack(inform),usable=np.array(nslots))
    u=z['first'][0,j]
    np.testing.assert_allclose(score[1]@a,u,atol=1.e-11)
    baseline=unassisted(u)
    data['baseline']=baseline
    if not lee:
        assert mask.sum()==36
        np.testing.assert_array_equal(credits(u,aux[-1],a),baseline)
        return data
    early=eps<7
    assert t[11]==max(t[:period])and min(t[period:])>t[11]and (t[11]-t[:7]>=900).all()
    assert np.sum(mask)==54
    f=fingerprints(a,early)
    five=z['layout'][j]
    v=z['full'][0,j]
    np.testing.assert_array_equal(credits(v,score[0]@f,five),unassisted(v))
    evidence=score@f
    output=np.stack([credits(u,b,a)for b in evidence])
    if verify:
        np.testing.assert_array_equal(output[0],resolve(a,score[1],score[0,:7]))
        np.testing.assert_allclose(f.sum(0),0.,atol=1.e-13)
    assert not output[:,baseline==0].any()
    if np.count_nonzero(baseline)==1:assert (output==baseline).all()
    np.testing.assert_allclose(output.sum(1),1.)
    data.update(evidence=evidence,output=output,elapsed=t[11]-t[6])
    return data


def seal():
    return digest(list(OUT.glob('*.npz')))


def run():
    stats=[]
    for q in fits().itertuples():
        if q.panel not in ['Lee',*TAGS]or q.branch!='native':continue
        x=read(q)
        rows=[predict(x,j,q.panel=='Lee',j==0)for j in range(q.commands)]
        values={k:np.stack([u[k]for u in rows])for k in rows[0]}
        save(OUT/(q.key+'.npz'),**values)
        stats.append(dict(panel=q.panel,head=q.head,p=q.person,n=q.commands,
                    old_ties=((values['baseline']>0).sum(1)>1).sum(),
                    elapsed=values['elapsed'].min()if q.panel=='Lee'else None,
                    informative=(values['inform']>0).sum(),available=values['inform'].size))
    frame=pd.DataFrame(stats)
    out=frame.groupby(['panel','head']).agg(people=('p','nunique'),commands=('n','sum'),
        baseline_ties=('old_ties','sum'),elapsed_min=('elapsed','min'),
        prefix_options=('available','sum'),informative=('informative','sum')).reset_index()
    tab(599,'coverage',out)
    print(out.to_string(index=False))
    h=seal();tab(599,'seal',[h]);print(h)


if __name__=='__main__':run()
