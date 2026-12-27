"""S481. Prespecified, training-free directional overlap score on seven releases."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from raw_bin_check import STORE,SINGLE,BOTH,BATCHES
from bin_control import censored,fixed_map
from marker_inference import read,metrics,adjust
from marker_views import CFG
from paired_exposure import exposures
from paired_response import model_mask
from neighbor_spans import tests
from appliance_eeg import idx,interval
from composition_scores import sign_test
from first_order import BASE,tab
from rotation_decomposition import save

OUT=BASE/'s481out'
KEYS=['outgoing','incoming','changed','changed_in','gaussian','gaussian_changed','clock','clock_in']
NAMES=SINGLE+BOTH


def views(g,src,ordinal,keys):
    """Match original local array order by stream and repetition number."""
    paths=sorted((STORE/g).glob('??/checks.csv'))
    if len(paths)!=BATCHES[g]:raise ValueError('incomplete replay')
    files={}
    for f in paths:
        for item in pd.read_csv(f).source:
            if item in files:raise ValueError('ambiguous stream')
            files[item]=f.parent/(item+'.npz')
    src=np.asarray(src);ix=np.asarray(ordinal)
    if set(files)!=set(src):raise ValueError('recording census mismatch')
    out={}
    for name in files:
        u=np.flatnonzero(src==name)
        with np.load(files[name],allow_pickle=False)as q:
            np.testing.assert_array_equal(ix[u],q['ordinal'])
            for k in keys:
                v=q[k]
                if k not in out:out[k]=np.empty((len(src),)+v.shape[1:],v.dtype)
                if len(v)!=len(u):raise ValueError('invalid number of rows')
                out[k][u]=v
    return out


def deployment(a,b,u,v,width):
    # The functions above have not joined any conditions to these predictions.
    if a.shape!=b.shape or u.shape!=v.shape or not np.array_equal(a[:,0].shape,u.shape):
        raise ValueError('expected paired real views and one surrogate per presentation')
    x,y=censored(a,width)
    r,s=censored(b,width)
    h,_=censored(u,width)
    k,_=censored(v,width)
    return dict(outgoing=x,incoming=y,changed=r,changed_in=s,gaussian=h[:,None],
                gaussian_changed=k[:,None])


def validate(t,pred,width):
    if t.shape!=(len(pred['outgoing']),12)or t.dtype.kind not in 'iu' or (np.diff(t)<=0).any():
        raise ValueError('ascending clocks')
    horizon=width//2+1
    x=np.minimum(np.diff(t),horizon)
    expected=np.column_stack([x,np.full(len(x),horizon)])[:,None]
    backward=np.column_stack([np.full(len(x),horizon),x])[:,None]
    return dict(clock=expected,clock_in=backward)


def prepare(g):
    rate=CFG[g][0]if g in SINGLE else 512
    width=fixed_map(rate)[1][-1]
    if g in SINGLE:
        _,m,z=read(g)
        src=m.source.to_numpy();ordinal=m['index'].to_numpy()
        selections={phase:ix for phase,kind,ix in tests(g,m,z)if kind=='no_pilot'}
        meta=pd.DataFrame(dict(unit=m.person,session=1))
        truth=z['labels']
    else:
        a=exposures(g)
        src=a.source;ordinal=a.ix
        groups=['solo']if g==BOTH[0]else['single','dual']
        selections={h:np.flatnonzero(model_mask(a,h)&(a.pair!=1))for h in groups}
        meta=pd.DataFrame(dict(unit=a.pair,session=a.session))
        truth=a.role>0
    bank=views(g,src,ordinal,['D','changed','gaussian','gaussian_changed','ticks'])
    pred=deployment(bank['D'],bank['changed'],bank['gaussian'],bank['gaussian_changed'],width)
    pred.update(validate(bank['ticks'],pred,width))
    if g in SINGLE:np.testing.assert_array_equal(np.diff(bank['ticks'])/rate,z['gaps'])
    else:np.testing.assert_array_equal(np.diff(bank['ticks']),a.D[:,:-1])
    save(OUT/(g+'_blind.npz'),source=src,ordinal=ordinal,**pred)
    return selections,meta,truth,pred


def compare(x,y):
    """Within-roster AUC over sensors. Never average the two EEGs before deployment."""
    if x.ndim!=3 or y.ndim!=2 or len(x)!=len(y)or x.shape[-1]!=y.shape[-1]:
        raise ValueError('scores and labels disagree')
    if y.dtype.kind!='b' or not np.isin(y.sum(1),[2,4]).all():raise ValueError('flags')
    return np.mean([metrics(s,y)['auc']for s in x.transpose(1,0,2)],axis=0)


def evaluate(g):
    sel,meta,y,p=prepare(g)
    scores=[];counts=[]
    for phase,ix in sel.items():
        cut=meta.iloc[ix].copy()
        cut['phase']=phase
        for key,a in p.items():cut[key]=compare(a[ix],y[ix])
        assert np.all(y[ix].sum(1)==(4 if phase=='dual' else 2))
        def bad(left,right):return int(np.sum(np.any(p[left][ix]!=p[right][ix],axis=(1,2))))
        counts.append(dict(release=g,phase=phase,units=cut.unit.nunique(),rosters=len(ix),
            sensors=len(ix)*p['outgoing'].shape[1],flags=int(y[ix].sum()),
            out_mismatch=bad('outgoing','clock'),in_mismatch=bad('incoming','clock_in'),
            gaussian_mismatch=bad('outgoing','gaussian'),perm_mismatch=bad('changed','gaussian_changed'),
            constant_after=int((np.ptp(p['changed'][ix],axis=2)==0).all(1).sum())))
        cut['ix']=ix
        scores.append(cut)
    pd.concat(scores,ignore_index=True).to_csv(OUT/(g+'.csv.gz'),index=False)
    pd.DataFrame(counts).to_csv(OUT/(g+'_validation.csv'),index=False)
    print(g,sum(r['rosters']for r in counts),'condition scores ready',flush=True)


def primary_set(g,p):
    return (p!='clean_training')&(p!='dual')


def person_means(frame,keys):
    return frame.groupby(['unit','phase','session'])[keys].mean().groupby(level=[0,1]).mean().groupby(level=0).mean()


def report():
    rows=[];conditions=[];effects=[];checks=[]
    for g in NAMES:
        d=pd.read_csv(OUT/(g+'.csv.gz'))
        checks.append(pd.read_csv(OUT/(g+'_validation.csv')))
        q=d[primary_set(g,d.phase)]
        for phase,a in [('pooled_within_unit',q),*d.groupby('phase')]:
            b=person_means(a,KEYS)
            base=dict(release=g,phase=phase,units=len(b),rosters=len(a))
            targets=rows if phase=='pooled_within_unit'else conditions
            I=idx(g,[0]*len(b),seed=481)
            for key in KEYS:
                targets.append(dict(**base,score=key,**interval(b[key].to_numpy(),I)))
            if phase=='pooled_within_unit':
                for key in ('changed','incoming'):
                    e=(b.outgoing-b[key]).to_numpy()
                    pos,neg,p=sign_test(e)
                    effects.append(dict(**base,left='outgoing',right=key,
                                pos=pos,neg=neg,p=p,**interval(e,I)))
    assert len(effects)==14
    for a,b in zip(effects,adjust([x['p']for x in effects])):a['holm']=b
    tab(481,'scores',rows);tab(481,'conditions',conditions)
    tab(481,'effects',effects)
    tab(481,'validation',pd.concat(checks,ignore_index=True))
    print(pd.DataFrame(rows).pivot(index='release',columns='score',values='estimate').round(5).to_string())
    print(pd.DataFrame(effects)[['release','right','estimate','ci025','ci975','holm']].to_string(index=False))


if __name__=='__main__':
    for group in sys.argv[1:]:
        if group=='summary':report()
        else:evaluate(group)
