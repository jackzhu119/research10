"""S407. Repeat an unusually low null under independent continuous donor event origins."""
import sys,io,json,zipfile
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.stats import binomtest
from first_order import BASE,ROOT,tab
from appliance import streams
from appliance_native import sparse,digest
from bag_boundary import argprob
from donor_boundary import issued_means,permutation,evaluate_mean
from antisymmetric_lag import heads
from noise_pretraining import features
from lag_designs import arrays
from appliance_eeg import idx,interval

OUT=BASE/'s407out'
CACHE=BASE/'s407cache'


def channels(z):
    q=features(z)[0]
    return {key:argprob(a)for key,a in heads(q,6,71).items()if key!='even'}|dict(
               spatial=next(a for key,a,v,r in evaluate_mean(z,71)if key=='spatial'))


def run(seq):
    pool=list(streams(json.loads((BASE/'s281/BS.json').read_bytes())))
    rec=permutation(pool)
    origin=sorted(rec)
    index={v:i for i,v in enumerate(origin)}
    assert len(origin)==420
    seeds=[3870000+int.from_bytes(bytes.fromhex(h[:8]),'big')for h in origin]
    assert len(set(seeds))==420
    OUT.mkdir(exist_ok=True);CACHE.mkdir(exist_ok=True)
    def path(j):return OUT/('%04d.csv'%int(j))
    if seq==['list']:
        a=json.loads((ROOT.parent/'scratch/drive/jobs/Appliance-BS.json').read_bytes())
        print(json.dumps([j for j,b in enumerate(a['groups'],1)
          if any(x['sha256']in rec for x in b)and not path(j).is_file()]))
        return
    if seq==['check']:return summary()
    reference=arrays('BS')
    z={(k,v):r for k,v,r in zip(reference['key'],reference['view'],reference['X'])}
    for i in seq:
        p=CACHE/('Appliance-BS-%04d.zip'%int(i))
        out=[]
        with zipfile.ZipFile(p)as a:
            for item in json.loads(a.read('manifest.json'))['items']:
                h=item['sha256']
                if h not in rec:continue
                f,own,q=rec[h]
                b=a.read(item['member'])
                assert digest(b)==h
                m=loadmat(io.BytesIO(b),variable_names=['sig_vec','trigger'])
                x=np.ascontiguousarray(m['sig_vec'].T);t=m['trigger'].ravel()
                assert [digest(x),digest(t)]==q['hashes'] and sparse(own.stream,t)==q['clock']
                assert f.stream!=own.stream and f.person==own.person
                ids=np.array(f.digits)-1
                assert np.all(np.bincount(ids,minlength=6)==10)
                u=np.array(f.ticks)-f.ticks[0]
                j=index[h]
                for rep in range(17):
                    rng=np.random.default_rng(seeds[j] if not rep else [407,j,rep])
                    start=rng.integers(len(x))
                    H={'independent':rng.integers(len(x),size=len(ids))}
                    if rep<=4:H['circular']=start+u
                    for view,at in H.items():
                        w=x[(at[:,None]+np.arange(-100,300))%len(x)]
                        S=issued_means(w,ids)
                        pred=channels(S)
                        if rep==0:
                            assert np.allclose(z[f.stream,view],features(S)[0],atol=1e-9)
                            rev=channels(S[::-1])
                            for name,v in pred.items():assert np.allclose(v,rev[name][::-1])
                        for name,v in pred.items():
                            out.append(dict(key=f.stream,person=f.person,rep=rep,view=view,method=name,
                                tie=int(np.sum(v>0)!=1),first=ids[0],last=ids[-1],cue=f.cue-1,guess=v.argmax(),
                                first_hit=v[ids[0]],last_hit=v[ids[-1]],cue_hit=v[f.cue-1]))
        assert out and not path(i).exists()
        tmp=path(i).with_suffix('.part')
        pd.DataFrame(out).to_csv(tmp,index=False)
        tmp.replace(path(i))
        assert not p.is_symlink()and p.parent==CACHE
        p.unlink()


def summary():
    d=pd.concat([pd.read_csv(p)for p in OUT.glob('*.csv')])
    assert len(d)==420*4*22 and not d.duplicated(['key','view','method','rep']).any()
    trials=[];draws=[];counts=[]
    for (v,m),a in d.groupby(['view','method']):
        for rep,q in a.groupby('rep'):
            assert len(q)==420 and q.key.nunique()==420
            tail=binomtest(int(q.first_hit.sum()),len(q),1/6).pvalue if v=='independent' and not q.tie.any() else np.nan
            draws.append(dict(view=v,method=m,rep=rep,n=len(q),ties=q.tie.sum(),first=q.first_hit.mean(),
                       cue=q.cue_hit.mean(),last=q.last_hit.mean(),reference_tail=tail))
        for split,q in [('original',a[a.rep==0]),('redraw',a[a.rep!=0]),('combined',a)]:
            for h in ('first_hit','last_hit','cue_hit'):
                r=q.groupby('person')[h].mean()
                trials.append(dict(view=v,method=m,split=split,stat=h,people=len(r),replicates=q.rep.nunique(),
                              **interval(r.to_numpy(),idx('BS',['BS']*len(r),seed=407))))
            if m=='frozen':
                for (actual,guess),n in q.groupby(['first','guess']).size().items():
                    counts.append(dict(view=v,split=split,truth=actual,guess=guess,count=n))
    tab(407,'summary',trials);tab(407,'draws',draws);tab(407,'counts',counts)
    print(pd.DataFrame(trials).query("method=='frozen' and stat=='first_hit'").round(5).to_string(index=False))


if __name__=='__main__':
    assert sys.argv[1]=='BS'
    run(sys.argv[2:])
