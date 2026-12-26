"""S392. Compare ERP-only readout, documented suppression and joint access.
Split at source boundaries before modeling. Selected output never trains the model.
"""
from dataclasses import dataclass
from collections import defaultdict
import sys
import numpy as np
import pandas as pd
from first_order import BASE,tab
from marker_masks import fetch,VIEWS,scores,pmf
from mask_forensics import exact
from appliance_eeg import regularized_direction,fit_logit,idx,interval

OUT=BASE/'s392out'


@dataclass
class Episode:
    m:dict
    X:np.ndarray
    mask:np.ndarray
    shape:tuple

    @property
    def y(self):return self.m['cue']
    @property
    def key(self):return self.m['file_hash']
    @property
    def person(self):return self.m['person']
    @property
    def day(self):return self.m['session']
    @property
    def condition(self):return self.m['condition']
    @property
    def phase(self):return self.m['phase']


def load(g):
    items=[];audit=[];last=None
    for meta,A,shape in fetch(g):
        source=meta['file_hash']
        if last!=source:
            z=VIEWS/meta['folder']/('%03d'%meta['index'])
            with np.load(str(z)+'-x.npz')as a:x,ok=a['x'],a['supported']
            with np.load(str(z)+'-s.npz')as a:trial=a['trial']
            last=source
        sel=trial==meta['trial']
        assert len(A)==sel.sum()
        valid=(meta['status']=='usable')and bool(ok[sel].all())
        audit.append(dict(**meta,supported=int(ok[sel].sum()),eligible=int(valid)))
        if not valid:continue
        b=x[sel,4:,:].astype(float)
        post=b-b.mean(2,keepdims=True)
        assert np.isfinite(post).all()
        items.append(Episode(meta,post.reshape(len(A),-1),A.astype(bool),shape))
    return items,pd.DataFrame(audit)


def evidence(x,A,w):
    """Anonymous flash score, then physical membership only for routing."""
    score=x@w
    n=A.sum(0)
    return (A.T@(score-score.mean()))/np.maximum(n,1)


def design(A,shape):
    q=scores(A,shape)
    f=A.sum(0)/len(A)
    m=q['suppression'].astype(float)
    # Keep the learned geometric model fixed, examine pure count separately.
    return m-m.mean(),f-f.mean()


def suite(g):
    items,audit=load(g)
    files=defaultdict(list)
    for a in items:files[a.key].append(a)
    cache={}
    def fit(keys):
        keys=tuple(sorted(set(keys)))
        if keys not in cache:
            xs=[a for k in keys for a in files[k]]
            cache[keys]=regularized_direction(np.vstack([a.X for a in xs]),
                                     np.concatenate([a.mask[:,a.y]for a in xs]))
        return cache[keys]
    def train(keys,b):
        keys=set(keys)
        X=[];y=[]
        for f in sorted(keys):
            w=fit(keys-{f})
            for u in files[f]:
                M=u.mask[:b]
                z=evidence(u.X[:b],M,w)
                a,c=design(M,u.shape)
                X.append(np.stack([z,a,c],1))
                y.append(u.y)
        X=np.stack(X);y=np.array(y)
        X-=X.mean(1,keepdims=True)
        scale=np.sqrt(np.mean(X**2,axis=(0,1)));scale[scale<1e-12]=1.
        X/=scale
        return scale,fit_logit(X[:,:,:2],y),fit_logit(X[:,:,[0,2]],y),fit_logit(X[:,:,1:2],y)
    out=[];coverage=[]
    keys_all=sorted(files)
    for src in keys_all:
        ref=files[src][0]
        same=[a for a in items if a.person==ref.person and a.condition==ref.condition and a.phase=='Train'
              and a.key!=src and a.day==ref.day]
        groups={'test' if ref.phase=='Test' else 'leave_file':same}
        if ref.phase=='Train':
            groups['other_session']=[a for a in items if a.person==ref.person and a.condition==ref.condition
                        and a.phase=='Train'and a.day!=ref.day]
        for stage,S in groups.items():
            keys={a.key for a in S}
            assert src not in keys
            coverage.append(dict(g=g,person=ref.person,session=ref.day,stage=stage,condition=ref.condition,
                 test_n=len(files[src]),train_files=len(keys),train_n=len(S),usable=int(bool(S))))
            if not S:continue
            w=fit(keys)
            for budget,width in [('full',None),('prefix17',17)]:
                if width and any(len(a.mask)<width for a in S):continue
                if len(keys)>=2:
                    scale,jw,cw,sw=train(keys,width)
                for u in files[src]:
                    if width and len(u.mask)<width:continue
                    A=u.mask[:width];x=u.X[:width]
                    z=evidence(x,A,w);n=A.sum(0)
                    a,c=design(A,u.shape)
                    matches=exact(A,u.shape)
                    flag=len(matches)==1
                    k=len(z)
                    ans=np.eye(k)[matches[0]] if flag else np.ones(k)/k
                    base=pmf(z)
                    obs=dict(eeg=base,exclude_missing=pmf(np.where(n>0,z,-np.inf)),
                        prior=pmf(np.bincount([v.y for v in S],minlength=k)),
                        exact=ans,joint_exact=ans if flag else base,frequency=pmf(c))
                    if len(keys)>=2:
                        F=np.stack([z-z.mean(),a,c],axis=1)/scale
                        obs.update(joint=pmf(F[:,:2]@jw),zero_geometry=pmf(F[:,0]*jw[0]),
                             order=pmf(F[:,1]*sw[0]),joint_count=pmf(F[:,[0,2]]@cw))
                    for name,p in obs.items():
                        out.append(dict(**u.m,stage=stage,budget=budget,model=name,flag=int(flag),
                            accuracy=p[u.y],ties=int((p>0).sum()),own_exposure=n[u.y],
                            unknown=int((n==0).sum()),train_commands=len(S)))
    OUT.mkdir(exist_ok=True)
    audit.to_csv(OUT/(g+'_support.csv'),index=False)
    pd.DataFrame(coverage).to_csv(OUT/(g+'_coverage.csv'),index=False)
    pd.DataFrame(out).to_csv(OUT/(g+'_scores.csv'),index=False)
    print(g,audit.groupby(['phase','condition'])['eligible'].agg(['size','sum']).to_dict())


def summary(tags):
    scores_out=[];paired=[];avail=[];support=[]
    for g in tags:
        q=pd.read_csv(OUT/(g+'_support.csv'))
        for (phase,cond),v in q.groupby(['phase','condition']):
            support.append(dict(g=g,phase=phase,condition=cond,subjects=v.person.nunique(),
                files=v.file_hash.nunique(),blocks=len(v),usable=v.eligible.sum(),supported=v.supported.sum(),events=v.length.sum()))
        h=pd.read_csv(OUT/(g+'_coverage.csv'))
        for (stage,condition),v in h.groupby(['stage','condition']):
            avail.append(dict(g=g,stage=stage,condition=condition,people=v.person.nunique(),
                  test_blocks=v.test_n.sum(),train_available=(v.test_n*v.usable).sum(),
                  two_train_files=v.test_n[v.train_files>=2].sum()))
        d=pd.read_csv(OUT/(g+'_scores.csv'))
        for (stage,cond,budget),sel in d.groupby(['stage','condition','budget']):
            variants={'all':sel}
            if stage=='test' and (sel.flag==1).any():
                variants['flagged']=sel[sel.flag==1]
                variants['unflagged']=sel[sel.flag==0]
            for subset,v in variants.items():
                if not len(v):continue
                base=dict(g=g,condition=cond,stage=stage,budget=budget,subset=subset)
                for name,u in v.groupby('model'):
                    m=u.groupby('person').accuracy.mean()
                    scores_out.append(dict(**base,model=name,people=len(m),files=u.file_hash.nunique(),blocks=len(u),
                        tie_count=u.ties.mean(),micro=u.accuracy.mean(),weighted_by_trial_sum=u.accuracy.sum(),
                        **interval(m.to_numpy(),idx(g,[g]*len(m),seed=392))))
                T=v.pivot_table(index=['person','file_hash','trial'],columns='model',values='accuracy')
                for left,right in [('joint_exact','eeg'),('joint','eeg'),('joint','zero_geometry'),
                        ('exact','prior'),('eeg','exclude_missing'),('joint_count','eeg')]:
                    if left not in T or right not in T:continue
                    q=(T[left]-T[right]).dropna()
                    m=q.groupby(level=0).mean()
                    if len(q):paired.append(dict(**base,model=left,reference=right,people=len(m),blocks=len(q),
                           **interval(m.to_numpy(),idx(g,[g]*len(m),seed=392))))
    for key,v in [('accuracy',scores_out),('paired',paired),('availability',avail),('coverage',support)]:tab(392,key,v)
    print(pd.DataFrame(scores_out).query("budget=='full' and subset=='all'").pivot(index=['g','stage','condition'],columns='model',values='estimate').round(4).to_string())


if __name__=='__main__':
    if sys.argv[1]=='summary':summary(sys.argv[2:])
    else:
        for g in sys.argv[1:]:suite(g)
