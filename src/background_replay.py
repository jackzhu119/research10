"""S465. Entire input replaced by unrelated fixation recordings.
Maintain one recipient per donor per panel, identical device pairing and folds.
"""
import sys
import numpy as np
import pandas as pd
from types import SimpleNamespace
from first_order import BASE,tab
from display_conventional import REST,DEVS,cut,event_erp,predict,records,donors
from command_traces import load,node
from common_commands import train,OUT as REAL
from frozen_schedule import erp_cache
from relative_times import MIN_ROWS,OFFSETS
from rotation_decomposition import save
from marker_inference import adjust
from appliance_eeg import interval,idx
from composition_scores import sign_test
from cyclic_check import evaluate
OUT=BASE/'s465out'

def panels():
    first=donors()
    z=pd.concat(pd.read_csv(s)for s in REST.glob('??/checks.csv'))
    rows=z[(z.condition=='fixing_before')&(z.usable==1)&(z.person!=1)]
    if rows.sha256.duplicated().any():raise ValueError('duplicate donor signals')
    ok=set(map(int,rows.person))
    reserve=sorted(ok&{42,43})
    allp=[]
    for start in [2,22]:
        dest={}
        for j in range(20):
            if j+start in ok:dest[j+2]=j+start
            elif reserve:dest[j+2]=reserve.pop(0)
        if len(dest)==20:allp.append(dest)
    assert len(allp)>=1 and len(set(p for x in allp for p in x.values()))==20*len(allp)
    # S463 panel uses all nonpilot reserves in sorted order. Record the
    # distinction explicitly when replacements are necessary.
    print('eligible',len(ok),'panels',len(allp),'panel 1 matches S463',int(first==allp[0]))
    return allp

def graph8(x):
    if x.ndim!=3 or x.shape[2]!=8 or not np.isfinite(x).all():raise ValueError('8 finite channels')
    a=np.packbits(x[:,1:]>x[:,:-1],2)[:,:,0]
    n,L=a.shape
    if L<MIN_ROWS:raise ValueError('short snippets')
    G=np.zeros((n,n),int)
    for r in range(n):
        left,lag=np.nonzero((a[:,:L-2]==a[r,0])&(a[:,1:L-1]==a[r,1])&(a[:,2:]==a[r,2]))
        for i,k in zip(left,lag):
            if i==r or k==0 or G[i,r]:continue
            if np.array_equal(a[i,k:],a[r,:L-k]):G[i,r]=k
    return G

def background(dev,d,k):
    # Reuse an existing S462 reference only to retrieve the routing order.
    actual=load(dev)
    n=len(actual.y)
    order=np.random.default_rng([462,1 if dev=='PC'else 2]).random((n,60)).argsort(1)
    fresh=np.empty((n,2,60,96),np.float32)
    edges=np.zeros((n,2,60,2),int)
    expected=np.zeros((n,60,2),int)
    assigned=np.zeros(n,int)
    for j,(p,unused,t,c,ans)in enumerate(records(dev)):
        # Discard the task samples. Donor CUT never receives that array.
        del unused
        path,=REST.glob('??/%02d.npz'%d[p])
        with np.load(path)as f:back=f['fixing_before']
        assert np.isfinite(back).all()and back.shape==(30720,8)
        for b in range(12):
            i=12*j+b
            key=[463,DEVS.index(dev),p,b,3]
            code=c[b,order[i]]
            roster=((code[:,None]==np.arange(36)//6)|(code[:,None]==6+np.arange(36)%6))
            assert np.array_equal(roster,actual.membership[i])and ans[b]==actual.y[i]
            assigned[i]=d[p]
            for h,mode in enumerate(('fixation','mismatched')):
                x=cut(None,t[b],mode,np.random.default_rng(key),back)[order[i]]
                fresh[i,h]=event_erp(x)
                edges[i,h]=node(graph8(x))
            # Time-derived expectation is QA only, after computing graph.
            u=np.diff(t[b]);limit=len(OFFSETS)-1-MIN_ROWS
            expected[i]=np.stack([np.r_[True,u>limit],np.r_[np.where(u<=limit,u,0),0]],axis=1)[order[i]]
    for j in range(5):
        assert not set(assigned[actual.fold==j])&set(assigned[actual.fold!=j])
    return actual,fresh,edges,expected,assigned

def predict_all(a):
    cache=erp_cache(a.X,a.Y,a.fold)
    out={}
    for j in range(5):
        which,p,coeff,_=train(a,cache,j)
        for key in ('schedule_real','joint_real','schedule_clock','joint_clock','schedule_disjoint','joint_disjoint','eeg','neutral'):
            out.setdefault(key,np.zeros((len(a.y),a.k)))[which]=predict(p[key])
    return out

def run(dev):
    panels0=panels()
    checks=[]
    for k,d in enumerate(panels0):
        a,fresh,edges,expected,assigned=background(dev,d,k)
        a.C[:,1:]=edges
        Z=predict_all(a)
        with np.load(REAL/(dev+'.npz'))as q:
            for field in ['schedule_real','joint_real','eeg','neutral']:
                np.testing.assert_array_equal(Z[field],predict(q[field]))
        S=dict(real_joint=Z['joint_real'],real_graph=Z['schedule_real'],eeg=Z['eeg'],
           mixed=Z['joint_clock'],mixed_random=Z['joint_disjoint'],frozen=Z['schedule_clock'],
           frozen_random=Z['schedule_disjoint'],restricted=Z['neutral'])
        for j,s in enumerate(['aligned','random']):
            b=SimpleNamespace(**vars(a))
            b.X=fresh[:,j]
            b.C=np.repeat(edges[:,j:j+1],3,axis=1)
            b.C[:,2,:,0]=1;b.C[:,2,:,1]=0
            P=predict_all(b)
            for name,raw in [('graph','schedule_real'),('joint','joint_real'),('oas','eeg')]:
                S[name+'_'+s]=P[raw]
        S['uniform']=np.ones_like(S['eeg'])/36
        dest=OUT/(dev+'_'+str(k)+'.npz')
        save(dest,person=a.people,y=a.y,fold=a.fold,donor=assigned,**S)
        save(OUT/'inputs'/dest.name,X=fresh,G=edges,expected=expected)
        def changes(x,y):return np.count_nonzero(np.any(S[x]!=S[y],axis=1))
        checks.append(dict(device=dev,panel=k+1,n=len(a.y),distinct_donors=len(set(assigned)),
            events=expected.shape[0]*expected.shape[1],
            aligned_root_errors=np.sum(expected[:,:,0]!=edges[:,0,:,0]),
            aligned_lag_errors=np.sum(expected[:,:,1]!=edges[:,0,:,1]),
            random_edges=(edges[:,1,:,1]!=0).sum(),random_lag_matches=((expected[:,:,1]==edges[:,1,:,1])&(expected[:,:,1]>0)).sum(),
            aligned_joint_changed=changes('mixed','real_joint'),aligned_graph_changed=changes('frozen','real_graph'),
            restricted_changed=changes('restricted','eeg')))
        assert checks[-1]['restricted_changed']==0
        print(dev,k+1,checks[-1],flush=True)
    pd.DataFrame(checks).to_csv(OUT/(dev+'_qc.csv'),index=False)

def report():
    tables=[];gains=[];pri=[];cyc=[];qc=[];pan=[]
    for dev in DEVS:
        q=pd.read_csv(OUT/(dev+'_qc.csv'));qc.append(q)
        scores=[];pool=[]
        for k in range(len(q)):
            with np.load(OUT/(dev+'_'+str(k)+'.npz'))as z:
                y=z['y'];p=z['person'];f=z['fold']
                S={i:v for i,v in z.items()if i not in ('person','fold','y','donor')}
            if k:
                np.testing.assert_array_equal(y,ref[0]);np.testing.assert_array_equal(p,ref[1])
                np.testing.assert_array_equal(f,ref[2])
            ref=(y,p,f)
            Z=pd.DataFrame({key:v[np.arange(len(y)),y]for key,v in S.items()})
            for model,v in Z.items():
                pan.append(dict(device=dev,panel=k+1,model=model,hits=v.sum(),n=len(y),
                        ties=np.sum(S[model].max(1)<1),micro=v.mean()))
            scores.append(Z.groupby(p).mean());pool.append(S['graph_aligned'])
        U=sum(scores)/len(q)
        meta=dict(device=dev,people=len(U),n=len(y),panels=len(q))
        ii=idx('all',[0]*len(U),seed=465)
        for model,v in U.items():tables.append(dict(**meta,model=model,**interval(v.to_numpy(),ii)))
        for i,(l,r)in enumerate([('graph_aligned','uniform'),('graph_aligned','graph_random'),('mixed','eeg'),
                                 ('mixed','mixed_random'),('joint_aligned','joint_random'),('oas_aligned','oas_random'),
                                 ('restricted','eeg'),('mixed','real_joint')]):
            v=(U[l]-U[r]).to_numpy();pos,neg,pv=sign_test(v)
            row=dict(**meta,left=l,right=r,pos=pos,neg=neg,sign_p=pv,**interval(v,ii))
            gains.append(row)
            if i<3:pri.append(row)
        foldrows,summ=evaluate(np.mean(pool,axis=0),y,p,f,dev,'graph_aligned')
        cyc.append(summ)
    for r,t in zip(pri,adjust([s['sign_p']for s in pri])):r['holm']=t
    for r,t in zip(cyc,adjust([s['replicated']for s in cyc])):r['holm']=t
    for k,v in [('accuracy',tables),('change',gains),('primary',pri),('controls',cyc),('checks',pd.concat(qc)),('panels',pan)]:
        tab(465,k,v)
    print(pd.DataFrame(tables).pivot(index='model',columns='device',values='estimate').round(5).to_string())

if __name__=='__main__':
    for s in sys.argv[1:]:
        if s=='report':report()
        else:
            assert s in DEVS
            run(s)
