"""S648. After inspecting the overlap counts, independently recompute with
a relational join and check how concentrated the informative contrasts are.
The observed online choices are a secondary, retrospective source check.
"""
import json,sys
from collections import Counter
from itertools import combinations
from pathlib import Path
import numpy as np,pandas as pd
from scipy.io import loadmat
from first_order import BASE,ROOT,tab
from support_replay import SRC,OUT,TAGS,EPS
from typing_packets import digest as receipt
from keyboard_sources import source_won,check,wonpath
from keyboard_windows import key_numbers,GRID,Z,digest,join


def records(g):
    f=SRC/(g+'.npz')
    x=pd.read_csv(ROOT/'results/S648/seal.csv').set_index('panel')
    assert receipt([f])==x.loc[g,['files','size','sha256']].to_dict()
    with np.load(f)as z:return dict(z)


def original_data(d):
    return pd.DataFrame(dict(u=d['person'],stage=d['phase'],slot=d['position'],y=d['target'],
                         idx=np.arange(len(d['person']))))


def participant_edges(df):
    h=df.merge(df,on=['stage','slot'],suffixes=['1','2'])
    return h[h.u1<h.u2].reset_index(drop=True)


def recheck(g):
    d=records(g)
    src=original_data(d)
    raw=participant_edges(src)
    keys=list(set(d)-{'target','person','phase','position','design'})
    reference=pd.read_csv(ROOT/'results/S648/estimates.csv')
    first=d['design'][:,0]
    d['first']=first/first.sum(1,keepdims=True)
    for m in ['position','same_first']:
        if m=='position':z=raw.copy()
        else:z=raw[(first[raw.idx1]==first[raw.idx2]).all(1)].copy()
        z['different']=(z.y1!=z.y2).astype(float)
        base=reference[(reference.panel==g)&(reference['match']==m)].set_index('measure')
        z['support']=z.different
        for h in ['first']+keys:
            p=d[h]
            diff=p[z.idx1]-p[z.idx2]
            i=np.arange(len(z))
            z[h+'_excess']=.5*(diff[i,z.y1]-diff[i,z.y2])
            assert (np.abs(z[h+'_excess'])<=z.different+EPS).all()
        if m=='position':
            # Direct enumeration over both independently chosen origins
            # for every common position, evaluated as all pairs of slots.
            rot=np.empty(len(z))
            for _,v in z.groupby(['u1','u2','stage']):
                rot[v.index]=(v.y1.values[:,None]!=v.y2.values[None,:]).mean()
            z['rotated_support']=rot
        metrics=[v for v in z if v=='support' or v=='rotated_support' or v.endswith('_excess')]
        a=z.groupby(['u1','u2'])[metrics].mean()
        np.testing.assert_allclose(a.mean().to_numpy(),base.loc[metrics,'value'],atol=EPS,rtol=0)
        if m=='position':
            sensitivity=a.reset_index()
            deletion=[sensitivity[(sensitivity.u1!=i)&(sensitivity.u2!=i)].support.mean()
                      for i in src.u.unique()]
            signatures=[];presence=Counter()
            for i,v in src.groupby('u'):
                runs=tuple(tuple(q.sort_values('slot').y)for _,q in v.groupby('stage'))
                signatures.append(runs)
                for run in set(runs):presence[run]+=1
            yield dict(panel=g,pairs=len(z),people=len(signatures),different=int(z.different.sum()),
                    min_delete=min(deletion),max_delete=max(deletion),
                    deletion_zero=sum(x==0 for x in deletion),
                    distinct_ordered=len(set(signatures)),
                    ignoring_run_order=len(set(tuple(sorted(v))for v in signatures)),
                    distinct_run_strings=len(presence),single_owner_strings=sum(v==1 for v in presence.values()),
                    complete_slots=int(src.groupby('u').size().max()),
                    full_people=sum(src.groupby('u').size()==src.groupby('u').size().max()))


def won():
    d=records('won');df=original_data(d)
    ref=np.stack([x.sort_values('slot').y.values for _,x in df.groupby('u')])
    common,n=Counter(map(tuple,ref)).most_common(1)[0]
    common=np.array(common)
    assert n==53 and (ref!=common).sum()==12
    mismatch=next(k for k,x in df.groupby('u')if not np.array_equal(common,x.sort_values('slot').y))
    # Re-inspect the original SET arrays on the pilot and differing recordings.
    # Verify text independently from only target-bearing event codes.
    files=source_won()[1]
    selected=files[(files.kind=='eeg.set')&(files.visit>=8)&files.i.isin([mismatch,4])]
    assert len(selected)==8
    roles=0;tests=0;reads=0
    for r in selected.to_dict('records'):
        path=wonpath(r)
        buf=path.read_bytes()
        check(r,buf)
        k=join('won',r['i'],r['visit'])
        note=json.loads((Z/'meta'/(k+'.json')).read_text())
        assert digest(path)==note['stamps']['eeg.set']
        src=loadmat(path,simplify_cells=True)
        code=src['event_sequence']
        ix=code!=0
        order=(code[ix].reshape(7,180)-1).astype(int)
        bits=(src['event_target'][ix].reshape(7,180)==1)
        assert np.isin(order,np.arange(12)).all()and (bits.sum(1)==30).all()
        candidates=(GRID[order]==bits[:,:,None]).all(1)
        assert (candidates.sum(1)==1).all()
        inferred=candidates.argmax(1)
        declared=key_numbers(src['text_to_spell'])
        transmitted=key_numbers(src['text_result'])
        np.testing.assert_array_equal(inferred,declared)
        with np.load(Z/'scoring'/k)as p:
            np.testing.assert_array_equal(inferred,p['answer'])
            np.testing.assert_array_equal(transmitted,p['observed'])
        np.testing.assert_allclose((transmitted==declared).mean(),src['online_acc'],atol=1.e-7)
        if r['i']==4:np.testing.assert_array_equal(inferred,common.reshape(4,7)[r['visit']-8])
        else:
            template=common.reshape(4,7)[[0,2,1,3]]
            np.testing.assert_array_equal(inferred,template[r['visit']-8])
        roles+=bits.size;tests+=len(inferred);reads+=1
    received=np.full(len(df),-1,int)
    for (i,v),r in df.groupby(['u','stage']):
        t=r.sort_values('slot')
        k=join('won',i,v)
        with np.load(Z/'scoring'/k)as f:
            np.testing.assert_array_equal(f['answer'],t.y)
            received[t.idx]=f['observed']
    assert (received>=0).all()
    z=participant_edges(df)
    output=np.eye(36)[received]
    i,j=z.idx1,z.idx2
    own=(output[i,z.y1]+output[j,z.y2])/2
    cross=(output[i,z.y2]+output[j,z.y1])/2
    alt=common[df.slot]
    different=df.y!=alt
    assert different.sum()==12
    assert (received==df.y).sum()==1391
    assert (alt==df.y).sum()==1500
    np.testing.assert_allclose(own.mean(),1391/1512)
    assert (np.abs(own-cross)<=(z.y1!=z.y2)).all()
    # Aggregate only. No raw participant-level flags in public output.
    return dict(people=df.u.nunique(),commands=len(df),online_hits=int((received==df.y).sum()),
      template_hits=int((alt==df.y).sum()),ordered_agreement=n,unique_run_sets=1,
      template_mismatches=int(different.sum()),files_rechecked=reads,targets_verified=tests,
      role_bits=roles,paired_online=own.mean(),crossed_online=cross.mean(),
      contrast=np.mean(own-cross),one_deletion_support=0)


if __name__=='__main__':
    rr=[]
    for g in TAGS:rr.extend(recheck(g))
    assert len(rr)==10
    tab(648,'concentration',rr)
    print(pd.DataFrame(rr)[['panel','distinct_ordered','ignoring_run_order','single_owner_strings','min_delete','max_delete']].round(5).to_string(index=False))
    row=won()
    tab(648,'online',[row])
    print(row)
