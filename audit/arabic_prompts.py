"""S495-496. Separate order, documented requests and recorded binary fields in the 5 by 6 task."""
from pathlib import Path
from itertools import combinations
import hashlib,re
import numpy as np
import pandas as pd
from first_order import BASE,tab
from public_spellers import FOLDER as BIDS
from prompt_sources import FOLDER,K
from rotation_decomposition import save

# Literal physical left to right cells transcribed from doi:10.1371/journal.pone.0146282.g001.
BOARD=('جثتبأ','رذدخح','ضصشسز','فغعظط','نملكق','.,يوه')
KEYS={s:(1+j,6+i)for i,row in enumerate(BOARD)for j,s in enumerate(row)}
VARIANTS={'ا':'أ','ة':'ت'}
OUT=BASE/'s495out'


def prompts():
    lines=(FOLDER/'30084/Description.txt').read_text(encoding='utf-8-sig').splitlines()
    txt=[''.join(re.findall('[\u0621-\u064a]',l))for l in lines if re.search('[\u0621-\u064a]',l)]
    if list(map(len,txt))!=[14]*4:raise ValueError('request length')
    return {j+1:s for j,s in enumerate(txt)}


def table():
    rows={}
    for path in sorted((BIDS/K).rglob('*_events.tsv')):
        person,session=map(int,re.search(r'sub-(\d+)_ses-(\d+)',path.name).groups())
        z=pd.read_csv(path,sep='\t')
        c=z.value.to_numpy()-1
        np.testing.assert_array_equal(c,z.trial_type.str.replace('Comment/','',regex=False).astype(int))
        if (person,session)in rows:raise ValueError('duplicate source')
        rows[person,session]=(z['sample'].to_numpy().reshape(14,165),c.reshape(14,165))
    assert len(rows)==37
    return rows


def identity(x):
    return hashlib.sha256(x.astype('u1').tobytes()).hexdigest()


def recover(sequence,b):
    if sequence.shape!=b.shape or sequence.shape[-1]!=165:raise ValueError('whole run')
    if set(np.unique(b))!={0,1}or not np.all(b.reshape(-1,11).sum(1)==2):
        raise ValueError('binary structure')
    if not np.array_equal(np.sort(sequence.reshape(-1,11),axis=1),np.broadcast_to(
            np.arange(1,12),(sequence.size//11,11))):raise ValueError('display structure')
    pairs=np.sort(sequence[b.astype(bool)].reshape(-1,15,2),axis=-1)
    if not np.all(pairs==pairs[:,:1])or not np.all(pairs[:,:,0]!=pairs[:,:,1]):
        raise ValueError('inconsistent target pair')
    return pairs[:,0]


def bipartitions(pairs):
    out=[]
    for g in combinations(range(1,12),5):
        if all((i in g)!=(j in g)for i,j in pairs):out.append(g)
    return out


def task():
    rows=table()
    words=prompts()
    physical={k:y for k,(t,y)in rows.items()if set(y.ravel())==set(range(1,12))}
    marker={k:y for k,(t,y)in rows.items()if set(y.ravel())=={0,1}}
    assert len(physical)==29 and len(marker)==8
    assert all(np.all(np.sort(x.reshape(-1,11),axis=1)==np.arange(1,12))for x in physical.values())
    unique=set(identity(x)for x in physical.values())
    order={identity(q)for x in physical.values()for q in x}
    assert len(unique)==len(order)==1
    raw=np.vstack(list(marker.values()))
    valid={};tags=[];report=[]
    for (w,s),b in marker.items():
        values=[recover(x,b)for x in physical.values()]
        assert len(set(map(identity,values)))==1
        pairs=values[0];valid[w,s]=pairs
        for j,(symbol,pair)in enumerate(zip(words[s],pairs)):
            literal=KEYS.get(symbol)
            folded=KEYS.get(VARIANTS.get(symbol,symbol))
            tags.append(dict(subject=w,session=s,command=j,symbol=symbol,
              literal_key=int(literal is not None),literal_hit=int(tuple(pair)==literal),
              folded_hit=int(tuple(pair)==folded),pair=tuple(map(int,pair))))
    all_pairs=np.vstack(list(valid.values()))
    axes=bipartitions(all_pairs)
    letters=pd.DataFrame(tags)
    for (w,s),(t,c)in rows.items():
        role='binary'if (w,s)in marker else 'display'
        u={k:a for k,a in rows.items()if k[0]!=w and k[1]==s and k in (marker if role=='binary'else physical)}
        diff={k:a for k,a in rows.items()if k[0]!=w and k[1]!=s and k in (marker if role=='binary'else physical)}
        def matches(collection):
            return int(any(np.array_equal(c,M)for T,M in collection.values()))
        report.append(dict(who=w,session=s,role=role,same_other=matches(u),different_other=matches(diff),
                           people_same=len(set(k[0]for k in u)),people_diff=len(set(k[0]for k in diff)),
                           max_internal=np.diff(t,axis=1).max(),min_external=(t[1:,0]-t[:-1,-1]).min()))
        kwargs=dict(codes=c,clock=t,prompt=np.array(list(words[s])))
        if (w,s)in valid:kwargs['pair']=valid[w,s]
        save(OUT/f'{w}-{s}.npz',**kwargs)
    letters.to_csv(OUT/'pairs.csv.gz',index=False)
    b=pd.DataFrame(report);b.to_csv(OUT/'records.csv',index=False)
    counts=[]
    for (role,s),v in b.groupby(['role','session']):
        counts.append(dict(role=role,session=s,n=len(v),events=len(v)*2310,matched_other_user=v.same_other.sum(),
             matched_other_text=v.different_other.sum(),within_max=v.max_internal.max(),boundary_min=v.min_external.min()))
    tab(495,'structure',counts)
    summary=dict(physical_files=len(physical),binary_files=len(marker),orders=len(unique),command_sequences=len(order),
                 binary_runs=len(raw),binary_ones=int(raw.sum()),binary_two_per_pass=int((raw.reshape(-1,11).sum(1)==2).sum()),
                 aligned_pairs=len(valid)*len(physical),commands_aligned=len(valid)*len(physical)*14,
                 valid_bipartitions=len(axes),expected_partition=int(axes==[(1,2,3,4,5)]),
                 distinct_pairs=len(set(map(tuple,all_pairs))),same_letter_ambiguous=int((letters.groupby('symbol').pair.nunique()>1).sum()),
                 different_letter_collisions=int((letters.groupby('pair').symbol.nunique()>1).sum()))
    tab(495,'identity',[summary])
    output=[]
    for s,v in [('all',letters),*letters.groupby('session')]:
        output.append(dict(session=s,people=v.subject.nunique(),positions=len(v),literal_supported=v.literal_key.sum(),
                           literal_hit=v.literal_hit.sum(),folded_hit=v.folded_hit.sum()))
    tab(496,'figure',output)
    print(summary)
    print(pd.DataFrame(output).to_string(index=False))


if __name__=='__main__':task()
