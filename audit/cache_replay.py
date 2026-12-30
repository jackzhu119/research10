"""S711. Run the streaming interface with each private, prior-trained bank.
Independently compare to the first trigger in the S705/S710 batched ledgers.
"""
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from precision_cache import PrecisionCache,rounded_provider
from rounding_inputs import (BASE,ROOT,models,subjects,file,NEW,verify,tab,digest)
from rotation_decomposition import save

OUT=BASE/'s711episodes'


def oracle(z,v,t,j):
    s16=z['float16_score'][j];s32=z['float32_score'][j]
    bounds=z if t=='norm'else v
    def first(x):return len(x)if not x.any()else int(x.argmax())
    one=first(abs(s16)<=bounds['float16_bound'][j])
    two=first((abs(s32)<=bounds['float32_bound'][j])&(np.arange(len(s32))>=one))
    return np.array([16]*one+[32]*(two-one)+[64]*(len(s16)-two))


def one(job):
    panel,token,head,count=job
    bank,tags,x=models(job)
    requests=rounded_provider(bank)
    stats=[];archive={}
    with np.load(file(job))as z,np.load(file(job,NEW))as v:
        for method in ['norm','directional']:
            all_bits=[];all_reads=[];all_scores=[]
            for j,(site,records)in enumerate(zip(tags,x)):
                provider=PrecisionCache(bank.sites,site,head,requests,method)
                values=[provider.step(row,site)for row in records]
                bits=np.array([w.bits for w in values],dtype=np.int8)
                scores=np.array([w.score for w in values])
                cost=np.array([w.bytes_read for w in values],dtype=np.int32)
                np.testing.assert_array_equal(bits,oracle(z,v,method,j))
                count_bytes=int(cost.sum())
                requested=[t[0]for t in provider.requests]
                assert requested in [[16],[16,32],[16,32,64]]
                one32=4*len(bank.coefficients(site))
                assert count_bytes==sum(r[1]for r in provider.requests)==sum(requested)*one32//32
                original=z['float16_original'][j]
                np.testing.assert_array_equal(original,z['float32_original'][j])
                n=len(scores)
                estimate=np.where(bits==16,z['float16_score'][j],np.where(bits==32,z['float32_score'][j],original))
                np.testing.assert_allclose(estimate,scores,rtol=1e-10,atol=1e-10)
                all_bits.append(bits);all_reads.append(cost);all_scores.append(scores)
                stats.append(dict(dataset=panel,head=head,missing=count,method=method,
                  episodes=1,decisions=n,changed=int(((scores>0)!=(original>0)).sum()),
                  reads16=1,reads32=int(32 in requested),reads64=int(64 in requested),
                  end16=int(bits[-1]==16),end32=int(bits[-1]==32),end64=int(bits[-1]==64),
                  at16=int((bits==16).sum()),at32=int((bits==32).sum()),at64=int((bits==64).sum()),
                  maximum_one_request=max(r[1]for r in provider.requests),maximum_episode=count_bytes,
                  maximum_single_trial=int(cost.max()),maximum_ratio=count_bytes/one32,
                  total_payload=count_bytes,baseline16=one32//2,baseline32=one32,baseline64=2*one32,
                  fixed16_disagree=int(((z['float16_score'][j]>0)!=(original>0)).sum()),
                  fixed32_disagree=int(((z['float32_score'][j]>0)!=(original>0)).sum())))
            archive[method+'_bits']=np.stack(all_bits)
            archive[method+'_reads']=np.stack(all_reads)
            archive[method+'_scores']=np.stack(all_scores)
    save(file(job,OUT),**archive)
    return stats


def combine(d,keys):
    take={k:('max'if k.startswith('maximum')else'sum')for k in d.columns
          if k not in ['dataset','head','missing','method']}
    t=d.groupby(keys).agg(take).reset_index()
    for bits in [16,32,64]:t[f'vs{bits}']=t.total_payload/t[f'baseline{bits}']
    t['average_payload']=t.total_payload/t.episodes
    t['fraction_reloaded']=t.reads32/t.episodes
    assert (t.episodes==t.end16+t.end32+t.end64).all()
    assert (t.decisions==t.at16+t.at32+t.at64).all()
    return t


def main():
    verify()
    assert digest([file(job,NEW)for job in subjects()])==pd.read_csv(ROOT/'results/S710/seal.csv').iloc[0].to_dict()
    OUT.mkdir(exist_ok=True)
    out=[]
    with ProcessPoolExecutor(4)as p:
        for j,r in enumerate(p.map(one,subjects())):
            out+=r
            if (j+1)%60==0:print(j+1,flush=True)
    d=pd.DataFrame(out)
    t=combine(d,['method'])
    assert len(t)==2 and (t.episodes==4304).all()and (t.decisions==362658).all()
    assert (t.fixed16_disagree==149).all()and (t.fixed32_disagree==0).all()
    print(t.to_string(index=False))
    tab(711,'payload',combine(d,['dataset','head','missing','method']))
    tab(711,'total',t)
    tab(711,'seal',[digest([file(job,OUT)for job in subjects()])])
    if t.changed.sum():raise ArithmeticError('Sign mismatch')


if __name__=='__main__':main()
