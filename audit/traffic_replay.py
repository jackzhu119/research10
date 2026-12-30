"""S712. Per-packet accounting for incremental low-precision delivery of masks."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from refinement import packets,read,evaluate,parts
from rounding_margin import radius
from rounding_inputs import (BASE,ROOT,models,subjects,file,NEW,verify,tab,digest)
from rotation_decomposition import save

CACHE=BASE/'s711episodes'
OUT=BASE/'s712traffic'
MODES=['full','reload','prefix','cell']


def flow(early,ok,late,stable,original,messages,already):
    """Forward-only clock. Independent cross-check by first-trigger reconstruction."""
    j=1 if already else 0
    bits=[16,32,64]
    sizes=[messages[0]]
    stage=[]
    scores=[]
    for i in range(len(original)):
        if j==0 and not ok[i]:
            sizes.append(messages[1]);j+=1
        if j==1 and not stable[i]:
            sizes.append(messages[2]);j+=1
        stage.append(bits[j])
        scores.append((early,late,original)[j][i])
    chosen=np.asarray(stage)
    first=lambda a:np.flatnonzero(np.r_[a,True])[0]
    a=0 if already else first(~ok)
    b=first(~stable&(np.arange(len(stable))>=a))
    guess=np.repeat(np.array([16,32,64]),[a,b-a,len(stable)-b])
    np.testing.assert_array_equal(chosen,guess)
    assert all(k>1 for k in sizes)
    return chosen,np.asarray(scores),sizes


def run(job):
    panel,token,head,count=job
    bank,tags,x=models(job)
    stats=[];archive={}
    with np.load(file(job))as z,np.load(file(job,NEW))as v,np.load(file(job,CACHE))as previous:
        for j,(site,records)in enumerate(zip(tags,x)):
            a=bank.coefficients(site)
            original=z['float16_original'][j]
            late=z['float32_score'][j];stable=abs(late)>v['float32_bound'][j]
            fixed=a.astype(np.float32);count32=fixed.nbytes+1
            for mode in MODES:
                if mode=='reload':
                    packet=b'H'+a.astype('<f2').tobytes()
                    patch=b'F'+fixed.astype('<f4').tobytes()
                    decoded=read(patch)
                else:
                    packet,patch=packets(bank,site,mode)
                    decoded=read(packet,patch)
                np.testing.assert_array_equal(decoded.view(np.uint32),fixed.view(np.uint32))
                full=packet[:1]==b'F'
                invalid=False;error_fraction=0.
                if full:
                    early=late;ok=stable
                elif mode=='prefix':
                    raw=read(packet)
                    assert (np.abs(a-raw.astype(float))<=65537*radius(raw)).all()
                    try:early,bound,ok=evaluate(head,bank.sites,site,packet,records)
                    except (ValueError,ArithmeticError,np.linalg.LinAlgError):
                        invalid=True;early=np.zeros_like(late);bound=np.full_like(late,np.inf)
                        ok=np.zeros_like(stable)
                    error=abs(early-original)
                    assert (error<=bound).all()and not (((early>0)!=(original>0))&ok).any()
                    error_fraction=(error/bound).max()
                else:
                    np.testing.assert_array_equal(read(packet),a.astype(np.float16))
                    early=z['float16_score'][j];ok=abs(early)>v['float16_bound'][j]
                msg=(len(packet),len(patch)if patch else 0,a.nbytes+1)
                orders,scores,sizes=flow(early,ok,late,stable,original,msg,full)
                if mode=='reload'or (mode=='cell'and not full):
                    np.testing.assert_array_equal(orders,previous['directional_bits'][j])
                if mode=='reload':assert sum(sizes)-len(sizes)==previous['directional_reads'][j].sum()
                if mode=='cell'and max(orders)<=32:assert sum(sizes)-len(sizes)<=fixed.nbytes
                prefix=f'{mode}_{j}'
                archive[prefix+'_orders']=orders.astype(np.int8)
                archive[prefix+'_packets']=np.array(sizes,int)
                a0=sum(sizes);n=len(sizes)
                stats.append(dict(dataset=panel,head=head,missing=count,mode=mode,episodes=1,
                  coefficients=len(a),verified32=len(a),decisions=len(scores),
                  changed=int(((scores>0)!=(original>0)).sum()),direct32=int(full),
                  invalid_first=int(invalid),early_uncertain=int((~ok).sum())if not full else 0,
                  early_calls=int((orders==16).sum()),end16=int(orders[-1]==16),
                  end32=int(orders[-1]==32),end64=int(orders[-1]==64),requests=n,
                  extra=n-1,tag_bytes=n,data_bytes=a0-n,bytes=a0,fixed=count32,
                  frames20=sum((q+19)//20 for q in sizes),frames244=sum((q+243)//244 for q in sizes),
                  full20=(count32+19)//20,full244=(count32+243)//244,
                  max_bytes=a0,max_ratio=a0/count32,max_error_fraction=error_fraction))
    save(file(job,OUT),**archive)
    return stats


def group(d,keys):
    take={k:('max'if k.startswith('max_')else'sum')for k in d.columns
          if k not in ['dataset','head','missing','mode']}
    t=d.groupby(keys).agg(take).reset_index()
    t['fraction_of_full']=t.bytes/t.fixed
    t['fraction20']=t.frames20/t.full20
    t['fraction244']=t.frames244/t.full244
    t['delta_bytes']=t.fixed-t.bytes
    t['break_even_extra_bytes']=(t.delta_bytes/t.extra).where((t.extra>0)&(t.delta_bytes>=0))
    t['rerequests']=t.extra/t.episodes
    assert (t.episodes==t.end16+t.end32+t.end64).all()
    return t


def main():
    verify()
    for folder,stage in [(NEW,710),(CACHE,711)]:
        assert digest([file(job,folder)for job in subjects()])==pd.read_csv(ROOT/f'results/S{stage}/seal.csv').iloc[0].to_dict()
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4)as p:
        d=pd.DataFrame([r for t in p.map(run,subjects())for r in t])
    t=group(d,['mode'])
    assert len(t)==4 and (t.episodes==4304).all()and (t.decisions==362658).all()
    assert (t.coefficients==t.verified32).all()
    tab(712,'packets',group(d,['dataset','head','missing','mode']))
    tab(712,'datasets',group(d,['dataset','mode']))
    tab(712,'total',t)
    tab(712,'seal',[digest([file(job,OUT)for job in subjects()])])
    print(t[['mode','changed','direct32','invalid_first','extra','bytes','fixed','fraction_of_full','fraction20','fraction244','break_even_extra_bytes','max_ratio']].to_string(index=False))
    if t.changed.sum():raise ArithmeticError('Sign mismatch')


if __name__=='__main__':main()
