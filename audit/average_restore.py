"""Resume S383 from immutable private Drive volumes after a provider outage.
List uses the private pack index, not filenames, to select incomplete members.
"""
import sys
from pathlib import Path
import io,json,zipfile
import numpy as np
from scipy.io import loadmat
from appliance_averages import bags,BASE,OUT
from appliance_native import digest,sparse
from appliance import streams,parse,ROOT

CACHE=BASE/'s383cache'


def read(g,seq):
    data=json.loads((BASE/'s281'/(g+'.json')).read_bytes())
    req={v['source'][13]:(v,f) for v in streams(data) for f in parse(v)[0] if f.eligible and f.phase=='Q'}
    parent=OUT/g
    parent.mkdir(exist_ok=True,parents=True)
    def path(f):return parent/(f.stream+'.npz')
    if seq==['list']:
        miss={h for h,(v,f) in req.items() if not path(f).exists()}
        a=json.loads((ROOT.parent/'scratch/drive/jobs'/('Appliance-'+g+'.json')).read_bytes())
        ii=[k for k,r in enumerate(a['groups'],1) if any(x['sha256']in miss for x in r)]
        assert miss.issubset({x['sha256']for k in ii for x in a['groups'][k-1]})
        print(json.dumps(ii))
        return
    if seq==['check']:
        for h,(v,f) in req.items():
            with np.load(path(f))as obj:
                assert obj['signal_hash'].item()==v['hashes'][0]
                assert obj['sums'].shape==(f.k,400,31)and np.isfinite(obj['sums']).all()
        print(g,len(req))
        return
    n=0
    for j in seq:
        p=CACHE/('Appliance-%s-%04d.zip'%(g,int(j)))
        with zipfile.ZipFile(p)as z:
            meta=json.loads(z.read('manifest.json'))
            assert meta['code']=='Appliance-'+g and meta['index']==int(j)
            for r in meta['items']:
                if r['sha256']not in req:continue
                v,f=req[r['sha256']]
                if path(f).exists():continue
                b=z.read(r['member'])
                assert digest(b)==r['sha256']
                mat=loadmat(io.BytesIO(b),variable_names=['sig_vec','trigger'])
                x=np.ascontiguousarray(mat['sig_vec'].T)
                t=mat['trigger'].ravel()
                assert v['hashes']==[digest(x),digest(t)] and sparse(f.stream,t)==v['clock']
                sums=bags(x,f.ticks,np.array(f.digits)-1,f.k)
                assert np.isfinite(sums).all()
                tmp=path(f).with_suffix('.fromdrive')
                with tmp.open('wb')as w:np.savez(w,sums=sums,signal_hash=v['hashes'][0])
                with np.load(tmp)as q:assert np.array_equal(sums,q['sums'])
                if path(f).exists():
                    with np.load(path(f))as q:assert np.array_equal(sums,q['sums'])
                    tmp.unlink()
                else:tmp.replace(path(f))
                n+=1
        assert not p.is_symlink()
        p.unlink()
    print(g,n)


if __name__=='__main__':read(sys.argv[1],sys.argv[2:])
