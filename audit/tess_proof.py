"""Check the independent MNE GDF reader against samples and the native event clock."""
import sys,hashlib,json
from tempfile import TemporaryDirectory
from pathlib import Path
import zipfile
import numpy as np
import mne
from tess_features import Parts,prepared,BASE,tab
from tess_gdf import gdf,get_channels,SEVEN,digest


def case(d,record):
    with TemporaryDirectory(dir=BASE)as tmp:
        with zipfile.ZipFile(Parts(d))as z:
            a=z.read(z.infolist()[record.j])
        if digest(a)!=record.sha256:raise ValueError('record identity')
        f=Path(tmp)/'sample.gdf'
        f.write_bytes(a)
        meta,x,names,t,c=gdf(a)
        q=mne.io.read_raw_gdf(f,preload=False,verbose='ERROR')
        assert 512==q.info['sfreq'] and q.n_times==x.shape[0]*512
        ordered=[s.strip().upper() for s in q.ch_names]
        keep=[s for s in get_channels(names)if s in names]
        assert all(z in keep for z in SEVEN)and [s in names for s in keep]==[s in ordered for s in keep]
        native=np.stack([x[:,names.index(s)].reshape(-1)for s in keep]).astype(float)
        other=q.get_data([ordered.index(s)for s in keep])
        # Accept the conventional unit factors only, the same for every channel.
        sigma=abs(native).max()
        err=[abs(factor*other-native).max()/sigma for factor in [1,1e3,1e6]]
        pos=np.rint(q.annotations.onset*512).astype(int)
        code=np.asarray(q.annotations.description,int)
        assert np.array_equal(c,code)
        assert np.array_equal(t,pos)
        assert min(err)<1.e-10
        q.close()
        return dict(archive=d,version=mne.__version__,duration=x.shape[0],channels=len(keep),
                samples=native.size,events=len(c),tick_errors=int((t!=pos).sum()),
                code_errors=int((c!=code).sum()),factor=[1,1e3,1e6][np.argmin(err)],worst_relative=min(err))


def run(d):
    x=prepared(d)
    a=x[(x.kind=='online')&x.eligible]
    rows=[case(d,a.iloc[0])]
    tab(608,f'independent{d}',rows)
    print(rows)


if __name__=='__main__':
    for d in sys.argv[1:]:run(int(d))
