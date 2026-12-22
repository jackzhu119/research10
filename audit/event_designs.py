"""S187. Freeze eight independent repository versions; select no patient metadata."""
import json,hashlib,sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
from nemar_screen import HOST,ROOT,fetch
from external_sources import save,retrieve

DESIGNS={
 'NeuRow':('nm000318','v1.0.1','10.5281/zenodo.7664068','CC-BY-4.0'),
 'EyeMI':('nm000235','v1.0.0','10.1038/s41597-025-04861-9','CC0'),
 'Jia':('nm000306','v1.1.0','10.6084/m9.figshare.7636301','CC-BY-4.0'),
 'LiuLv':('nm000158','v1.0.6','10.1038/s41597-023-02787-8','CC-BY-4.0'),
 'SitStand':('on005342','v1.0.0','10.18112/openneuro.ds005342.v1.0.3','CC0'),
 'Proteus':('nm000290','v1.0.0','10.82901/nemar.nm000290','CC-BY-4.0'),
 'AlexMI':('nm000138','v1.0.2','10.5281/zenodo.806022','CC-BY-SA-4.0'),
 'Upper':('nm000233','v1.0.4','10.3389/fnhum.2022.898300','CC-BY-4.0')}
INFO={'dataset_description.json','README.md','CHANGES','task-sitstand_events.json'}
def object_row(i,prefix,group,doi,license):
    name=i['path']
    assert not Path(name).is_absolute() and '..' not in Path(name).parts
    assert i['url']==i['bytes_url']==prefix+name
    method={'git':'gitblob','sha256':'sha256'}[i['checksum_algorithm']]
    return dict(dataset=group,file=name,url=i['bytes_url'],identity=method+':'+i['checksum'],
           bytes=i['size'],reference=doi,license=license)

def plan(base):
    out=[];pins=[]
    for study,(ds,rev,doi,license) in DESIGNS.items():
        prefix=HOST+ds+'/'+rev+'/'
        m=fetch(prefix+'manifest.json',base/'Manifests'/f'{ds}.json')
        pins.append(dict(study=study,dataset=ds,version=rev,reference=doi,license=license,
                         sha256=hashlib.sha256(m).hexdigest()))
        for i in json.loads(m):
            name=i['path']
            if (name in INFO or (name.startswith('sub-') and name.endswith('_events.tsv'))
                or (study=='NeuRow' and name.startswith('sourcedata/sub-') and name.endswith('.vmrk'))
                or (study=='Jia' and name.startswith('sub-') and name.endswith('.vmrk'))):
                out.append(object_row(i,prefix,study,doi,license))
    assert len(out)==len(set((x['dataset'],x['file']) for x in out))
    for name,v in [('design_versions',pins),('source_Designs',out)]:
        dst=ROOT/'catalog'/(name+'.csv')
        if dst.exists():pd.testing.assert_frame_equal(pd.DataFrame(v),pd.read_csv(dst))
        else:save(dst,v)
    return out

def acquire(base,workers):
    rows=plan(base)
    with ThreadPoolExecutor(workers) as pool:items=list(pool.map(retrieve,[(base,r) for r in rows]))
    for study,(ds,rev,doi,license) in DESIGNS.items():
        meta=json.loads((base/study/'dataset_description.json').read_text())
        assert meta['License']==license and doi in json.dumps(meta)
        if study!='SitStand':
            assert meta['DatasetDOI']=='10.82901/nemar.'+ds and 'v'+meta['Version']==rev
    m=pd.DataFrame(items)
    public=ROOT/'catalog/Designs_metadata.csv'
    s=m[['dataset','file','bytes','sha256']]
    if public.exists():pd.testing.assert_frame_equal(s,pd.read_csv(public))
    else:s.to_csv(public,index=False)
    print(s.groupby('dataset').bytes.agg(['size','sum']).to_string())
if __name__=='__main__':acquire(Path(sys.argv[1]),int(sys.argv[2]))
