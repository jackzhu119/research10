"""Compare the original MOVING source archive to the separately pinned EDF release."""
import sys,json,hashlib
from pathlib import Path
import pandas as pd
import requests,libarchive
from external_sources import retrieve,checked,ROOT

def original(base):
    directory=base/'research/s264';directory.mkdir(parents=True,exist_ok=True)
    api=directory/'zenodo.json'
    if not api.exists():
        r=requests.get('https://zenodo.org/api/records/12804784',timeout=35)
        r.raise_for_status();api.write_bytes(r.content)
    j=json.loads(api.read_bytes())
    assert j['doi']=='10.5281/zenodo.12804784' and j['metadata']['license']['id']=='cc-by-4.0'
    a=next(k for k in j['files']if k['key']=='edf.rar')
    assert a['checksum']=='md5:f875a20e1aecbd96c555c9793ae6c714' and a['size']==98203839
    row=dict(dataset='Moving-Zenodo',reference=j['doi'],license='CC-BY-4.0',file=a['key'],
             url='https://zenodo.org/api/records/12804784/files/edf.rar/content',bytes=a['size'],identity=a['checksum'])
    source=retrieve((base/'ms',row))
    f=base/'ms'/row['dataset']/row['file']
    man=pd.read_csv(ROOT/'catalog/source_Moving_motion.csv')
    files=man[man.dataset=='Moving-Original'].to_dict('records')
    pins={Path(t['file']).name:t for t in files}
    seen={}
    with libarchive.file_reader(str(f))as R:
        for item in R:
            if item.isdir:continue
            name=Path(item.pathname).name
            if name not in pins or name in seen or not item.isfile:raise ValueError(name)
            r=pins[name]
            if item.size!=r['bytes']:raise ValueError(name)
            h=hashlib.sha256()
            for b in item.get_blocks():h.update(b)
            got=h.hexdigest()
            assert 'sha256:'+got==r['identity']
            seen[name]=got
    assert len(seen)==11==len(pins)
    for t in files:
        assert checked(base/'ms'/t['dataset']/t['file'],t)==seen[Path(t['file']).name]
    print('Verified Zenodo and NEMAR',len(seen),source['sha256'])
    path=ROOT/'catalog/Moving_archive.csv'
    a=pd.DataFrame([dict(**source,members=len(seen),same_hashes=len(seen))])
    if path.exists():pd.testing.assert_frame_equal(pd.read_csv(path),a)
    else:a.to_csv(path,index=False)
if __name__=='__main__':original(Path(sys.argv[1]))
