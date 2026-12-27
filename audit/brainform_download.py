"""BrainForm public authors' EEG and BIDS files, Zenodo 17225966."""
import json,zipfile
from concurrent.futures import ThreadPoolExecutor
from first_order import BASE,tab
from external_sources import retrieve
from nemar_screen import fetch

DIR=BASE/'s487source'
SOURCE='https://zenodo.org/api/records/17225966'


def main():
    v=json.loads(fetch(SOURCE,DIR/'record.json'))
    assert v['doi']=='10.5281/zenodo.17225966'
    assert v['metadata']['license']['id']=='cc-by-4.0'
    a=[]
    for f in v['files']:
        name=f['key']
        if name not in ['BIDS.zip','original_raw_data_csv.zip']:continue
        url=SOURCE+'/files/'+name+'/content'
        assert f['links']['self']==url
        a.append(dict(dataset='original',file=name,bytes=int(f['size']),url=url,identity=f['checksum']))
    if len(a)!=2:raise ValueError('source files')
    with ThreadPoolExecutor(2)as p:out=list(p.map(retrieve,[(DIR,t)for t in a]))
    tab(487,'sources',out)
    print([(t['file'],t['bytes'])for t in out])


if __name__=='__main__':main()
