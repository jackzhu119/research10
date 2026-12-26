"""Inspect complete trial tables, never imply missing original presentations."""
import rdata
import numpy as np
from behavior_source import *
def data(k,label):
    f=f'{k}_{PACK[k]}.tar.gz';file=DST/f
    pin=pd.read_csv(ROOT/'catalog/behavior_sources.csv').set_index('package')
    assert pin.loc[k,'sha256']==hashlib.sha256(file.read_bytes()).hexdigest()
    with tarfile.open(file)as t:
        content=t.extractfile(k+'/data/'+label+'.rda').read()
    x=rdata.read_rda(io.BytesIO(content))
    return x[label]
def docs(k,label):
    f=f'{k}_{PACK[k]}.tar.gz'
    with tarfile.open(DST/f)as t:
        doc=t.extractfile(k+'/man/'+label+'.Rd').read().decode('utf8',errors='replace')
    print(doc.split('\\examples')[0][:1800])
def scan():
    for k,labels in [('languageR',['lexdec','heid','primingHeid','primingHeidPrevRT','selfPacedReadingHeid',
                    'beginningReaders','imaging','twente','english','ratings','sizeRatings','weightRatings','durationsOnt']),
                    ('afex',['fhch2010','stroop','ks2013.3','sk2011.1','sk2011.2']),
                    ('mousetrap',['KH2017_raw','mt_example_raw'])]:
        for label in labels:
            try:
                d=data(k,label)
                print(k,label,d.shape,','.join(map(str,list(d.columns[:36]))))
            except Exception as e:print(label,type(e).__name__,str(e)[:90])
if __name__=='__main__':scan()
