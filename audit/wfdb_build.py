"""Build historical rdedfann front ends against a common offline WFDB library."""
import hashlib,sys,tarfile,subprocess,os
from pathlib import Path
import requests

VERSIONS={
 '10.4.23':'526a7867cd07d314c751bd8df6cc2a0dc60b8c737e1ecfade6278f0b87a3bbb8',
 '10.5.22':'59ff25a9ec44b464592e92f2d5ab679146ad8caeb854baa0d60da99e2087e50f',
 '10.5.23':'99da7c4e4cafbf9fe870d6f273eb660f5d6419f75510a4988ab04507836430bd',
 '10.7.0':'00404f36e59a190958e61cfc55db0b39c3e32e9e363ae3c3c28260ab36b393fe'}
SHA='a12b9c87cf69bb3e759c4c6ab946f82b9fafdc62f3c8022db8a629bb2732d4b6'
URL='https://physionet.org/physiotools/wfdb.tar.gz'

def get(path,url,h):
    if not path.exists():
        r=requests.get(url,timeout=60);r.raise_for_status();path.write_bytes(r.content)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=h:raise ValueError('Unexpected source digest')
    return path

def build(cache,output):
    cache=cache.resolve();output=output.resolve()
    for f in [cache,output]:f.mkdir(exist_ok=True,parents=True)
    with tarfile.open(get(cache/'wfdb.tar.gz',URL,SHA)) as z:z.extractall(output,filter='data')
    root=output/'wfdb-10.7.0';install=output/'install'
    def call(*a):
        subprocess.run(a,check=True,cwd=root,stdin=subprocess.DEVNULL)
    call('sh','./configure','--prefix='+str(install),'--static','--without-netfiles','--without-xview','--without-flac')
    call('make','-C','lib','install')
    compiler=os.environ.get('CC','cc')
    def compile(source,name):
        call(compiler,'-std=gnu89','-O2','-I'+str(install/'include'),str(source),str(install/'lib/libwfdb.a'),'-lm','-o',str(output/name))
    for v,h in VERSIONS.items():
        u='https://raw.githubusercontent.com/bemoody/wfdb/'+v+'/convert/rdedfann.c'
        compile(get(cache/('r'+v+'.c'),u,h),'rdedfann-'+v)
    compile(root/'app/wrann.c','wrann')
if __name__=='__main__':build(*map(Path,sys.argv[1:3]))
