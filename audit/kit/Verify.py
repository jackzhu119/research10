"""Offline verification. No download, cloud, service or git checkout required."""
import hashlib,sys,unittest
from pathlib import Path

sys.dont_write_bytecode=True
home=Path(__file__).resolve().parent
sys.path[:0]=[str(home),str(home/'Tools')]
if not __debug__:raise SystemExit('Run without -O to keep all verification checks enabled.')


def check():
    seen=set()
    for line in (home/'SHA256SUMS').read_text(encoding='utf-8').splitlines():
        expect,name=line.split('  ',1)
        item=home/name
        if name in seen or not item.is_file()or item.is_symlink()or not item.resolve().is_relative_to(home):
            raise SystemExit('Missing, duplicate or unsafe file: '+name)
        if hashlib.sha256(item.read_bytes()).hexdigest()!=expect:
            raise SystemExit('Hash mismatch: '+name)
        seen.add(name)
    if not {'Start.html','Examples.py','Verify.py','Tools/display_audit.py'}<=seen:
        raise SystemExit('Incomplete manifest')
    print('Verified SHA-256 for',len(seen),'files',flush=True)


if __name__=='__main__':
    check()
    from Examples import run
    print(run(),flush=True)
    suite=unittest.defaultTestLoader.discover(str(home/'Checks'),pattern='test_*.py')
    result=unittest.TextTestRunner(verbosity=1).run(suite)
    if result.testsRun<25 or not result.wasSuccessful():raise SystemExit(1)
