"""Offline archive and numerical verification. Run in an unpacked project root."""
from pathlib import Path
import hashlib,sys,subprocess
from report import read
root=Path(__file__).resolve().parent
def verify():
    for line in (root/'SHA256SUMS').read_text().splitlines():
        expected,name=line.split('  ',1)
        assert '/' not in name and '\\' not in name
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==expected,name
    print('manifest passed',flush=True)
    for file in ['geometry.py','check.py','cumulative.py','report.py','expanded.py','sensitivity.py','menus.py','menu_report.py','menu_controls.py','half.py']:
        subprocess.run([sys.executable,'-B',file],check=True,cwd=root)
def repeat(folder,archive):
    orig=read(root/archive)
    new=read(folder)
    assert new
    diffs=[]
    for name,o in new.items():
        x=orig[name]
        assert set(x)==set(o)
        for m,a in o.items():
            for i,r in enumerate(a['rows']):
                rr=x[m]['rows'][i]
                assert rr['rate']==r['rate']
                diffs.extend(abs(v-w)for k in ['proxy','short','end'] for v,w in zip(r[k],rr[k],strict=True))
            for k in ['end','common','short','proxy','ce','flip']:
                j=a['choices'][k]
                assert j==x[m]['choices'][k],(name,m,k)
                diffs.extend(abs(v-w)for v,w in zip(a['test'][str(j)],x[m]['test'][str(j)],strict=True))
    print(archive,len(new),'cells. Max absolute non-timing deviation',max(diffs))
    assert max(diffs)<5e-5
if __name__=='__main__':
    if len(sys.argv)>1:repeat(Path(sys.argv[1]),'wide.json.gz' if '--wide' in sys.argv else 'scores.json.gz')
    else:verify()
