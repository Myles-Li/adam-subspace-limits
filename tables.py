"""Independent route from per-candidate metrics to the manuscript tables."""
import json,gzip,itertools
from decimal import Decimal
from pathlib import Path
from statistics import mean
from collections import Counter
import re
root=Path(__file__).resolve().parent
txt=(root/'paper.typ').read_text(encoding='utf8')
rows=re.findall(r'^\[(German|Shift|Turn)\],\[(Head|Pair|Full)\],(.*)$',txt,re.M)
assert len(rows)==12
decisions=Counter()
def outcome(v,k):
    # Rebuild validation ordering without using the training or report code.
    base=v['rows'][0][k]
    options=[]
    for idx,r in enumerate(v['rows']):
        a,c,_,loss,flip=r[k]
        if loss<=base[3]+.07500001 and flip<=.10000001:
            options.append((a,-c,-idx))
    acc,_,neg=max(options)
    assert -neg==v['choices'][k]
    return acc*100,100*v['test'][str(-neg)][0]
def sign(x):return 0 if abs(x)<=.5 else 1 if x>0 else -1
for tag,subset in [('scores',rows[:9]),('wide',rows[9:])]:
    d=json.loads(gzip.decompress((root/(tag+'.json.gz')).read_bytes()))
    for task,scope,line in subset:
        name={'German':'pos','Turn':'turn','Shift':'shift'}[task]
        code=['','Head','Pair','Full'].index(scope)
        samples=[o for k,o in d.items() if k.startswith(name+'_')and k.endswith('_%d_0'%code)]
        assert len(samples)==(3 if name=='pos' else 5)
        means=[mean(outcome(o[m],'end')[1]for o in samples) for m in ('identity','scaled','project','replay')]
        vals=means+[means[1]-means[0]]
        cells=[float(a.replace('−','-')) for a in re.findall(r'\[([^]]+)\]',line)]
        print(task,scope,' '.join(f'{v:.2f}'for v in vals))
        assert len(cells)==5 and all(abs(x-y)<=.00500001 for x,y in zip(cells,vals)),(cells,vals)
        if tag=='scores':
            for o in samples:
                obs=sign(outcome(o['scaled'],'end')[1]-outcome(o['identity'],'end')[1])
                for k in ('proxy','short'):
                    pr=sign(outcome(o['scaled'],k)[0]-outcome(o['identity'],k)[0])
                    decisions[k,pr,obs]+=1
for k,expected in [('proxy',[[3,2,6],[2,1,1],[4,0,20]]),('short',[[4,1,11],[4,1,7],[1,1,9]])]:
    grid=[[decisions[k,i,j]for j in [-1,0,1]]for i in [-1,0,1]]
    print(k,grid)
    assert grid==expected
