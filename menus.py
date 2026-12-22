"""Reconstruct the eight-trial portfolios solely from v1 full validation records."""
from pathlib import Path
from itertools import product
import gzip,json
root=Path(__file__).resolve().parent
arms=('identity','scaled','project','replay')
tasks=('it-pt','nl-pl','mn-us')
seeds=(103,109,127,137,149)
def ok(r,base):
    return r[4]<=.10000001 and r[3]-base[3]<=.07500001
def pick(vals,ids):
    return min((i for i in [0,*ids] if ok(vals[i],vals[0])),key=lambda i:(-vals[i][0],vals[i][1],i))
def make():
    old=json.loads(gzip.decompress((root/'wide.json.gz').read_bytes()))
    groups=[[o for k,o in sorted(old.items()) if k.startswith(task+'_') and k.endswith('_3_0')]
            for task in ('pos','shift','turn')]
    assert list(map(len,groups))==[3,5,5]
    grid=[tuple(r['rate']) for r in groups[0][0]['scaled']['rows']]
    assert len(set(grid))==len(grid)==106 and not grid[0]
    box=[grid.index(r) for r in product((.002,.0125),(.00005,.00032),(.00005,.00032))]
    common=list(range(1,9))
    assert all(len(set(grid[i]))==1 for i in common)
    menus={}
    hits={}
    for arm in arms:
        vals=[]
        hits[arm]=[]
        for group in groups:
            count=0
            for o in group:
                v=o[arm]
                assert grid==[tuple(r['rate']) for r in v['rows']]
                a=[r['end'] for r in v['rows']]
                win=pick(a,range(1,106))
                assert win==v['choices']['end']
                count+=win in box
                vals.append((15//len(group),a))
            hits[arm].append(count)
        # Greedy marginal gain. Tie-break by stand-alone gain then grid index.
        scores={j:[w*max(0,a[j][0]-a[0][0]) if ok(a[j],a[0]) else 0. for w,a in vals] for j in range(1,106)}
        best=[0.]*len(vals)
        own=[]
        for _ in range(8):
            j=max(scores,key=lambda i:(sum(max(0,v-b) for v,b in zip(scores[i],best)),sum(scores[i]),-i))
            own.append(j)
            best=list(map(max,best,scores.pop(j)))
        menus[arm]=dict(box=box,own=own,common=common,wide=list(range(1,106)))
    return dict(grid=grid,menus=menus,hits=hits)
if __name__=='__main__':
    spec=make()
    print('v1 box hits in German, Shift and Turn',spec['hits'])
    for arm,plans in spec['menus'].items():
        print(arm,plans['own'],[spec['grid'][i] for i in plans['own']])
    print('box',plans['box'])
    target=root/'menus.json'
    raw=json.dumps(spec,sort_keys=True,indent=1)+'\n'
    if target.exists():assert target.read_bytes()==raw.encode()
    else:target.write_bytes(raw.encode())
