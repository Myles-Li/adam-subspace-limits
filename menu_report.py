"""Independent menu audit and paired retention report from aggregate scores."""
from pathlib import Path
from itertools import product
from statistics import mean
from collections import Counter
from hashlib import sha256
import gzip,json,math,sys
here=Path(__file__).resolve().parent
TASKS=['it-pt','nl-pl','mn-us']
SEEDS=[103,109,127,137,149]
ARMS=dict(I='identity',S='scaled',P='project',R='replay',H='half')
spec=json.loads((here/'menus.json').read_bytes())
sha=lambda b:sha256(b).hexdigest()
assert sha((here/'menus.json').read_bytes())=='3628c079534311bfee1a06b7c76d534f85301000617e6c7fa56f8535ec83db16'
def plans(a):
    x=spec['menus']['replay' if a=='H' else ARMS[a]]
    assert len(x['own'])==len(set(x['own']))==8
    assert set(map(tuple,(spec['grid'][i] for i in x['box'])))==set(product((.002,.0125),(.00005,.00032),(.00005,.00032)))
    assert x['common']==list(range(1,9)) and x['wide']==list(range(1,106))
    return {'own':x['own']} if a=='H' else x

def eligible(vals,ids,strict):
    bound=vals[0][3]+(.05000001 if strict else .07500001)
    return [i for i in [0,*ids] if vals[i] and vals[i][3]<=bound and vals[i][4]<=(.07500001 if strict else .10000001)]
def audit(c,test=True):
    arms=c['arms']
    meta=c['meta']
    assert meta['params']==(3424 if meta['task']=='mn-us' else 567296)
    assert meta['menu']==sha((here/'menus.json').read_bytes())
    assert set(arms)==set(ARMS.values())
    for a,name in ARMS.items():
        rec=arms[name]
        assert rec['error']<1e-3
        vals=rec['vals']
        assert len(vals)==106 and vals[0]==arms['identity']['vals'][0]
        assert all(math.isfinite(v) for row in vals if row for v in row)
        expected={}
        for scheme,ids in plans(a).items():
            for strict in (False,True):
                indices=sorted(eligible(vals,ids,strict))
                indices.sort(key=lambda j: vals[j][1])
                indices.sort(key=lambda j: vals[j][0],reverse=True)
                expected[scheme+('-strict' if strict else '')]=indices[0]
        assert rec['picks']==expected
        if test:
            assert set(rec['test'])==set(map(str,{0,*expected.values()}))
            assert rec['test']['0']==c['baseline']
            assert all(math.isfinite(v) for row in rec['test'].values() for v in row)
    if test:
        prior={'meta':meta,'arms':{k:{f:d for f,d in x.items() if f!='test'}for k,x in arms.items()}}
        assert sha(json.dumps(prior).encode())==c['validation_sha']
def load(folder=None,test=True):
    if folder:
        data={f.stem:json.loads(f.read_bytes())for f in sorted(Path(folder).glob('*.json' if test else '*.val'))}
    else:data=json.loads(gzip.decompress((here/'menu_scores.json.gz').read_bytes()))
    for key,c in data.items():
        assert key==c['meta']['task']+'_'+str(c['meta']['seed'])
        audit(c,test)
    assert len(set(z for c in data.values()for z in c['meta']['splits']))==len(data)*7
    return data

def metrics(c,a,scheme,strict=False):
    old=c['baseline']
    r=c['arms'][ARMS[a]]
    j=r['picks'][scheme+('-strict' if strict else '')]
    v=r['test'][str(j)]
    dc=v[3]-old[3]
    ids=eligible(r['vals'],plans(a)[scheme],strict)
    return [100*v[0],100*v[2],100*(v[2]-old[2]),dc,100*v[4],int(dc>.07500001 or v[4]>.10000001),
            int(j==0),len(ids)-1,100*r['vals'][j][0],j]
def fmt(x):return f'{x:.4f}'
def summary(group,a,scheme,strict=False):
    rows=[metrics(c,a,scheme,strict)for c in group]
    return [sum(col) if j in (5,6) else mean(col) for j,col in enumerate(zip(*rows))if j<9]
def effects(group,pair,ref,strict=False):
    return [metrics(c,*pair,strict)[0]-metrics(c,*ref,strict)[0] for c in group]
def report(data):
    assert set(data)=={f'{k}_{s}'for k in TASKS for s in SEEDS}
    print('audit passed. Max pre-fit logit error, calibration flips',
        max(r['error']for c in data.values()for r in c['arms'].values()),
        sum(r['flips']for c in data.values()for r in c['arms'].values()))
    print('missing or nonfinite validation rows among attempted candidates',
          sum(1 for c in data.values() for a,m in ARMS.items()for j in set(sum(plans(a).values(),[])) if c['arms'][m]['vals'][j] is None))
    print('test new%, old%, delta-old-pp, delta-CE, flips%, #fail, #zero, feasible nonzero mean, new val%, grid indices')
    replaced=[];beats=[]
    for task in TASKS:
        group=[data[f'{task}_{s}']for s in SEEDS]
        print('\n',task,'seeds',SEEDS,'initial new%, old%, old CE',*[fmt(mean(c['baseline'][j]*(100 if j!=3 else 1)for c in group))for j in (0,2,3)])
        primary=('S','box')
        for strict in (False,True):
            print('guard' if strict else 'primary caps')
            for a in ARMS:
                for scheme in plans(a):
                    vals=summary(group,a,scheme,strict)
                    picks=[metrics(c,a,scheme,strict)[-1] for c in group]
                    print(a,scheme,*map(fmt,vals),picks)
            for a in 'ISPR':
                picks=[c['arms'][ARMS[a]]['picks']for c in group]
                key='-strict' if strict else ''
                print(a,'wide winner hits box, own, common',*[sum(z[plan+key]==z['wide'+key]for z in picks) for plan in ('box','own','common')])
            for ref in [('S','wide'),('S','own'),('I','own'),('P','own'),('H','own'),('R','own'),('I','box')]:
                d=effects(group,primary,ref,strict)
                loo=[mean(d[:i]+d[i+1:]) for i in range(len(d))]
                extra=summary(group,*primary,strict)[5]-summary(group,*ref,strict)[5]
                print('S-box vs','-'.join(ref),'mean',fmt(mean(d)),'extra fails',extra,'by seed',*map(fmt,d),'LOO',fmt(min(loo)),fmt(max(loo)))
                if not strict:
                    if ref==('S','wide'):replaced.append(mean(d)>=-1 and extra<=0)
                    if ref[0]!='S' and ref[1]=='own':beats.append(mean(d)>0 and extra<=0)
        print('paired S-box vs S-wide, rows new%, old%, delta-old-pp, delta-CE, flips%, #fail, #zero, feasible count, new val%, index')
        for c in group:
            print(c['meta']['seed'],*[list(map(fmt,metrics(c,'S',s))) for s in ('box','wide')])
    print('replacement by task',replaced,'all',all(replaced),'dominates controls',all(beats))
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='validation':
        d=load(sys.argv[2],False)
        assert d
        print('verified',len(d),'validation cells',sorted(d))
    else:report(load(sys.argv[1] if len(sys.argv)>1 else None))
