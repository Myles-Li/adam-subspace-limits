"""Descriptive validation diagnostic. Never uses new test outcomes for tuning."""
from menu_report import spec,load,here,eligible,ARMS,TASKS,SEEDS
import numpy as np
from statistics import mean
from pathlib import Path
import gzip,json,sys

def old_check():
    old=json.loads(gzip.decompress((here/'wide.json.gz').read_bytes()))
    # Rebuild portfolios by scanning the entire old validation table column-by-column.
    for code in 'ISPR':
        arm=ARMS[code]
        samples=[]
        weights=[]
        counts=[]
        for name in ['pos','shift','turn']:
            group=[v[arm] for k,v in sorted(old.items()) if k.split('_')[0]==name and k.endswith('_3_0')]
            n=0
            for record in group:
                v=[r['end'] for r in record['rows']]
                rates=[r['rate'] for r in record['rows']]
                assert rates==spec['grid']
                u=[a if flip<=.10000001 and ce<=.07500001+v[0][3] else 0. for a,_,_,ce,flip in v]
                samples.append(u)
                weights.append(15//len(group))
                j=max(range(106),key=lambda i:(u[i],-v[i][1]))
                b,a,g=rates[j]
                n+=int(b in [.002,.0125] and a in [.00005,.00032] and g in [.00005,.00032])
            counts.append(n)
        assert counts==spec['hits'][arm]
        U=np.array(samples,dtype=np.float64)
        U=np.maximum(U-U[:,0:1],0.)*np.array(weights)[:,None]
        used=[0]
        for i in range(8):
            choice=max(set(range(106))-set(used),key=lambda j:(
                U[:,used+[j]].max(axis=1).sum(),U[:,j].sum(),-j))
            used.append(choice)
        assert used[1:]==spec['menus'][arm]['own']
        print('development',code,'box hits',counts,'own',used[1:])
def diagnose(data):
    # The same 4096 ordered draws are reused across methods, seeds and tasks.
    rng=np.random.default_rng(2203)
    draws=np.array([rng.choice(105,8,replace=False)+1 for _ in range(4096)])
    print('mean feasible validation gain over the unchanged model in pp')
    print('task method box own common wide | mean random, 5/95 percentiles, fraction matching or beating box')
    for task in TASKS:
        for code in 'ISPR':
            name=ARMS[code]
            rows=[]
            for s in SEEDS:
                v=data[f'{task}_{s}']['arms'][name]['vals']
                allow=set(eligible(v,range(1,106),False))
                rows.append([100*max(v[i][0]-v[0][0],0) if i in allow else 0 for i in range(106)])
            gains=np.array(rows)
            named=[gains[:,spec['menus'][name][k]].max(axis=1).mean()for k in ['box','own','common','wide']]
            other=gains[:,draws].max(axis=2).mean(axis=0)
            print(task,code,*[f'{z:.4f}' for z in [*named,other.mean(),*np.quantile(other,[.05,.95]),np.mean(other>=named[0])]])
def omit_source(data):
    # After seeing the study, probe dependence on each development source.
    old=json.loads(gzip.decompress((here/'wide.json.gz').read_bytes()))
    for names in [('pos',),('shift','turn'),('pos','shift','turn')]:
        a=[]
        for name in names:
            for key,o in sorted(old.items()):
                if not key.startswith(name+'_') or not key.endswith('_3_0'):continue
                v=[x['end']for x in o['scaled']['rows']]
                allowed=set(eligible(v,range(1,106),False))
                a.append([(5 if name=='pos' else 3)*max(r[0]-v[0][0],0) if j in allowed else 0 for j,r in enumerate(v)])
        U=np.array(a)
        used=[0]
        for i in range(8):
            used.append(max(set(range(106))-set(used),key=lambda j:(U[:,used+[j]].max(1).sum(),U[:,j].sum(),-j)))
        if len(names)==3:assert used[1:]==spec['menus']['scaled']['own']
        gaps=[];hits=[]
        for task in TASKS:
            d=0;h=0
            for seed in SEEDS:
                r=data[f'{task}_{seed}']['arms']['scaled']
                v=r['vals']
                best=r['picks']['wide']
                d+=v[best][0]-max(v[i][0] for i in eligible(v,used[1:],False))
                h+=best in used
            hits.append(h)
            gaps.append(round(d*20,3))
        print('development source',names,'S list',used[1:],'winner coverage',hits,'mean validation gaps pp',gaps)
if __name__=='__main__':
    old_check()
    if '--old-only' not in sys.argv:
        data=load()
        diagnose(data)
        omit_source(data)
