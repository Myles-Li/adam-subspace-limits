"""Post hoc equal-example control. No changes to locked menu_run.py."""
from pathlib import Path
import json,sys,gzip,hashlib
from statistics import mean
import numpy as np
from menu_report import load,spec,SEEDS,TASKS,eligible
here=Path(__file__).resolve().parent
DEV={'pos':[41,53,67],'turn':[41,53,67,79,97],'shift':[41,53,67,79,97]}

def portfolio(d):
    gains=[]
    for task,ss in DEV.items():
        for seed in ss:
            a=d[f'{task}_{seed}']
            feasible=eligible(a,range(1,106),False)
            gains.append([max(0,r[0]-a[0][0])*(15//len(ss)) if i in feasible else 0 for i,r in enumerate(a)])
    mat=np.array(gains)
    top=[0]
    for i in range(8):
        j=max(set(range(1,106))-set(top),key=lambda k:(mat[:,top+[k]].max(1).sum(),mat[:,k].sum(),-k))
        top.append(j)
    return {'self':top[1:],'common':list(range(1,9))}
def devdata(out):
    return {f.stem:json.loads(f.read_bytes())for f in out.glob('*.dev')}
def train(stage,task,folder,out):
    import menu_run as run
    b=run.b
    dev='cuda' if task in ['pos','it-pt','nl-pl'] else 'cpu'
    out.mkdir(exist_ok=True,parents=True)
    if stage=='dev':
        ds=b.data(task,folder,dev)
        parts={seed:ds for seed in DEV[task]}
        old=json.loads(gzip.decompress((here/'wide.json.gz').read_bytes()))
        indices=list(range(1,106))
    else:
        plans=portfolio(devdata(out))
        print(plans,flush=True)
        parts=run.parts(folder,task)
        old=load()
        indices=sorted(set(plans['self']+plans['common']))
    for seed,ds in parts.items():
        name=f'{task}_{seed}'
        path=out/(name+'.'+stage)
        assert not path.exists()
        train,buf,cal,te,new,val,tn=[(x.to(dev),y.to(dev))for x,y in ds]
        b.t.manual_seed(seed)
        base=b.init(b.Model(dev=='cuda').to(dev),train,dev)
        n=16 if base.pos else 32
        rng=np.random.default_rng(1000+seed)
        batches=[(rng.choice(len(new[1]),n,False),rng.choice(len(buf[1]),n,False)) for _ in range(30)]
        ref=b.collect(base,cal)[0]
        start=b.stats(base,cal,val,ref)
        if stage=='dev':
            assert start==old[name+'_3_0']['replay']['rows'][0]['end']
        else:
            a=old[name]
            assert start==a['arms']['half']['vals'][0]
            assert a['meta']['weights']==run.tensorhash(base.parameters())
            assert a['meta']['batches']==hashlib.sha256(np.asarray(batches).tobytes()).hexdigest()
        model,_=b.changed(base,buf,'half',3)
        if stage!='test':
            vals=[start]+[None]*105
            for j in indices:
                z=run.fit(model,'half',j,batches,new,buf)
                vals[j]=b.stats(z,cal,val,ref)
                if stage=='val' and a['arms']['half']['vals'][j]:
                    assert vals[j]==a['arms']['half']['vals'][j]
            rec=vals
            if stage=='val':
                picks={k:run.choose(vals,ids,False) for k,ids in plans.items()}
                rec={'v':vals,'picks':picks}
        else:
            raw=(out/(name+'.val')).read_bytes()
            rec=json.loads(raw)
            rec['sha']=hashlib.sha256(raw).hexdigest()
            refte=b.collect(base,te)[0]
            result={'0':b.stats(base,te,tn,refte)}
            assert result['0']==a['baseline']
            for j in set(rec['picks'].values())-{0}:
                z=run.fit(model,'half',j,batches,new,buf)
                assert b.stats(z,cal,val,ref)==rec['v'][j]
                result[str(j)]=b.stats(z,te,tn,refte)
            rec['test']=result
        path.write_bytes(json.dumps(rec,allow_nan=False).encode())
        print(stage,name,hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)
def report(folder=None):
    if folder:
        obj={'dev':devdata(folder),'test':{f.stem:json.loads(f.read_bytes()) for f in sorted(folder.glob('*.test'))}}
    else:obj=json.loads(gzip.decompress((here/'half.json.gz').read_bytes()))
    primary=load()
    assert len(obj['dev'])==13 and set(obj['test'])==set(primary)
    plans=portfolio(obj['dev'])
    print('post hoc H lists',plans)
    for task in TASKS:
        for k,ids in plans.items():
            rows=[]
            for seed in SEEDS:
                name=f'{task}_{seed}'
                x=obj['test'][name]
                raw=json.dumps({'v':x['v'],'picks':x['picks']}).encode()
                assert hashlib.sha256(raw).hexdigest()==x['sha']
                if folder:assert raw==(folder/(name+'.val')).read_bytes()
                ok=eligible(x['v'],ids,False)
                j=min(ok,key=lambda i:(-x['v'][i][0],x['v'][i][1],i))
                assert j==x['picks'][k]
                new,_,old,loss,flip=x['test'][str(j)]
                init=x['test']['0']
                assert init==primary[name]['baseline']
                dc=loss-init[3]
                rows.append([new*100,(old-init[2])*100,dc,flip*100,int(dc>.07500001 or flip>.10000001),j])
            print(task,k,'new, d-old, d-CE, flip, failures, ids',*[round(mean(c),5)for c in list(zip(*rows))[:4]],sum(r[-2]for r in rows),[r[-1]for r in rows])
    if folder:(here/'half.json.gz').write_bytes(gzip.compress(json.dumps(obj,separators=(',',':')).encode(),mtime=0))
if __name__=='__main__':
    if len(sys.argv)==1:report()
    elif sys.argv[1]=='pack':report(Path(sys.argv[2]))
    elif sys.argv[1]=='lists':print(portfolio(devdata(Path(sys.argv[2]))))
    else:train(sys.argv[1],sys.argv[2],Path(sys.argv[3]),Path(sys.argv[4]))
