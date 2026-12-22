"""Full adaptation sweep. Validation and test are separate invocations."""
import argparse, bz2, gzip, hashlib, copy, json
from pathlib import Path
import numpy as np
import bench as b
from bench import t
import fetch_menu as data
from menus import root, seeds, tasks, arms
spec=json.loads((root/'menus.json').read_bytes())
def hashbytes(buf):return hashlib.sha256(buf).hexdigest()
def encode(rows):
    x=np.zeros((len(rows),56,14),dtype=np.int64)
    y=np.full(x.shape[:2],-100,dtype=np.int64)
    for i,r in enumerate(rows):
        for j,(word,tag) in enumerate(r):
            y[i,j]=b.tags.index(tag)
            w='^'+word.lower()+'$'
            terms=[word.lower(),w[:3],w[-3:],w[:2],w[-2:],'capital'+str(word[0].isupper())]+[w[h:h+3]for h in range(len(w)-2)]
            for h,z in enumerate(terms[:14]):
                x[i,j,h]=1+int.from_bytes(hashlib.blake2b(z.encode(),digest_size=4).digest(),'little')%8192
    return t.from_numpy(x),t.from_numpy(y)
def digits(folder,source):
    if source:
        img,lab=[gzip.decompress((folder/n).read_bytes()) for n in data.pairs['mn-us'][:2]]
        x=np.frombuffer(img,np.uint8,offset=16).reshape(60000,28,28).astype('f')/255
        y=np.frombuffer(lab,np.uint8,offset=8).astype('int64')
    else:
        lines=[s.split() for s in bz2.decompress((folder/'usps.bz2').read_bytes()).splitlines()]
        y=np.array([int(s[0])-1 for s in lines],dtype='int64')
        x=np.array([[z.split(b':')[1] for z in s[1:]]for s in lines],dtype='f').reshape(7291,16,16)
        x=(x+1)/2
    assert set(y)==set(range(10)) and 0<=x.min()<=x.max()<=1
    x=t.nn.functional.interpolate(t.from_numpy(x[:,None]),size=(8,8),mode='area').flatten(1)
    return x,t.from_numpy(y)
def parts(folder,task):
    data.files(folder,task)
    gen=np.random.default_rng(1222)
    seen=set()
    def fresh(key):
        if not key or key in seen:return False
        seen.add(key)
        return True
    result={s:[]for s in seeds}
    pos=task!='mn-us'
    for source in (True,False):
        sizes=(([650,70,50,500] if source else [70,50,500]) if pos else
               ([700,150,150,1000] if source else [180,120,1000]))
        if pos:
            code=data.pairs[task][int(not source)]
            rows=[]
            for s in (folder/(code+'.conllu')).read_text('utf-8').strip().split('\n\n'):
                r=[(f[1],f[3]) for l in s.splitlines() if (f:=l.split('\t'))[0].isdecimal()][:56]
                if fresh(tuple(w.lower() for w,_ in r)):rows.append(r)
            pool=range(len(rows))
        else:
            x,y=digits(folder,source)
            pool=[j for j,v in enumerate(x.numpy()) if fresh(v.tobytes())]
        print(task,'unique',len(pool),flush=True)
        assert len(pool)>=len(seeds)*sum(sizes)
        ids=gen.permutation(pool)[:len(seeds)*sum(sizes)].reshape(len(seeds),-1)
        for seed,indices in zip(seeds,ids):
            a,c=encode([rows[i] for i in indices]) if pos else (x[indices],y[indices])
            result[seed].extend(zip(a.split(sizes),c.split(sizes)))
    return result
def tensorhash(values):
    h=hashlib.sha256()
    for v in values:h.update(v.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()
def choose(vals,ids,strict):
    limit,flip=(.05,.075) if strict else (.075,.10)
    feasible=[j for j in [0,*ids] if vals[j] is not None and vals[j][3]-vals[0][3]<=limit+1e-8 and vals[j][4]<=flip+1e-8]
    return min(feasible,key=lambda j:(-vals[j][0],vals[j][1],j))
def fit(model,arm,j,batches,new,old):
    z=copy.deepcopy(model)
    z.eval()
    opt=t.optim.Adam(b.groups(z,spec['grid'][j]))
    for i,k in batches:
        z.zero_grad(set_to_none=True)
        if arm=='half':i,k=i[:len(i)//2],k[:len(k)//2]
        loss=b.loss(z,new,i)
        if arm in ('half','replay'):loss=.5*(loss+b.loss(z,old,k))
        loss.backward()
        opt.step()
        if arm=='project':
            n=z.B.in_features//4
            with t.no_grad():z.B.weight[:,-n:].copy_(model.B.weight[:,-n:])
    return z
def cell(args,seed,ds):
    name=f'{args.task}_{seed}'
    stage=args.stage
    path=args.out/(name+'.val')
    out=args.out/(name+'.json')
    dest=path if stage=='val' else out
    if dest.exists():raise FileExistsError(dest)
    train,old,cal,te,new,val,tn=[(x.to(args.device),y.to(args.device))for x,y in ds]
    pos=args.task!='mn-us'
    t.manual_seed(seed)
    base=b.init(b.Model(pos).to(args.device),train,args.device)
    n=16 if pos else 32
    rng=np.random.default_rng(1000+seed)
    batches=[(rng.choice(len(new[1]),n,False),rng.choice(len(old[1]),n,False))for _ in range(30)]
    ref=b.collect(base,cal)[0]
    start=b.stats(base,cal,val,ref)
    meta=dict(task=args.task,seed=seed,params=sum(p.numel()for p in base.parameters()),
              splits=[tensorhash(g)for g in ds],sizes=[int((y>=0).sum())for x,y in ds],
              weights=tensorhash(base.parameters()),batches=hashbytes(np.asarray(batches).tobytes()),
              torch=str(t.__version__),numpy=np.__version__,device=args.device,
              menu=hashbytes((root/'menus.json').read_bytes()))
    run=dict(meta=meta,arms={})
    if stage=='test':
        run=json.loads(path.read_bytes())
        assert meta==run['meta']
        tref=b.collect(base,te)[0]
        run['baseline']=b.stats(base,te,tn,tref)
        run['validation_sha']=hashbytes(path.read_bytes())
    for arm in (*arms,'half'):
        model,cond=b.changed(base,old,arm,3)
        before=b.collect(model,cal)[0]
        error=float((ref-before).abs().max())
        flips=int((ref.argmax(1)!=before.argmax(1)).sum())
        assert error<.001
        plans=spec['menus'][arm] if arm!='half' else {'own':spec['menus']['replay']['own']}
        if stage=='val':
            vals=[start]+[None]*105
            for j in sorted(set(sum(plans.values(),[]))):
                z=fit(model,arm,j,batches,new,old)
                scores=b.stats(z,cal,val,ref)
                vals[j]=scores if np.isfinite(scores).all() else None
            picks={key+suffix:choose(vals,ids,bool(suffix)) for key,ids in plans.items()for suffix in ('','-strict')}
            run['arms'][arm]=dict(condition=cond,error=error,flips=flips,vals=vals,picks=picks)
        else:
            rec=run['arms'][arm]
            assert start==rec['vals'][0] and flips==rec['flips']
            rec['test']={0:run['baseline']}
            for j in sorted(set(rec['picks'].values())-{0}):
                z=fit(model,arm,j,batches,new,old)
                assert np.allclose(b.stats(z,cal,val,ref),rec['vals'][j],atol=3e-5,rtol=0)
                rec['test'][j]=b.stats(z,te,tn,tref)
        print(stage,name,arm,flush=True)
    dest.write_bytes(json.dumps(run,allow_nan=False).encode())
    print(name,stage,hashbytes(dest.read_bytes()),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['val','test','data'])
    p.add_argument('task',choices=tasks)
    p.add_argument('folder',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--device',default='cpu',choices=['cpu','cuda'])
    p.add_argument('--seed',type=int,choices=seeds)
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    print(t.__version__,np.__version__,args,flush=True)
    for s,ds in parts(args.folder,args.task).items():
        if args.seed and args.seed!=s:continue
        if args.stage=='data':print(s,[len(y) for x,y in ds])
        else:cell(args,s,ds)
