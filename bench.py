"""Run locally. No data, model or test samples are distributed."""
from pathlib import Path
import itertools, sys, json, math, copy, hashlib, argparse, time
import numpy as np
import torch as t
from torch import nn
import torch.nn.functional as F

t.set_num_threads(1)
t.set_num_interop_threads(1)
t.backends.cuda.matmul.allow_tf32=False
tags='ADJ ADP ADV AUX CCONJ DET INTJ NOUN NUM PART PRON PROPN PUNCT SCONJ SYM VERB X'.split()
pins={'en_ewt':'3fb78e2b55482c8ee00caa653af436c88c9e5bc9a73ce26e4ae3ddc79d2b7e7b',
      'de_gsd':'b01561c37fafa1b505630f69d173ca0c015a91e444a2cfe7aeca67288b1c77f2'}

class Model(nn.Module):
    def __init__(self,pos):
        super().__init__()
        self.pos=pos
        d=64 if pos else 32
        if pos:
            self.emb=nn.Embedding(8193,d,padding_idx=0)
            self.pre=nn.Linear(d,d)
            self.ctx=nn.TransformerEncoderLayer(d,4,128,.15,'gelu',batch_first=True,norm_first=True)
            self.register_buffer('pe',.18*t.sin(t.arange(56)[:,None]*t.exp(-t.arange(d)//2*math.log(10000)/32)+(t.arange(d)%2)*math.pi/2))
            self.norm=nn.LayerNorm(d)
        else:
            self.mlp=nn.Sequential(nn.Linear(64,d),nn.GELU(),nn.Dropout(.15))
        self.A=nn.Linear(d,d,bias=False)
        self.B=nn.Linear(d,17 if pos else 10,bias=False)

    def forward(self,x):
        if self.pos:
            u=self.pre(.33*self.emb(x).sum(2))+self.pe
            z=self.norm(self.ctx(u,src_key_padding_mask=x[:,:,0].eq(0)))
        else:
            z=self.mlp(x)
        h=self.A(z)
        return self.B(h),h

def data(task,folder,dev):
    gen=np.random.default_rng(514)
    def pair(x,y):return t.as_tensor(x,device=dev),t.as_tensor(y,dtype=t.long,device=dev)
    if task!='pos':
        from sklearn.datasets import load_digits
        a,b=load_digits(return_X_y=True)
        idx=gen.permutation(np.sort(np.unique(a,axis=0,return_index=True)[1]))
        x=a[idx].astype(np.float32).reshape(-1,8,8)/16
        if task=='turn':x[1200:]=np.rot90(x[1200:],axes=(1,2)).copy()
        else:
            x[1200:,:,1:]=x[1200:,:,:-1].copy()
            x[1200:,:,0]=0
        x,y=pair(x.reshape(-1,64),b[idx])
        stops=[0,700,850,1000,1200,1380,1500,len(y)]
        return [(x[i:j],y[i:j]) for i,j in zip(stops,stops[1:])]
    seen=set()
    out=[]
    for code,stops in [('en_ewt',[0,650,720,770,970]),('de_gsd',[0,70,120,320])]:
        buf=(folder/(code+'.conllu')).read_bytes()
        assert hashlib.sha256(buf).hexdigest()==pins[code]
        rows=[]
        for s in buf.decode().strip().split('\n\n'):
            r=[(f[1],f[3]) for l in s.splitlines() if (f:=l.split('\t'))[0].isdecimal()][:56]
            key=tuple(w.lower() for w,_ in r)
            if key and key not in seen:rows.append(r)
            seen.add(key)
        x=np.zeros((stops[-1],56,14),dtype=np.int64)
        y=np.full(x.shape[:2],-100,dtype=np.int64)
        for i,k in enumerate(gen.permutation(len(rows))[:len(x)]):
            for j,(word,tag) in enumerate(rows[k]):
                y[i,j]=tags.index(tag)
                w='^'+word.lower()+'$'
                terms=[word.lower(),w[:3],w[-3:],w[:2],w[-2:],'capital'+str(word[0].isupper())]+[w[h:h+3]for h in range(len(w)-2)]
                for h,z in enumerate(terms[:14]):
                    x[i,j,h]=1+int.from_bytes(hashlib.blake2b(z.encode(),digest_size=4).digest(),'little')%8192
        x,y=pair(x,y)
        out.extend((x[i:j],y[i:j]) for i,j in zip(stops,stops[1:]))
    return out

def loss(net,pool,idx):
    x,y=pool
    a,_=net(x[idx])
    return F.cross_entropy(a.flatten(0,-2),y[idx].reshape(-1))

@t.no_grad()
def collect(net,pool):
    net.eval()
    x,y=pool
    a,h=map(t.cat,zip(*(net(b) for b in x.split(32))))
    ok=y>=0
    return a[ok],h[ok],y[ok]

def stats(net,old,new,ref):
    a,_,y=collect(net,old)
    b,_,z=collect(net,new)
    return [float(v) for v in [b.argmax(1).eq(z).float().mean(), F.cross_entropy(b,z),
        a.argmax(1).eq(y).float().mean(),F.cross_entropy(a,y),a.argmax(1).ne(ref.argmax(1)).float().mean()]]

def init(net,old,dev):
    opt=t.optim.AdamW(net.parameters(),lr=.004,weight_decay=.01)
    for _ in range(14 if net.pos else 25):
        for ids in t.randperm(len(old[1])).split(32):
            opt.zero_grad(set_to_none=True)
            loss(net,old,ids).backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
    return net.eval().requires_grad_(False)

def changed(base,old,method,scope):
    net=copy.deepcopy(base)
    A,B=net.A.weight,net.B.weight
    dim=A.shape[0]
    L=t.eye(dim,dtype=t.float64,device=A.device)
    if method.startswith('sib'):
        A.requires_grad_(True)
        B.requires_grad_(True)
        loss(net,old,slice(0,16)).backward()
        g,h=A.grad.double(),B.grad.double()
        ga,gb=(g.norm(),h.norm()) if method=='sib_scalar' else (g.norm(dim=1),h.norm(dim=0))
        # A' = A / alpha, B' = B * alpha
        k=((gb+1e-30)/(ga+1e-30)).sqrt().clamp(.1,10)
        L=L*(k.reciprocal() if method=='sib_reverse' else k)
        net.zero_grad(set_to_none=True)
    if method in ['pca','scaled','zca','project']:
        H=collect(net,old)[1].double()
        l,P=t.linalg.eigh(H.T@H/len(H))
        l=l.clamp_min(1e-14)
        L=P.T
        if method in ['scaled','zca']:
            L=t.diag((l.quantile(.5)/l).sqrt().clamp(.1,10))@L
            if method=='zca':L=P@L
    with t.no_grad():
        A.copy_(L@A.double())
        B.copy_(B.double()@t.linalg.inv(L))
    net.requires_grad_(scope==3)
    B.requires_grad_(True)
    A.requires_grad_(scope>=2)
    return net,float(t.linalg.cond(L))

def groups(net,lr):
    params=list(net.parameters())
    assert params[-1] is net.B.weight and params[-2] is net.A.weight
    return [dict(params=g,lr=r) for g,r in zip([params[-1:],params[-2:-1],params[:-2]],lr)]

def rates(scope):
    common=[(r,)*scope for r in [.00005,.000125,.00032,.0008,.002,.005,.0125,.032,.08]]
    extra=[r for r in itertools.product([.00032,.002,.0125],repeat=scope) if r not in common]
    np.random.default_rng(703).shuffle(extra)
    return common+extra

def pick(rows,k='end',cap='both',cut=float('inf'),common=False):
    ids=[i for i,r in enumerate(rows) if (not i or ((not common or i<=9) and r['elapsed']<=cut
       and (cap=='ce' or r[k][4]<=.10000001) and (cap=='flip' or r[k][3]-rows[0][k][3]<=.07500001)))]
    return max(ids,key=lambda i:(rows[i][k][0],-rows[i][k][1]))

def run(args,task,ds,seed,scope,drop,base):
    _,old,cal,te,new,val,tn=ds
    def clock():
        if args.device=='cuda':t.cuda.synchronize()
        return time.perf_counter()
    b=16 if base.pos else 32
    rng=np.random.default_rng(1000+seed)
    batches=[(rng.choice(len(new[1]),b,False),rng.choice(len(old[1]),b,False)) for _ in range(30)]
    ref=collect(base,cal)[0]
    start=stats(base,cal,val,ref)
    menus=['identity','scaled'] if drop else ['identity','pca','scaled','zca','sib','sib_scalar','sib_reverse','project','replay']
    menus=list(getattr(args,"menus",menus))
    rng.shuffle(menus)
    out={}
    for method in menus:
        zero=clock()
        model,cond=changed(base,old,method,scope)
        before=collect(model,cal)[0]
        diff=float((ref-before).abs().max())
        flips=int((ref.argmax(1)!=before.argmax(1)).sum())
        rows=[dict(rate=[],elapsed=0.,proxy=start,short=start,end=start)]
        def gradient(z,ix):
            z.train(drop)
            z.zero_grad(set_to_none=True)
            i,j=batches[ix]
            value=loss(z,new,i)
            if method=='replay':value=(value+loss(z,old,j))*.5
            value.backward()
            return value
        def restore(z):
            if method=='project':
                n=z.B.in_features//4
                with t.no_grad():z.B.weight[:,-n:].copy_(model.B.weight[:,-n:])
        # One gradient, no iterative fitting. Extrapolate the displacement in parameter space.
        t.manual_seed(8000+seed)
        probe=copy.deepcopy(model)
        gradient(probe,0)
        delta=[p.grad/(p.grad.abs()+1.e-8) if p.grad is not None else None for p in probe.parameters()]
        rg=rates(scope)
        proxies=[]
        for rate in rg:
            z=copy.deepcopy(model)
            with t.no_grad():
                for g in groups(z,rate):
                    for p in g['params']:
                        p.add_(delta[next(i for i,v in enumerate(z.parameters()) if v is p)],alpha=-30*g['lr'])
                restore(z)
            proxies.append(stats(z,cal,val,ref))
        cost=clock()-zero
        def train(rate,check=True):
            z=copy.deepcopy(model)
            if not rate:return copy.deepcopy(base),start,0.
            opt=t.optim.Adam(groups(z,rate))
            t.manual_seed(8000+seed)
            short=None
            for ix in range(30):
                gradient(z,ix)
                opt.step()
                restore(z)
                if ix==4 and check:
                    short=stats(z,cal,val,ref)
                    mark=clock()
            return z,short,mark if check else 0.
        for rate,pred in zip(rg,proxies):
            begin=clock()
            z,short,mark=train(rate)
            end=stats(z,cal,val,ref)
            rows.append(dict(rate=rate,proxy=pred,short=short,end=end,elapsed=clock()-zero,shorttime=mark-begin))
        out[method]=dict(cond=cond,diff=diff,flips=flips,rows=rows,probe_seconds=cost,seconds=rows[-1]['elapsed'])
    cut=min(v['seconds']for v in out.values())
    for v in out.values():
        rows=v['rows']
        v['choices']={**{k:pick(rows,k)for k in ['proxy','short','end']},
            'ce':pick(rows,cap='ce'),'flip':pick(rows,cap='flip'),'common':pick(rows,common=True),'timed':pick(rows,cut=cut)}
    path=args.out/f'{task}_{seed}_{scope}_{int(drop)}'
    path.with_suffix('.validation').write_text(json.dumps(out,allow_nan=False))
    # All arm choices in the cell have been committed before either test view.
    testref=collect(base,te)[0]
    for method,v in out.items():
        model,_=changed(base,old,method,scope)
        scores={}
        for j in sorted({0,*v['choices'].values()}):
            z,_,_=train(v['rows'][j]['rate'],False)
            devmetrics=stats(z,cal,val,ref)
            assert np.allclose(devmetrics,v['rows'][j]['end'],atol=3e-5), (path,method,j,devmetrics)
            scores[j]=stats(z,te,tn,testref)
        v['test']=scores
    path.with_suffix('.json').write_text(json.dumps(out,allow_nan=False))
    print(path.name,round(sum(v['seconds']for v in out.values()),2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('task',choices=['shift','turn','pos'])
    parser.add_argument('--device',default='cpu',choices=['cpu','cuda'])
    parser.add_argument('--folder',type=Path,default=Path('.'))
    parser.add_argument('--out',type=Path,default=Path('results'))
    parser.add_argument('--seed',type=int)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    ds=data(args.task,args.folder,args.device)
    print(t.__version__,np.__version__,args,[len(y)for x,y in ds],flush=True)
    for seed in ([args.seed]if args.seed else ([41,53,67]if args.task=='pos' else [41,53,67,79,97])):
        t.manual_seed(seed)
        base=init(Model(args.task=='pos').to(args.device),ds[0],args.device)
        print(seed,sum(p.numel() for p in base.parameters()),flush=True)
        for scope in (1,2,3):
            for drop in (False,True):
                run(args,args.task,ds,seed,scope,drop,base)


