"""Independent parsing, selection inputs and winner replay. Shares Model and PyTorch.
Usage: python -B menu_replay.py DATA TASK [--device cuda] [--extra]
"""
import argparse,bz2,copy,gzip,hashlib,json,struct
from pathlib import Path
import torch
import numpy as np
from bench import Model
from menu_report import load,spec,ARMS,SEEDS,TASKS
from fetch_menu import files
F=torch.nn.functional
root=Path(__file__).resolve().parent

def fingerprint(*tensors):
    return hashlib.sha256(b''.join(a.detach().cpu().numpy().tobytes() for a in tensors)).hexdigest()

def read_ud(f,seen):
    sents=[]
    sentence=[]
    for line in f.read_text(encoding='utf8').splitlines()+['']:
        if line.strip():
            cols=line.split('\t')
            if cols[0].isdigit() and len(sentence)<56:
                sentence.append((cols[1],cols[3]))
        elif sentence:
            key=tuple(t.lower() for t,_ in sentence)
            if key not in seen:sents.append(sentence)
            seen.add(key)
            sentence=[]
    return sents

def tensorize(rows):
    tag={w:i for i,w in enumerate('ADJ ADP ADV AUX CCONJ DET INTJ NOUN NUM PART PRON PROPN PUNCT SCONJ SYM VERB X'.split())}
    words=np.zeros([len(rows),56,14],np.int64)
    labels=np.full([len(rows),56],-100,np.int64)
    def code(w):
        return (struct.unpack('<I',hashlib.blake2b(w.encode('utf8'),digest_size=4).digest())[0]&8191)+1
    for r,sent in enumerate(rows):
        for c,(word,y) in enumerate(sent):
            labels[r,c]=tag[y]
            w=word.lower()
            t='^'+w+'$'
            tokens=[w,t[0:3],t[-3:],t[0:2],t[-2:],f'capital{word[0].isupper()}']
            tokens.extend(t[i-2:i+1]for i in range(2,min(10,len(t))))
            words[r,c,:len(tokens)]=list(map(code,tokens))
    return torch.from_numpy(words),torch.from_numpy(labels)

def read_images(folder,us):
    if us:
        labels=[]
        rows=[]
        with bz2.open(folder/'usps.bz2','rt',encoding='ascii') as f:
            for s in f:
                label,*items=s.split()
                labels.append(int(label)-1)
                indices,values=zip(*(v.split(':') for v in items))
                assert list(map(int,indices))==list(range(1,257))
                rows.append(list(map(float,values)))
        x=torch.tensor(rows,dtype=torch.float32).reshape(-1,1,16,16)*.5+.5
        y=torch.tensor(labels)
    else:
        with gzip.open(folder/'train-images-idx3-ubyte.gz') as f:
            assert struct.unpack('>IIII',f.read(16))==(2051,60000,28,28)
            x=torch.frombuffer(bytearray(f.read()),dtype=torch.uint8).view(-1,1,28,28).float()/255
        with gzip.open(folder/'train-labels-idx1-ubyte.gz') as f:
            assert struct.unpack('>II',f.read(8))==(2049,60000)
            y=torch.tensor(list(f.read()))
    return torch.nn.AdaptiveAvgPool2d((8,8))(x).reshape(len(y),64),y

def prepare(folder,task):
    files(folder,task)
    prng=np.random.Generator(np.random.PCG64(1222))
    seen=set()
    pos=task!='mn-us'
    blocks=[[] for i in SEEDS]
    for domain in [0,1]:
        if pos:
            name={'it-pt':['it_isdt','pt_bosque'],'nl-pl':['nl_alpino','pl_lfg']}[task][domain]
            rows=read_ud(folder/(name+'.conllu'),seen)
            n=len(rows)
            sizes=[[650,70,50,500],[70,50,500]][domain]
        else:
            x,y=read_images(folder,domain)
            inds=[]
            for k,row in enumerate(x.numpy()):
                key=row.tobytes()
                if key not in seen:inds.append(k)
                seen.add(key)
            n=len(inds)
            sizes=[[700,150,150,1000],[180,120,1000]][domain]
        order=prng.permutation(n)
        stop=0
        for parts in blocks:
            for count in sizes:
                subset=order[stop:stop+count]
                stop+=count
                if pos:parts.append(tensorize([rows[i] for i in subset]))
                else:
                    sub=[inds[i] for i in subset]
                    parts.append((x[sub],y[sub]))
        assert len(set(order[:stop]))==stop
    return blocks

@torch.no_grad()
def predict(model,pool):
    x,y=pool
    logits=[]
    hidden=[]
    for offset in range(0,len(y),32):
        output,h=model(x[offset:offset+32])
        logits.append(output)
        hidden.append(h)
    return torch.cat(logits)[y!=-100],torch.cat(hidden)[y!=-100],y[y!=-100]

def pretrain(seed,pos,pool,dev):
    torch.manual_seed(seed)
    model=Model(pos).to(dev)
    opt=torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.01)
    x,y=pool
    for epoch in range(14 if pos else 25):
        order=torch.randperm(len(x))
        for i in range(0,len(y),32):
            idx=order[i:i+32]
            logits,_=model(x[idx])
            target=y[idx].flatten()
            opt.zero_grad()
            F.cross_entropy(logits.reshape(len(target),-1),target).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),max_norm=1.)
            opt.step()
    return model.eval()

def adapt(net,arm,idx,schedule,new,old):
    if not idx:return net
    model=copy.deepcopy(net)
    A,B=model.A.weight,model.B.weight
    freeze=B.shape[1]//4
    if arm in ['S','P']:
        hidden=predict(net,old)[1].to(torch.float64)
        lam,U=torch.linalg.eigh(hidden.mT@hidden/hidden.size(0))
        lam=lam.clamp_min(1e-14)
        change=U.mT
        if arm=='S':
            median=(lam[len(lam)//2-1]+lam[len(lam)//2])/2
            change=(median/lam).sqrt().clip(.1,10)[:,None]*change
        with torch.no_grad():
            A.copy_(change@A.double())
            B.copy_(B.double()@torch.linalg.inv(change))
    saved=B[:,-freeze:].detach().clone()
    blocks=[[],[],[]]
    for name,param in model.named_parameters():
        slot={'A.weight':0,'B.weight':1}.get(name,2)
        blocks[slot].append(param)
    b,a,u=spec['grid'][idx]
    opt=torch.optim.Adam([{'params':ps,'lr':r} for ps,r in zip(blocks,(a,b,u))],lr=0.)
    for step,(nids,oids) in enumerate(schedule):
        def ce(data,inds):
            ids=inds[:len(inds)//2] if arm=='H' else inds
            x,y=data
            pred=model(x[ids])[0]
            return F.cross_entropy(pred.reshape(-1,pred.size(-1)),y[ids].flatten())
        opt.zero_grad()
        cost=ce(new,nids)
        if arm in ('R','H'):cost=(cost+ce(old,oids))/2.
        cost.backward()
        opt.step()
        if arm=='P':
            with torch.no_grad():B[:,-freeze:]=saved
    return model

def evaluate(net,left,right,ref):
    def measure(ds):
        pred,_,y=predict(net,ds)
        hard=pred.argmax(dim=-1)
        acc=int((hard==y).sum())/len(y)
        loss=float((-pred.double().log_softmax(-1)[torch.arange(len(y)),y]).mean())
        return [acc,loss],hard
    old,h=measure(left)
    new,_=measure(right)
    return np.array(new+old+[int((h!=ref).sum())/len(ref)])

def main(args):
    rows=load(args.scores,not args.data_only)
    pos=args.task!='mn-us'
    for seed,parts in zip(SEEDS,prepare(args.folder,args.task)):
        name=f'{args.task}_{seed}'
        if name not in rows and args.data_only:continue
        c=rows[name]
        meta=c['meta']
        assert [fingerprint(*ds)for ds in parts]==meta['splits']
        if args.data_only:
            print('split check',name,flush=True)
            continue
        parts=[(x.to(args.device),y.to(args.device))for x,y in parts]
        train,old,cal,told,new,val,tnew=parts
        base=pretrain(seed,pos,train,args.device)
        assert fingerprint(*base.parameters())==meta['weights']
        rng=np.random.Generator(np.random.PCG64(1000+seed))
        batch=16 if pos else 32
        pairs=[(rng.choice(len(new[1]),size=batch,replace=False),rng.choice(len(old[1]),size=batch,replace=False))for i in range(30)]
        assert hashlib.sha256(np.stack(pairs).tobytes()).hexdigest()==meta['batches']
        ref=predict(base,cal)[0].argmax(-1)
        testref=predict(base,told)[0].argmax(-1)
        gaps=[]
        fitted=0
        for arm,m in ARMS.items():
            record=c['arms'][m]
            if args.extra and arm=='H' and args.scores is None:
                supp=json.loads(gzip.decompress((root/'half.json.gz').read_bytes()))['test'][name]
                for idx,valscore in enumerate(supp['v']):
                    if valscore is None:continue
                    prev=record['vals'][idx]
                    assert prev is None or prev==valscore
                    record['vals'][idx]=valscore
                for idx,score in supp['test'].items():
                    assert record['test'].get(idx,score)==score
                    record['test'][idx]=score
            selected=set(map(int,record['test']))
            check=selected.copy()
            if args.extra:
                check.update(spec['menus'][m if arm!='H' else 'replay']['own'])
                if arm=='H' and args.scores is None:
                    check.update(j for j,v in enumerate(record['vals']) if v)
                if arm=='S':check.update(spec['menus'][m]['box'])
            for i in sorted(check):
                z=adapt(base,arm,i,pairs,new,old)
                fitted+=int(i!=0)
                d=abs(evaluate(z,cal,val,ref)-record['vals'][i])
                gaps.extend(d)
                if i in selected:gaps.extend(abs(evaluate(z,told,tnew,testref)-record['test'][str(i)]))
                assert max(gaps)<5e-5,(name,arm,i,max(gaps))
        print('verified',name,'trials',fitted,'metrics',len(gaps),'max difference',max(gaps),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('task',choices=TASKS)
    p.add_argument('--device',default='cpu')
    p.add_argument('--extra',action='store_true')
    p.add_argument('--data-only',action='store_true')
    p.add_argument('--scores',type=Path)
    main(p.parse_args())
