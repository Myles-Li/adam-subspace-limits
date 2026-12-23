"""Recompute all four LaTeX tables and the original prediction counts offline."""
from pathlib import Path
from statistics import mean
from collections import Counter
import gzip, json, re

root = Path(__file__).resolve().parent
txt = (root / 'paper.tex').read_text(encoding='utf8')
old = (root / 'paper.typ').read_text(encoding='utf8')
blocks = re.findall(r'\\begin\{table\}(.*?)\\end\{table\}', txt, re.S)
assert len(blocks) == 4
tables = []
for i, block in enumerate(blocks, 1):
    assert r'\label{tab:%d}' % i in block
    body = block.split(r'\midrule')[1].split(r'\bottomrule')[0]
    rows = [[cell.strip().strip('$') for cell in line.split('&')]
            for line in body.split(r'\\') if line.strip()]
    tables.append(rows)
assert list(map(len, tables)) == [9, 3, 7, 9]
# Check all row labels, signs, units of comparison and values against the v1.1.0 source.
old_rows = [re.findall(r'\[([^]]+)\]', line.replace('−', '-'))
            for line in old.splitlines() if line.startswith('[')]
assert sum(tables, []) == old_rows
print('LaTeX rows match all 28 original rows')
rows = tables[0] + tables[1]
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
    for task,scope,*line in subset:
        name={'German':'pos','Turn':'turn','Shift':'shift'}[task]
        code=['','Head','Pair','Full'].index(scope)
        samples=[o for k,o in d.items() if k.startswith(name+'_')and k.endswith('_%d_0'%code)]
        assert len(samples)==(3 if name=='pos' else 5)
        means=[mean(outcome(o[m],'end')[1]for o in samples) for m in ('identity','scaled','project','replay')]
        vals=means+[means[1]-means[0]]
        cells=list(map(float,line))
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

# Independently reconstruct the validation choices for the eight-trial study.
get=lambda f:json.loads(gzip.decompress((root/f).read_bytes()))
data=get('menu_scores.json.gz')
extra=get('half.json.gz')
menus=json.loads((root/'menus.json').read_bytes())
t3,t4=tables[2:]
tasks=['it-pt','nl-pl','mn-us']
modes=[('scaled','box'),('scaled','own'),('identity','own'),('project','own'),('replay','own'),('replay','common'),('half','borrowed'),('half','self'),('half','common')]
supp=menus['menus']
a=extra['dev']
w=[]
for n,v in sorted(a.items()):
    w.append([max(0,r[0]-v[0][0])*(5 if n.startswith('pos') else 3)
              if r[4]<=.10000001 and r[3]-v[0][3]<=.07500001 else 0 for r in v])
cache=[0.]*len(w)
own=[]
for _ in range(8):
    j=max((j for j in range(1,106)if j not in own),key=lambda j:(sum(max(0,r[j]-b) for r,b in zip(w,cache)),sum(r[j]for r in w),-j))
    cache=[max(b,r[j])for r,b in zip(w,cache)]
    own.append(j)
assert own==[20,65,7,3,27,22,64,56],own
box=[k for k,r in enumerate(menus['grid']) if r and r[0]in [.002,.0125]and all(x in [5e-5,.00032] for x in r[1:])]
assert len(box)==8
def getbest(k,mode,plan):
    c=data[k]
    if mode=='half' and plan in ('self','common'):
        z=extra['test'][k]
        ids=own if plan=='self' else list(range(1,9))
        vals=z['v']
    else:
        z=c['arms'][mode];vals=z['vals']
        if plan=='borrowed':ids=supp['replay']['own']
        elif plan=='wide':ids=list(range(1,106))
        elif plan=='box':ids=box
        else:ids=supp[mode][plan]
    j=0
    for i in sorted(ids):
        if vals[i][4]>.10000001 or vals[i][3]-vals[0][3]>.07500001:continue
        if vals[i][0]>vals[j][0] or vals[i][0]==vals[j][0] and vals[i][1]<vals[j][1]:j=i
    assert j==z['picks']['own' if plan=='borrowed' else plan]
    acc,_,o,ce,flip=z['test'][str(j)]
    dc=ce-c['baseline'][3]
    return 100*acc,100*(o-c['baseline'][2]),dc,100*flip,int(flip>.10000001 or dc>.07500001),j

def avg(rows):return [mean(col) if i<4 else sum(col) for i,col in enumerate(zip(*rows)) if i<5]
def signed(z,n):return f'{z:+.{n}f}'
hits=[0,0]
for ix,task in enumerate(tasks):
    keys=sorted(k for k in data if k.startswith(task))
    assert len(keys)==5
    for row,(mode,plan) in zip(t4,modes,strict=True):
        a=avg([getbest(k,mode,plan)for k in keys])
        assert row[ix+1]==f'{a[0]:.2f} ({a[4]})',(task,row,a)
    for plan in ['wide','box','own']:
        z=[getbest(k,'scaled',plan)for k in keys]
        if plan!='wide':
            hits[int(plan=='own')]+=sum(r[-1]==getbest(k,'scaled','wide')[-1]for k,r in zip(keys,z))
        a=avg(z)
        row=t3[[0,3,4][ix]+(['wide','box','own'].index(plan) if ix!=1 else 0)]
        expect=[f'{a[0]:.2f}',signed(a[1],2),signed(a[2],3),f'{a[3]:.2f}',f'{a[4]}/5']
        assert row[2:]==expect,(task,plan,row,expect)
    assert all(getbest(k,'scaled','box')[0]>getbest(k,'identity','own')[0]for k in keys)
    print(task,'Tables 3 and 4 matched')
assert hits==[12,14]
print('coverage',hits,'of',len(data))
