"""Recompute selection and aggregate scores without training or network access."""
import json,gzip,sys,itertools
from pathlib import Path
from statistics import mean
from collections import Counter
here=Path(__file__).resolve().parent
def read(root):
    if root.is_dir():
        return {p.stem:json.loads(p.read_text()) for p in sorted(root.glob('*.json'))}
    return json.loads(gzip.decompress(root.read_bytes()))

def choose(v,budget,rule):
    stage=rule if rule in ['short','proxy'] else 'end'
    ls=v['rows']
    cap=ls[0][stage][3]+.07500001
    opts=[]
    for j,r in enumerate(ls):
        acc,ce,_,loss,flip=r[stage]
        if rule=='common' and len(set(r['rate']))>1:continue
        if rule=='timed' and r['elapsed']>budget:continue
        if rule!='ce' and flip>.10000001:continue
        if rule!='flip' and loss>cap:continue
        opts.append((-acc,ce,j))
    j=min(opts)[2]
    assert j==v['choices'][rule]
    return j
def summary(v,rule='end'):
    j=v['choices'][rule]
    a,b,c,d,e=v['test'][str(j)]
    old=v['test']['0']
    dc=d-old[3]
    val=v['rows'][j]['end']
    return [a*100,c*100,dc,e*100,int(dc>.07500001 or e>.10000001),val[0]*100,
            v['seconds'],v['probe_seconds'],sum(r.get('shorttime',0)for r in v['rows']),b]
def avg(vs):
    return list(map(mean,zip(*vs)))
def side(z):return int(z>.500001)-int(z<-.500001)
def delta(vs,rule='end'):
    return [summary(o['scaled'],rule)[0]-summary(o['identity'],rule)[0]for o in vs]
def predictor(o,k):
    def score(m):
        v=o[m]
        return v['rows'][v['choices'][k]][k][0]*100
    return score('scaled')-score('identity')
def checked(data):
    for name,arms in data.items():
        task,seed,scope,drop=name.split('_')
        assert len(arms)==(2 if int(drop) else 9)
        mn=min(v['seconds']for v in arms.values())
        for key,v in arms.items():
            assert len(v['rows'])==[0,10,16,34][int(scope)]
            for k in ['proxy','short','end','timed','common','ce','flip']:
                choose(v,mn,k)
            assert v['test']['0']==arms['identity']['test']['0']
            assert v['flips']==0 or v['diff']<1e-3
        yield (task,int(scope),int(drop)),(int(seed),arms)
def report(data):
    entries=list(checked(data))
    assert len(entries)==78
    comparisons=Counter()
    print('test new%, old%, old CE delta, flip%, fraction violating either cap, dev new%, seconds, probe s, five-step s, test new CE')
    print('max |logit error|, calibration flips',max(v['diff']for d in data.values()for v in d.values()),sum(v['flips']for d in data.values()for v in d.values()))
    for task,layer in itertools.product(['pos','shift','turn'],range(1,4)):
        def samples(drop):return [o for _,o in sorted(y for key,y in entries if key==(task,layer,drop))]
        vs=samples(0)
        print('\n',task,layer,len(vs),'mean baseline new old',avg([[100*o['identity']['test']['0'][j]for j in [0,2]]for o in vs]))
        for m in sorted(vs[0]):
            print(m,*['%.3f'%z for z in avg([summary(o[m])for o in vs])])
        obs=delta(vs)
        print('delta per seed',*[round(z,3)for z in obs])
        print('leave-one-seed-out range',*[round(f(mean(obs[:i]+obs[i+1:])for i in range(len(obs))),3)for f in [min,max]])
        print('shared, extended, timed, CE, flip, dropout extended',*[round(mean(delta(vs,r)),3)for r in ['common','end','timed','ce','flip']],round(mean(delta(samples(1))),3))
        for k in ['proxy','short']:
            pr=[predictor(o,k)for o in vs]
            print(k,'predicted',*[round(z,3)for z in pr])
            for p,a in zip(pr,obs):
                comparisons[k,side(p),side(a)]+=1
            # Predict the arm then use its fully tuned checkpoint.
            scores=[summary(o['scaled' if side(p)>0 else 'identity'])[0]for o,p in zip(vs,pr)]
            # Choose both arm and rate after the probe, then finish those 30 steps.
            fixed=[summary(o['scaled' if side(p)>0 else 'identity'],k) for o,p in zip(vs,pr)]
            print(k,'arm-only, fixed, fixed cap failures',round(mean(scores),3),round(avg(fixed)[0],3),sum(z[4]for z in fixed))
    for k in ['proxy','short']:
        print(k,'rows predicted -, tie, +. columns observed -, tie, +')
        for i in [-1,0,1]:print([comparisons[k,i,j]for j in [-1,0,1]])
if __name__=='__main__':
    report(read(Path(sys.argv[1]) if len(sys.argv)>1 else here/'scores.json.gz'))

