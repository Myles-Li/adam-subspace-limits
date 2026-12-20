"""Aggregate the exploratory wider product. Verify shared validation traces."""
from report import read,here,choose,summary,avg,delta,mean,Path,sys
def compare(primary,wide):
    assert len(wide)==26
    differences=[]
    for name,arms in sorted(wide.items()):
        assert len(arms)==4
        for method,v in arms.items():
            a=primary[name][method]
            assert len(v['rows'])==[0,0,30,106][int(name.split('_')[2])]
            for i,r in enumerate(a['rows']):
                rr=v['rows'][i]
                assert r['rate']==rr['rate']
                differences.extend(abs(x-y)for k in ('proxy','short','end')for x,y in zip(r[k],rr[k]))
            for rule in ['end','common','ce','flip','timed','short','proxy']:
                choose(v,min(o['seconds']for o in arms.values()),rule)
    print('max difference in repeated validation metrics',max(differences))
    for task in ['pos','shift','turn']:
        for scope in (2,3):
            vs=[v for n,v in sorted(wide.items()) if n.startswith(task) and n.split('_')[2]==str(scope)]
            print(task,scope,'per seed', [round(x,3)for x in delta(vs)])
            for m in ['identity','scaled','project','replay']:
                print(m,' '.join('%.3f'%x for x in avg([summary(v[m])for v in vs])), 'timed %.3f'%mean(summary(v[m],'timed')[0]for v in vs))
                if task=='pos': print([v[m]['rows'][v[m]['choices']['end']]['rate'] for v in vs])
if __name__=='__main__':
    compare(*map(read,map(Path,sys.argv[1:] or [here/'scores.json.gz',here/'wide.json.gz'])))
