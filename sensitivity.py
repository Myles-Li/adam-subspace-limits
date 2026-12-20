"""Secondary comparisons. All menus here were considered after the original locked run."""
import itertools
from collections import Counter
from statistics import mean
from report import *

def table(root):
 data=read(root)
 def results(task,scope):
    return [d for n,d in sorted(data.items())if n.startswith(task+'_') and n.endswith('_%s_0'%scope)]
 for task,scope in itertools.product(['pos','shift','turn'],range(1,4)):
    cells=results(task,scope)
    anchors=[]
    for o in cells:
        for method in ('identity','scaled'):
            a=o[method]
            anchors.append(sum(r['end'][4]<=.10000001 and r['end'][3]<=.07500001+a['rows'][0]['end'][3] for r in a['rows'])-1)
    print(task,scope,'number feasible I,S',anchors)
    print('pre/post rank',[(round(predictor(o,'proxy'),2),round(predictor(o,'short'),2),round(d,2))for o,d in zip(cells,delta(cells))])
 allcases=[d for k,d in data.items()if k.endswith('_0')]
 for method in ['proxy','short','end','identity','scaled']:
    obs=[]
    for d in allcases:
        m=method if method in ['identity','scaled']else 'scaled' if side(predictor(d,method))==1 else 'identity'
        obs.append(summary(d[m]))
    print(method,'choose arm then tune. mean accuracy, violations',avg(obs)[0],sum(x[4]for x in obs))
 print('non-independent cases',len(allcases))
 for method in ['identity','scaled','project','replay']:
    print(method,'all scopes elapsed, probe elapsed, 5-step incremental',*[round(sum(summary(d[method])[j] for d in allcases),2)for j in [6,7,8]])
 # Highest accuracy reached by each finite menu on validation, subject to BOTH constraints.
 for task in ['pos','shift','turn']:
    for rule in ['end','timed']:
        print(task,rule,'all layers by I,S,P,R',
              [round(mean(summary(d[m],rule)[0]for d in results(task,3)),2)for m in ('identity','scaled','project','replay')])
if __name__=='__main__':
 table(here/'scores.json.gz')

