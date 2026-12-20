"""Post hoc. Expand the learning-rate product symmetrically across arms."""
import bench as b
import itertools
from types import SimpleNamespace
from pathlib import Path
import sys
regular=b.rates
def wider(scope):
    menu=regular(scope)
    rates=[.00005,.00032,.002,.0125,.08]
    for r in itertools.product(*([rates,rates,rates[:-1]][:scope])):
        if r not in menu:menu.append(r)
    return menu
b.rates=wider
if __name__=='__main__':
    task=sys.argv[1]
    args=SimpleNamespace(menus=["identity","scaled","project","replay"],device=sys.argv[2],folder=Path(sys.argv[3]),out=Path(sys.argv[4]))
    args.out.mkdir(exist_ok=True,parents=True)
    ds=b.data(task,args.folder,args.device)
    for seed in ([41,53,67] if task=='pos' else [41,53,67,79,97]):
        b.t.manual_seed(seed)
        base=b.init(b.Model(task=='pos').to(args.device),ds[0],args.device)
        for scope in (2,3):
            b.run(args,task,ds,seed,scope,False,base)

