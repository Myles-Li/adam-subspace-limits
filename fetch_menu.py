"""Download only the data required for the requested pair. Verify raw files."""
from pathlib import Path
from urllib.request import urlopen
import hashlib,sys
UD='https://raw.githubusercontent.com/UniversalDependencies/UD_'
pairs={'it-pt':('it_isdt','pt_bosque'),'nl-pl':('nl_alpino','pl_lfg'),
       'mn-us':('train-images-idx3-ubyte.gz','train-labels-idx1-ubyte.gz','usps.bz2')}
urls={code+'.conllu':UD+name+'/r2.16/'+code+'-ud-train.conllu' for code,name in
      zip(pairs['it-pt']+pairs['nl-pl'],['Italian-ISDT','Portuguese-Bosque','Dutch-Alpino','Polish-LFG'])}
urls.update({name:'https://ossci-datasets.s3.amazonaws.com/mnist/'+name for name in pairs['mn-us'][:2]})
urls['usps.bz2']='https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass/usps.bz2'
pins={'it_isdt.conllu': '54794fa11011a7929024a01e2b1a3d77717eac457132b587069766c3de38a83b',
      'nl_alpino.conllu': 'a3c88336fd735d67ce53eafd6e61450a40fc6cf4eee02c60df8acd75c7b26067',
      'pl_lfg.conllu': 'ac2ca65589af5789d2f18255fd80bb5cd07a7b278179e62165f1cf65bfc9acc2',
      'pt_bosque.conllu': 'b56d7124af821e2968302c38298904ec67af342304a33ae8a9dc4fa57df89648',
      'train-images-idx3-ubyte.gz': '440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609',
      'train-labels-idx1-ubyte.gz': '3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c',
      'usps.bz2': '3771e9dd6ba685185f89867b6e249233dd74652389f263963b3b741e994b034f'}
def files(folder,task,download=False):
    for code in pairs[task]:
        name=code if code in urls else code+'.conllu'
        p=folder/name
        if download and not p.exists():
            folder.mkdir(parents=True,exist_ok=True)
            with urlopen(urls[name],timeout=90) as f:buf=f.read()
            assert hashlib.sha256(buf).hexdigest()==pins[name]
            p.write_bytes(buf)
        sha=hashlib.sha256(p.read_bytes()).hexdigest()
        print(name,p.stat().st_size,sha,flush=True)
        assert sha==pins[name],p
if __name__=='__main__':
    for task in sys.argv[2:] or pairs:
        files(Path(sys.argv[1]),task,True)
