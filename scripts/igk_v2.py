import os,sys,time,shutil,subprocess,traceback
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import tu11 as t
import src.methods.igin as gin
from src.aggregation import batch_graphs
from scipy import sparse
import numpy as np
b=t.base
root=Path('results-igk-v2')
methods=b.METHODS[7:]
assert len(methods)==5
def add(x,a):
    return x+a@x
gin.neighborhood_input=b.neighborhood_input=add
class Direct(b.IGK):
    def transform(self,graphs):
        x,a,p,sizes=batch_graphs(graphs,gin.without_self_loops)
        x=self.kernels[0].transform(x)
        layers=[p@x]
        for _ in range(self.h):
            x=add(x,a)
            layers.append(p@x)
        z=sparse.hstack(layers,format='csr').toarray()
        return z/sizes[:,None] if self.pooling=='mean' else z
def model(m,c,seed,graphs):
    args=(100,c['psi'],c['h'],seed)
    if m==methods[-1]:
        net=gin.IGIN(*args)
        if sum(len(g.features) for g in graphs)>50000:
            return b.fit_large(net,graphs)
    else:
        cls=Direct if 'NeighSum' in m else b.IGK
        net=cls(*args,kind='voronoi',pooling='sum' if m.endswith('-Sum') else 'mean')
    return net.fit(graphs)
b.kernel_model=model
t.ROOT=root
t.METHODS=methods
configs=[(n,s) for n in t.ORDER for s in range(10)]
def runjob(n,s):
    with (root/'logs'/f'{n}-{s}.log').open('a') as f:
        return subprocess.call([sys.executable,'-u',__file__,n,str(s)],stdout=f,stderr=f)
def main():
    if len(sys.argv)>1:
        t.worker(sys.argv[1],int(sys.argv[2]),methods,'cpu')
        return
    if not (root/'splits').exists(): shutil.copytree('results-tu11/splits',root/'splits')
    gs,y,st=b.load('MUTAG')
    gs=t.Prep(gs[:20],st,0).numeric
    x,a,p,s=batch_graphs(gs,gin.without_self_loops)
    for m in methods:
        net=model(m,dict(psi=8,h=2),0,gs)
        assert all(k.kind=='voronoi' for k in net.kernels)
        z=b.dense_encode(net,gs)
        assert z.shape==(20,2400) and np.isfinite(z).all()
        if isinstance(net,Direct):
            h=net.kernels[0].transform(x)
            v=h+a@h
            ref=np.hstack([(p@q).toarray() for q in [h,v,v+a@v]])
            np.testing.assert_allclose(z,ref if m.endswith('-Sum') else ref/s[:,None])
    t.save(root/'config.json',dict(methods=methods,ik='voronoi',update='H+A@H for NeighSum',grid=b.grid(methods[0]),order=t.ORDER))
    print('checks passed',methods)
    failed=[]
    for group,k in [(configs[:70],24),(configs[70:80],10),(configs[80:90],10),(configs[90:100],6),(configs[100:],4)]:
        with ThreadPoolExecutor(k) as pool:
            jobs={pool.submit(runjob,*j):j for j in group}
            while jobs:
                for j in list(jobs):
                    if j.done():
                        if j.result(): failed.append(jobs[j])
                        del jobs[j]
                rows=t.report()
                print(time.strftime('%F %T'),len(rows),failed,group[0][0])
                t.save(root/'progress.json',dict(completed=len(rows),total=550,failed=failed,active=[v for j,v in jobs.items() if j.running()],time=time.time()))
                if jobs: time.sleep(30)
if __name__=='__main__': main()
