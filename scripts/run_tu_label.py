"""TU class retrieval. Run from project root with PYTHONHASHSEED=0."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[var] = '1'
import sys, random, json, zipfile, hashlib, traceback, platform, subprocess, csv, gc
from pathlib import Path
from time import perf_counter_ns, sleep
from dataclasses import replace
from itertools import product
from math import comb
from contextlib import contextmanager
from functools import lru_cache
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy import sparse
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits, threadpool_info
import torch
from torch import nn
from gensim.models.doc2vec import Doc2Vec, TaggedDocument
from src.preprocessing import Graph, undirected_adjacency, node_degrees
from src.methods.wl import wl_counts
from src.methods.igk import IGK
from src.methods.igk_neighsum import IGKNeighSum
from src.methods.igin import IGIN, without_self_loops, neighborhood_input
from src.methods.wdk import WDK, WDKConcat
from src.methods.mwdk import MWDK
from src.aggregation import batch_graphs
from src.isolation_kernel import IsolationKernel

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
limits = threadpool_limits(limits=1)
DATA = ['Letter-low','Letter-med','Letter-high','COIL-RAG','COLORS-3','MUTAG','PTC_MR','IMDB-BINARY','IMDB-MULTI']
METHODS = ['WL Subtree','Graph2Vec','GCN','WDK','WDK-Concat','mWDK','mWDK-Concat','IGK','IGK-Sum',
           'IGK-NeighSum-Mean','IGK-NeighSum-Sum','mIGK-NeighSum-Sum']
ROOT = Path('results-tu-label')
SMOKE = 'smoke' in sys.argv
OUT = ROOT / ('smoke' if SMOKE else 'full')
H = [1,2,3,4]
def grid(m):
    if m == METHODS[0]: return [dict(h=h) for h in H]
    if m == 'Graph2Vec': return [dict(h=h,dim=d) for h,d in product(H,[64,128,256])]
    if m == 'GCN': return [dict(h=h,dim=d,lr=r) for h,d,r in product([2,3,4],[64,128],[.001,.01])]
    return [dict(psi=p,h=h,t=100) for p,h in product([8,16,32,64,128],H)]

def save(file,x):
    file.parent.mkdir(exist_ok=True,parents=True)
    tmp = file.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,default=lambda v:v.tolist()),encoding='utf8')
    for attempt in range(10):
        try:
            tmp.replace(file)
            break
        except PermissionError:
            if attempt == 9:
                raise
            sleep(.1 * (attempt + 1))

def read(file):
    return json.loads(file.read_text(encoding='utf8'))

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

@lru_cache(maxsize=1)
def load(name):
    file = Path('data/tu-label')/(name+'.zip')
    with zipfile.ZipFile(file) as z:
        def get(key,dt=int,nd=1):
            path = next((n for n in z.namelist() if n.endswith(name+'_'+key+'.txt')),None)
            if path:
                with z.open(path) as f:
                    return np.loadtxt(f,dtype=dt,delimiter=',',ndmin=nd)
        y = get('graph_labels')
        ids = get('graph_indicator')-1
        edges = get('A').T-1
        x = get('node_attributes',float,2)
        labels = get('node_labels')
        if name=='COLORS-3':
            y=get('graph_attributes')
            assert x.shape[1]==5 and np.array_equal(np.unique(y),np.arange(11))
            assert np.array_equal(np.bincount(ids,weights=x[:,0]),y)
            x=x[:,1:].copy()  # omit ground-truth attention, retain four color bits
    sizes = np.bincount(ids)
    assert y.ndim==1 and len(y)==len(sizes) and sizes.min()>0 and np.all(np.diff(ids)>=0)
    assert edges.min()>=0 and edges.max()<len(ids) and np.all(ids[edges[0]]==ids[edges[1]])
    if x is not None: assert len(x)==len(ids) and np.isfinite(x).all()
    if labels is not None: assert labels.shape==ids.shape
    a = without_self_loops(undirected_adjacency(edges,len(ids)))
    mode = 'continuous' if x is not None else 'categorical' if labels is not None else 'degree'
    stats = dict(dataset=name,target='graph_attributes' if name=='COLORS-3' else 'graph_labels',
                 omitted='attention' if name=='COLORS-3' else '',graphs=len(y),avg_nodes=float(sizes.mean()),classes=len(np.unique(y)),
                 graph_labels=np.unique(y).tolist(),node_attr_dim=0 if x is None else x.shape[1],
                 node_classes=0 if labels is None else len(np.unique(labels)),
                 node_labels=[] if labels is None else np.unique(labels).tolist(),mode=mode,
                 edges=a.nnz//2,sha256=hashlib.sha256(file.read_bytes()).hexdigest())
    graphs=[]
    for i,b in enumerate(np.cumsum(sizes)):
        lo=b-sizes[i]
        adj=sparse.csr_matrix((a.data[a.indptr[lo]:a.indptr[b]],a.indices[a.indptr[lo]:a.indptr[b]]-lo,
                               a.indptr[lo:b+1]-a.indptr[lo]),shape=(sizes[i],sizes[i]))
        graphs.append(Graph(i,adj,None if x is None else x[lo:b],None if labels is None else labels[lo:b]))
    return graphs,y,stats

def split(y,seed):
    db,test=train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=seed)
    train,val=train_test_split(db,test_size=.2,stratify=y[db],random_state=seed)
    rng=np.random.default_rng(seed)
    parts=dict(train=rng.permutation(np.sort(train)),val=val,test=test,db=rng.permutation(np.sort(db)))
    assert sorted([*train,*val,*test])==list(range(len(y))) and set(db)==set(train)|set(val)
    return parts

class Preprocess:
    def __init__(self,fit,stats,seed):
        self.mode=stats['mode']
        if self.mode=='continuous':
            self.km=KMeans(n_clusters=32,n_init=10,random_state=seed).fit(np.vstack([g.features for g in fit]))
        else:
            keys=stats['node_labels'] if self.mode=='categorical' else np.unique(np.concatenate([node_degrees(g.adjacency) for g in fit]))
            self.vocab={k:i for i,k in enumerate(keys)}
            self.eye=np.eye(len(keys)+int(self.mode=='degree'))
        self.numeric=[self.apply(g,False) for g in fit]
        self.symbolic=[self.apply(g,True) for g in fit]
    def apply(self,g,symbolic):
        if self.mode=='continuous':
            return replace(g,node_labels=self.km.predict(g.features)) if symbolic else g
        labels=g.node_labels if self.mode=='categorical' else node_degrees(g.adjacency)
        if symbolic: return replace(g,node_labels=labels)
        return replace(g,features=self.eye[[self.vocab.get(k,len(self.vocab)) for k in labels]])

def words(g,h):
    return [str(t) for t in wl_counts(g,h).elements()]

class Documents:
    def __init__(self,graphs,c,seed):
        self.h,self.seed=c['h'],seed
        docs=[TaggedDocument(words(g,self.h),[i]) for i,g in enumerate(graphs)]
        self.net=Doc2Vec(docs,dm=0,vector_size=c['dim'],min_count=1,workers=1,epochs=100,seed=seed)
    def encode(self,graphs):
        out=[]
        for g in graphs:
            self.net.random.seed((self.seed*1000003+int(g.id))%2**32)
            out.append(self.net.infer_vector(words(g,self.h),epochs=100))
        return np.asarray(out,dtype=float)

def tensors(g):
    a=g.adjacency.toarray()+np.eye(g.adjacency.shape[0])
    d=a.sum(1)**-.5
    return torch.Tensor(g.features),torch.Tensor(d[:,None]*a*d)

class GCN(nn.Module):
    def __init__(self,graphs,targets,c):
        super().__init__()
        k=c['dim']
        self.layers=nn.ModuleList([nn.Linear(graphs[0].features.shape[1] if i==0 else k,k) for i in range(c['h'])])
        classes,y=np.unique(targets,return_inverse=True)
        self.head=nn.Linear(k,len(classes))
        opt=torch.optim.Adam(self.parameters(),lr=c['lr'])
        x,a,n=self.pack(graphs)
        y=torch.LongTensor(y)
        for _ in range(300):
            for ids in torch.randperm(len(y)).split(32):
                length=int(n[ids].max())
                v=self(x[ids,:length],a[ids,:length,:length],n[ids])
                loss=nn.functional.cross_entropy(self.head(v),y[ids])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        self.eval()
    def pack(self,graphs):
        xs,adjs=zip(*(tensors(g) for g in graphs))
        n=torch.LongTensor(list(map(len,xs)))
        a=torch.zeros(len(xs),int(n.max()),int(n.max()))
        for i,b in enumerate(adjs): a[i,:len(b),:len(b)]=b
        return nn.utils.rnn.pad_sequence(xs,batch_first=True),a,n
    def forward(self,x,a,n):
        for layer in self.layers: x=layer(torch.bmm(a,x)).relu()
        mask=torch.arange(x.size(1))[None,:]<n[:,None]
        return (x*mask.unsqueeze(-1)).sum(1)/n[:,None]
    @torch.no_grad()
    def encode(self,graphs):
        return np.vstack([self(*self.pack(graphs[i:i+32])).numpy() for i in range(0,len(graphs),32)]).astype(float)

def chunks(graphs,limit=3000):
    start=count=0
    for i,g in enumerate(graphs):
        if count>=limit:
            yield graphs[start:i]
            start,count=i,0
        count+=len(g.features)
    yield graphs[start:]

def fit_large(net,graphs):
    # Fetch exactly the rows sampled by the original Voronoi kernel, in graph batches.
    gin=isinstance(net,IGIN)
    net.kernels=[]
    x=np.vstack([g.features for g in graphs])
    net.kernels.append(IsolationKernel('voronoi',net.t,net.psi,net.seed).fit(x))
    for layer in range(1,net.h+int(gin)):
        kernel=IsolationKernel('voronoi',net.t,net.psi,net.seed+layer).fit(x[:,:1])
        rows,inv=np.unique(np.concatenate(kernel.sample_indices),return_inverse=True)
        selected=[]
        offset=0
        for batch in chunks(graphs):
            if gin: features,op,_,_=batch_graphs(batch,without_self_loops)
            else: features,op,_,_=batch_graphs(batch)
            length=len(features)
            idx=rows[(rows>=offset)&(rows<offset+length)]-offset
            offset+=length
            if not len(idx): continue
            for prev in net.kernels:
                z=prev.transform(features)
                features=neighborhood_input(z,op) if gin else op@z
            selected.append(features[idx])
        centers=sparse.vstack(selected,format='csr')
        centers.sort_indices()
        kernel.input_width=centers.shape[1]
        kernel.partitions=[]
        for ids in inv.reshape(net.t,net.psi):
            part=centers[ids]
            kernel.partitions.append((part,np.asarray(part.multiply(part).sum(axis=1)).ravel()))
        net.kernels.append(kernel)
    return net

def kernel_model(m,c,seed,graphs):
    args=(100,c['psi'],c['h'],seed)
    pool='sum' if m.endswith('-Sum') else 'mean'
    if m==METHODS[-1]: net=IGIN(*args)
    elif 'NeighSum' in m: net=IGKNeighSum(*args,pooling=pool)
    elif m.startswith('IGK'): net=IGK(*args,pooling=pool)
    elif m.startswith('mWDK'): net=MWDK(*args,concatenate=m.endswith('Concat'))
    elif m=='WDK': net=WDK(*args)
    else:
        net=WDKConcat(*args)
        net.include_input_layer=True
    if (isinstance(net,(IGIN,MWDK)) and sum(len(g.features) for g in graphs)>50000):
        return fit_large(net,graphs)
    return net.fit(graphs)

def dense_encode(net,graphs):
    def batch(gs):
        if isinstance(net,IGKNeighSum): return net.transform_blocks(gs)
        return net.transform(gs)
    if len(graphs)==1: return batch(graphs)
    out=None
    start=0
    for gs in chunks(graphs):
        arr=batch(gs)
        if out is None: out=np.empty((len(graphs),*arr.shape[1:]))
        out[start:start+len(gs)]=arr
        start+=len(gs)
    return out

class WLIndex:
    # A new token has a unique hash coordinate, zero in every cached database row.
    def __init__(self,graphs,h):
        self.h=h
        self.postings={}
        norms=[]
        for i,g in enumerate(graphs):
            counts=wl_counts(g,h)
            norms.append(sum(v*v for v in counts.values()))
            for t,v in counts.items(): self.postings.setdefault(t,[]).append((i,v))
        self.norms=np.asarray(norms)
        self.postings={t:np.asarray(items).T for t,items in self.postings.items()}
    def rank(self,g):
        counts=wl_counts(g,self.h)
        d=self.norms+sum(v*v for v in counts.values())
        for t,v in counts.items():
            if t in self.postings:
                ids,freq=self.postings[t]
                d[ids]-=2*v*freq
        return np.argsort(np.sqrt(d),kind='stable'),counts.keys()

def distance(q,db):
    # Exact exhaustive Euclidean ranking. Use blocked products for large validation batches.
    if len(q)==1 or len(db)*q.shape[1]<10000000:
        return cdist(q,db,'sqeuclidean')
    d=np.einsum('ij,ij->i',q,q)[:,None]+np.einsum('ij,ij->i',db,db)
    d-=2*(q@db.T)
    return np.maximum(0,d)

def rank(q,db,h):
    if db.ndim==3:
        d=sum(comb(h+1,j+1)*distance(q[:,j],db[:,j]) for j in range(h+1))
    else: d=distance(q,db)
    if not np.isfinite(d).all(): raise ValueError('nonfinite distance')
    return np.argsort(np.sqrt(d),axis=1,kind='stable')

def ap(order,labels,target):
    hit=labels[order]==target
    positions=np.flatnonzero(hit)+1
    return float(np.mean(np.arange(1,len(positions)+1)/positions)) if len(positions) else 0.

@contextmanager
def timing_lock():
    with (OUT/'timing.lock').open('a+b') as f:
        if os.name != 'nt':
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
            return
        import msvcrt
        while True:
            try:
                msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
                break
            except OSError: sleep(.25)
        try: yield
        finally: msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)

def evaluate(m,c,prep,queries,labels,targets,seed,test):
    seed_all(seed)
    symbolic=m in METHODS[:2]
    graphs=prep.symbolic if symbolic else prep.numeric
    ik=None
    wl=m==METHODS[0]
    h=c['h']
    if wl:
        index=WLIndex(graphs,h)
        tokens=set(index.postings)
    else:
        if m=='Graph2Vec': encode=Documents(graphs,c,seed).encode
        elif m=='GCN': encode=GCN(graphs,labels,c).encode
        else:
            net=kernel_model(m,c,seed,graphs)
            ik=net.kernels[0].kind
            encode=lambda gs: dense_encode(net,gs)
        db=encode(graphs)
        dim=db.shape[-1]*((2**(h+1)-1) if db.ndim==3 else 1)
    def single(g):
        x=prep.apply(g,symbolic)
        if wl: return index.rank(x)
        return rank(encode([x]),db,h)[0],()
    scores=[]
    times=[]
    if test or wl:
        from contextlib import nullcontext
        with (timing_lock() if test else nullcontext()):
            if test:
                for g in queries[:3]: single(g)
            for g,y in zip(queries,targets):
                start=perf_counter_ns()
                order,keys=single(g)
                elapsed=perf_counter_ns()-start
                if test: times.append(elapsed)
                if wl: tokens.update(keys)
                scores.append(ap(order,labels,y))
    else:
        for i in range(0,len(queries),128):
            values=encode([prep.apply(g,symbolic) for g in queries[i:i+128]])
            orders=rank(values,db,h)
            scores.extend(ap(o,labels,y) for o,y in zip(orders,targets[i:i+128]))
    assert len(scores)==len(queries)
    result=dict(params=c,ik=ik,dim=len(tokens) if wl else dim,mAP=float(np.mean(scores)))
    if test: result.update(ms=float(np.mean(times)/1e6),query_ns=times)
    return result

def audit():
    ROOT.mkdir(exist_ok=True)
    stats=[]
    for name in DATA:
        try:
            _,y,row=load(name)
            stats.append(row)
            print(row,flush=True)
            for seed in range(10):
                parts=split(y,seed)
                save(ROOT/'splits'/name/f'{seed}.json',parts)
        except Exception:
            traceback.print_exc()
    save(ROOT/'datasets.json',stats)
    with (ROOT/'datasets.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=stats[0].keys())
        writer.writeheader()
        writer.writerows(stats)
    assert len(stats)==9

PRIORITY=[m for m in METHODS if 'IGK' in m]
OTHER=[m for m in METHODS if m not in PRIORITY]
PHASES={'igk':PRIORITY,'others':OTHER,'colors':PRIORITY+OTHER}

def run(name,seed,methods=METHODS):
    seed_all(seed)
    graphs,y,stats=load(name)
    parts={k:np.array(v) for k,v in read(ROOT/'splits'/name/f'{seed}.json').items()}
    assert all(np.array_equal(parts[k],v) for k,v in split(y,seed).items())
    folder=OUT/name/str(seed)
    folder.mkdir(exist_ok=True,parents=True)
    if SMOKE:
        # Stratified miniature, with all classes, only for pipeline checks.
        def head(ids,n):
            return np.concatenate([ids[y[ids]==v][:n] for v in np.unique(y)])
        parts={k:head(parts[k],max(3,32//stats['classes']) if k=='train' else 1) for k in ('train','val','test')}
        parts['db']=np.r_[parts['train'],parts['val']]
        save(folder/'split.json',parts)
    def subset(ids): return [graphs[i] for i in ids]
    prepared={}
    for key,q in [('train','val'),('db','test')]:
        missing=parts[q][~np.isin(y[parts[q]],y[parts[key]])]
        save(folder/(q+'-missing.json'),missing)
        if len(missing): print('No relevant item; AP=0',q,missing,flush=True)
    for m in methods:
        path=folder/(m+'.json')
        state=read(path) if path.exists() else dict(dataset=name,seed=seed,method=m,trials={})
        if 'test' in state: continue
        choices=grid(m)
        if SMOKE: choices=[choices[0],choices[1]]
        for j,c in enumerate(choices+[None]):
            final=c is None
            if not final and str(j) in state['trials']: continue
            if final:
                if len(state['trials'])!=len(choices): break
                winner=min(range(len(choices)),key=lambda i:(-state['trials'][str(i)]['mAP'],state['trials'][str(i)]['dim'],i))
                c=choices[winner]
                state['winner']=state['trials'][str(winner)]
                save(path,state)
            key,q=('db','test') if final else ('train','val')
            print(name,seed,m,q,c,flush=True)
            try:
                if key not in prepared:
                    prepared[key]=Preprocess(subset(parts[key]),stats,seed)
                prep=prepared[key]
                result=evaluate(m,c,prep,subset(parts[q]),y[parts[key]],y[parts[q]],seed,final)
                if final: state['test']=result
                else: state['trials'][str(j)]=result
                save(path,state)
                print('mAP',result['mAP'],'ms',result.get('ms'),flush=True)
            except Exception:
                err=traceback.format_exc()
                print(err,flush=True)
                with (folder/'failures.jsonl').open('a',encoding='utf8') as f:
                    f.write(json.dumps(dict(method=m,phase=q,params=c,error=err))+'\n')
                if SMOKE: raise
        gc.collect()
    if not all((folder/(m+'.json')).exists() and 'test' in read(folder/(m+'.json')) for m in methods):
        raise RuntimeError(f'Incomplete {name} seed {seed}')

def checks():
    assert np.isclose(ap(np.array([0,1,2]),np.array([3,0,3]),3),5/6)
    assert rank(np.zeros((1,2)),np.ones((4,2)),1).tolist()==[[0,1,2,3]]
    gs,_,stats=load('MUTAG')
    gs=Preprocess(gs[:12],stats,0).numeric
    a=IGK(100,8,2,0,kind='voronoi').fit(gs)
    b=kernel_model('WDK-Concat',dict(psi=8,h=2),0,gs)
    assert np.array_equal(a.transform(gs),b.transform(gs))
    for cls in (IGIN,MWDK):
        a=cls(100,8,3,0).fit(gs)
        b=fit_large(cls(100,8,3,0),gs)
        assert np.array_equal(a.transform(gs),b.transform(gs))
    net=IGKNeighSum(100,8,3,0,pooling='sum').fit(gs)
    z=net.transform_blocks(gs)
    assert np.array_equal(rank(z[:2],z,3),rank(net.transform(gs[:2]),net.transform(gs),3))
    print('AP, ties, kernel equivalence and compact encoding passed',flush=True)

def report():
    results={}
    for file in OUT.glob('*/*/*.json'):
        row=read(file)
        if isinstance(row,dict) and 'test' in row:
            results.setdefault((row['method'],row['dataset']),[]).append(row['test'])
    lines=[]
    for key,title,digits in [('mAP','mAP (↑)',4),('ms','Average Query Time (ms, ↓)',3)]:
        lines.extend(['## '+title,'','| Method | '+' | '.join(DATA)+' | Mean |','|:--|'+'--:|'*10])
        cols=[{} for _ in range(10)]
        for m in METHODS:
            vals=[]
            for j,n in enumerate(DATA):
                runs=results.get((m,n),[])
                if len(runs)!=10: continue
                arr=[r[key] for r in runs]
                vals.append(np.mean(arr))
                cols[j][m]=(vals[-1],f'{vals[-1]:.{digits}f} ± {np.std(arr,ddof=1):.{digits}f}')
            if len(vals)==9: cols[-1][m]=(np.mean(vals),f'{np.mean(vals):.{digits}f}')
        def cell(col,m):
            if m not in col: return ''
            x,s=col[m]
            pos=sorted(set(a for a,b in col.values()),reverse=key=='mAP').index(x)
            return '**'+s+'**' if pos==0 else '<u>'+s+'</u>' if pos==1 else s
        for m in METHODS:
            lines.append('| '+('GCN (supervised)' if m=='GCN' else m)+' | '+' | '.join(cell(col,m) for col in cols)+' |')
        lines.append('')
    (OUT/'summary.md').write_text('\n'.join(lines),encoding='utf8')
    return sum(map(len,results.values()))

def main():
    from concurrent.futures import ThreadPoolExecutor,as_completed
    OUT.mkdir(parents=True,exist_ok=True)
    assert os.environ.get('PYTHONHASHSEED')=='0'
    audit()
    checks()
    for n in ['Letter-low','MUTAG','IMDB-BINARY']:
        for m in METHODS:
            row=read(ROOT/'smoke'/n/'0'/(m+'.json'))
            assert len(row['trials'])==2 and row['winner']['mAP']==max(t['mAP'] for t in row['trials'].values())
            assert 0<=row['test']['mAP']<=1 and row['test']['ms']>0
    save(OUT/'environment.json',dict(host=platform.node(),platform=platform.platform(),cpu=platform.processor(),
        python=sys.version,executable=sys.executable,threads=threadpool_info(),torch_threads=torch.get_num_threads(),
        packages=json.loads(subprocess.check_output([sys.executable,'-m','pip','list','--format=json'],text=True)),
        source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),grid={m:grid(m) for m in METHODS}))
    def job(name,seed,phase):
        path=OUT/name/str(seed)
        path.mkdir(parents=True,exist_ok=True)
        if all((path/(m+'.json')).exists() and 'test' in read(path/(m+'.json')) for m in PHASES[phase]): return 0
        with (path/'run.log').open('a',encoding='utf8') as log:
            rc=subprocess.call([sys.executable,'-u',__file__,'worker',name,str(seed),phase],stdout=log,stderr=subprocess.STDOUT)
        save(path/(phase+'-exit.json'),dict(code=rc))
        return rc
    report()
    failures=[]
    first=['MUTAG','PTC_MR','Letter-low','IMDB-BINARY','Letter-med','Letter-high','IMDB-MULTI','COIL-RAG']
    workers = int(os.environ.get('TU_WORKERS', '4'))
    color_workers = int(os.environ.get('TU_COLOR_WORKERS', '2'))
    if workers < 1 or color_workers < 1:
        raise ValueError('TU_WORKERS and TU_COLOR_WORKERS must be positive')
    for phase,names,workers in [('igk',first,workers),('others',first,workers),('colors',['COLORS-3'],color_workers)]:
        print('Starting phase',phase,names,PHASES[phase],flush=True)
        with ThreadPoolExecutor(workers) as pool:
            jobs={pool.submit(job,n,s,phase):(phase,n,s) for n,s in product(names,range(10))}
            for future in as_completed(jobs):
                rc=future.result()
                if rc: failures.append(jobs[future])
                print(jobs[future],rc,'completed tests',report(),flush=True)
    save(OUT/'failed-jobs.json',failures)
    if failures or report()!=1080: raise RuntimeError('Incomplete jobs: '+str(failures))

if __name__=='__main__':
    if sys.argv[1]=='worker': run(sys.argv[2],int(sys.argv[3]),PHASES[sys.argv[4]] if len(sys.argv)>4 else METHODS)
    elif sys.argv[1]=='full': main()
    elif sys.argv[1]=='report': print(report())
    elif SMOKE:
        checks()
        for name in ['Letter-low','MUTAG','IMDB-BINARY']: run(name,0)
    else: audit()
