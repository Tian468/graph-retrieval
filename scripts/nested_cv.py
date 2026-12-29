'''One stratified nested CV run. All indices refer to original TU graph IDs.'''
import os, sys, json, time, csv, hashlib, fcntl, traceback, statistics, subprocess
from pathlib import Path
from contextlib import contextmanager
from dataclasses import replace
from copy import deepcopy
from itertools import product
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import tu11 as t
from tu11 import base as b, torch, nn, np
from sklearn.model_selection import StratifiedKFold
from scipy import sparse
from src.aggregation import batch_graphs, propagation_matrix
from src.methods.igin import without_self_loops
from src.isolation_kernel import IsolationKernel

ROOT=Path('results-nested-cv')
SMOKE='--smoke' in sys.argv
if SMOKE:
    ROOT=ROOT/'smoke'
b.OUT=ROOT
IGK={
 'IGK':('mean','mean',False),
 'IGK-mean-sum':('mean','sum',False),
 'IGK-sum-mean':('sum','mean',False),
 'IGK-sum-sum':('sum','sum',False),
 'mIGK-sum-sum':('sum','sum',True)}
WDK={'WDK':b.WDK,'WDK-Concat':b.WDKConcat,'mWDK':b.MWDK,'mWDK-Concat':b.MWDK}
SYMBOL=['WL Subtree','Graph2Vec']
NEURAL={a+'-'+z:(a,z) for a,z in product(['GCN','GAT','GIN'],['SimGRACE','Triplet'])}
METHODS=[*IGK,*WDK,*SYMBOL,*NEURAL,'GCN']
DATA=t.ORDER
assert len(METHODS)==len(set(METHODS))==18 and len(IGK)==5
save,read=b.save,b.read
def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,default=lambda a:a.tolist()).encode()).hexdigest()

def grid(n,m):
    if m in NEURAL:
        return [dict(epoch=e) for e in ([5,10] if SMOKE else range(5,101,5))]
    if m in SYMBOL:
        ks=([8,16] if SMOKE else [8,16,32,64,128]) if n in t.GROUPS['continuous'] else [None]
        hs=[1] if SMOKE else range(1,5)
        dims=([64] if SMOKE else [64,128,256]) if m=='Graph2Vec' else [None]
        return [{k:v for k,v in zip(('K','h','dim'),p) if v is not None} for p in product(ks,hs,dims)]
    if m=='GCN':
        return [dict(h=h,dim=d,lr=r) for h,d,r in product([2,3,4],[64,128],[.001,.01])][:1 if SMOKE else None]
    return [dict(psi=p,h=h,t=100) for p,h in product([8,16,32,64,128],range(1,5))][:1 if SMOKE else None]

def config():
    files=[Path(__file__),Path(t.__file__),Path(b.__file__),*sorted(Path('src').rglob('*.py'))]
    return dict(smoke=SMOKE,torch=torch.__version__,python=sys.version,source={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        igk=IGK,ik='voronoi',groups=t.GROUPS,outer=42,inner='43+outer',model_sampling_preprocessing='1000+10*outer+inner (5 for final)',
        init=10,gnn=dict(optimizer='Adam',lr=.001,batch=128,layers=3,width=128,margin=1,eta=.1,temperature=.2),
        ce_epochs=2 if SMOKE else 300,grids={n:{m:grid(n,m) for m in METHODS} for n in DATA})

def split_path(n,o):
    return ROOT/'splits'/n/f'{o}.json'

def prepare():
    cfg=config()
    for name in ['config','splits','validation','test','summary','logs','progress','cache','checkpoints']:
        (ROOT/name).mkdir(parents=True,exist_ok=True)
    metadata={}
    for n in DATA:
        gs,y,stats=b.load(n)
        if n=='COLORS-3':
            x=np.vstack([g.features for g in gs])
            assert x.shape[1]==4 and np.isin(x,[0,1]).all() and len(np.unique(x,axis=0))==9
            stats=dict(stats,mode='categorical',node_classes=9)
        ids=np.arange(len(y))
        if SMOKE:
            ids=np.concatenate([ids[y==v][:10] for v in np.unique(y)])
        outer=StratifiedKFold(5,shuffle=True,random_state=42)
        tests=[]
        folds=[]
        def stage(fit,q,i):
            seed=1000+o*10+i
            train=np.random.default_rng(seed).permutation(fit)
            assert set(train).isdisjoint(q) and set(y[q])<=set(y[train])
            assert min(Counter(y[train]).values())>=2
            def counts(a): return {str(k):int(v) for k,v in Counter(y[a]).items()}
            return dict(train=train.tolist(),query=q.tolist(),seed=seed,inner=i if i<5 else None,
                        train_classes=counts(train),query_classes=counts(q))
        for o,(a,z) in enumerate(outer.split(ids,y[ids])):
            db,test=ids[a],ids[z]
            tests.extend(test)
            inner=StratifiedKFold(5,shuffle=True,random_state=43+o)
            parts=[stage(db[u],db[v],i) for i,(u,v) in enumerate(inner.split(db,y[db]))]
            assert sorted(j for p in parts for j in p['query'])==sorted(db)
            assert all(set(p['train']+p['query'])==set(db) for p in parts)
            obj=dict(dataset=n,outer=o,inner=parts,final=stage(db,test,5),sha256=stats['sha256'])
            folds.append(digest(obj))
            file=split_path(n,o)
            if file.exists(): assert read(file)==obj
            else: save(file,obj)
        assert sorted(tests)==sorted(ids)
        metadata[n]=dict(stats,folds=folds,ids=ids.tolist(),labels=y[ids].tolist())
        print(n,len(ids),len(db),len(test),[len(p['query']) for p in parts],flush=True)
    cfg['data']=metadata
    cfg['version']=digest(cfg)
    file=ROOT/'config'/'run.json'
    if file.exists(): assert read(file)['version']==cfg['version'], 'configuration changed'
    else: save(file,cfg)
    return cfg

def lock_path(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    return path.with_suffix('.lock')
@contextmanager
def locked(path):
    with lock_path(path).open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        yield

class Features(t.Prep):
    def __init__(self,gs,stats,part,k,key):
        fit=[gs[j] for j in part['train']]
        if stats['mode']!='continuous' or stats['dataset']=='COLORS-3':
            assert k is None
            super().__init__(fit,stats,part['seed'])
            return
        self.mode='continuous'
        self.numeric=fit
        self.fit_ids=part['train']
        if k is None: return
        stamp=digest([key,part,k,10])
        file=ROOT/'cache'/(stamp+'.pt')
        with locked(file):
            if not file.exists():
                km=b.KMeans(n_clusters=k,n_init=10,random_state=part['seed']).fit(np.vstack([g.features for g in fit]))
                ids=part['train']+part['query']
                labels={i:km.predict(gs[i].features) for i in ids}
                atomic_tensor(file,dict(stamp=stamp,km=km,labels=labels))
        data=torch.load(file,map_location='cpu',weights_only=False)
        assert data['stamp']==stamp
        self.km=data['km']
        self.cached=data['labels']
        self.symbolic=[replace(g,node_labels=self.cached[g.id]) for g in fit]
    def query(self,g,symbolic,test):
        if symbolic and hasattr(self,'cached') and not test:
            return replace(g,node_labels=self.cached[g.id])
        return self.apply(g,symbolic)

def atomic_tensor(file,obj):
    file.parent.mkdir(exist_ok=True,parents=True)
    tmp=file.with_suffix('.tmp')
    torch.save(obj,tmp)
    tmp.replace(file)

class Voronoi:
    def __init__(self,m,c,seed):
        self.update,self.pool,self.repeat=IGK[m]
        self.h,self.psi,self.seed=c['h'],c['psi'],seed
        self.t=c['t']
        self.kernels=[]
    def operator(self,a):
        a=without_self_loops(a)
        return propagation_matrix(a) if self.update=='mean' else a+sparse.eye(a.shape[0],format='csr')
    def fit(self,graphs,large=None):
        x=np.vstack([g.features for g in graphs])
        if large is None: large=len(x)>50000
        self.kernels=[IsolationKernel('voronoi',self.t,self.psi,self.seed).fit(x)]
        if not self.repeat: return self
        if not large:
            _,op,_,_=batch_graphs(graphs,self.operator)
        for layer in range(1,self.h+1):
            kernel=IsolationKernel('voronoi',self.t,self.psi,self.seed+layer)
            if not large:
                x=op@self.kernels[-1].transform(x)
                kernel.fit(x)
            else:
                kernel.fit(x[:,:1])
                rows,inv=np.unique(np.concatenate(kernel.sample_indices),return_inverse=True)
                offset=0
                selected=[]
                for chunk in b.chunks(graphs):
                    f,op,_,_=batch_graphs(chunk,self.operator)
                    local=rows[(rows>=offset)&(rows<offset+len(f))]-offset
                    offset+=len(f)
                    if not len(local): continue
                    for prev in self.kernels: f=op@prev.transform(f)
                    selected.append(f[local])
                centers=sparse.vstack(selected,format='csr')
                centers.sort_indices()
                kernel.input_width=centers.shape[1]
                kernel.partitions=[]
                for idx in inv.reshape(self.t,self.psi):
                    v=centers[idx]
                    kernel.partitions.append((v,np.asarray(v.multiply(v).sum(axis=1)).ravel()))
            self.kernels.append(kernel)
        return self
    def transform(self,graphs):
        x,op,pool,sizes=batch_graphs(graphs,self.operator)
        x=self.kernels[0].transform(x)
        z=[pool@x]
        for i in range(1,self.h+1):
            x=op@x
            if self.repeat: x=self.kernels[i].transform(x)
            z.append(pool@x)
        out=sparse.hstack(z,format='csr').toarray()
        return out/sizes[:,None] if self.pool=='mean' else out

def kernel(m,c,seed,graphs):
    if m in IGK: return Voronoi(m,c,seed).fit(graphs)
    args=(100,c['psi'],c['h'],seed)
    if m in ('mWDK','mWDK-Concat'):
        net=b.MWDK(*args,concatenate=m=='mWDK-Concat')
        if sum(len(g.features) for g in graphs)>50000: return b.fit_large(net,graphs)
    else:
        net=WDK[m](*args)
        if m=='WDK-Concat': net.include_input_layer=True
    return net.fit(graphs)


def score(prep,queries,labels,targets,m,test,encode=None,c=None):
    symbolic=m in SYMBOL
    wl=m=='WL Subtree'
    graphs=prep.symbolic if symbolic else prep.numeric
    if wl:
        index=b.WLIndex(graphs,c['h'])
        tokens=set(index.postings)
    else:
        db=encode(graphs)
        assert db.ndim==2 and np.isfinite(db).all()
    def single(g):
        x=prep.query(g,symbolic,test)
        if wl: return index.rank(x)
        return b.rank(encode([x]),db,0)[0],()
    scores=[]
    times=[]
    if test or wl:
        with (b.timing_lock() if test else t.nullcontext()):
            if test:
                for g in queries[:3]: single(g)
            for g,y in zip(queries,targets):
                start=time.perf_counter_ns()
                order,keys=single(g)
                elapsed=time.perf_counter_ns()-start
                if test: times.append(elapsed)
                if wl: tokens.update(keys)
                scores.append(b.ap(order,labels,y))
    else:
        for j in range(0,len(queries),128):
            q=encode([prep.query(g,symbolic,False) for g in queries[j:j+128]])
            scores.extend(b.ap(o,labels,y) for o,y in zip(b.rank(q,db,0),targets[j:j+128]))
    assert len(scores)==len(queries) and np.isfinite(scores).all()
    result=dict(mAP=float(np.mean(scores)),dim=len(tokens) if wl else int(db.shape[1]))
    if test:
        result.update(ms=float(np.mean(times)/1e6),queries=[dict(id=int(g.id),ap=v,ns=ns) for g,v,ns in zip(queries,scores,times)])
    return result

def restore(path,stamp,model,opt,rng,device,head=None):
    if not path.exists(): return [],[]
    state=torch.load(path,map_location='cpu',weights_only=False)
    assert state['stamp']==stamp and state['device']==device
    model.load_state_dict(state['model'])
    if head is not None: head.load_state_dict(state['head'])
    opt.load_state_dict(state['opt'])
    rng.bit_generator.state=state['numpy']
    torch.set_rng_state(state['torch'])
    if device=='cuda': torch.cuda.set_rng_state(state['cuda'])
    return state['loss'],state['curve']

def checkpoint(path,stamp,model,opt,rng,device,loss,curve,head=None):
    atomic_tensor(path,dict(stamp=stamp,device=device,model=model.state_dict(),opt=opt.state_dict(),
                 head=head.state_dict() if head is not None else None,numpy=rng.bit_generator.state,
                 torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state() if device=='cuda' else None,
                 loss=loss,curve=curve))

def train_ce(graphs,y,c,seed,path,stamp,large):
    cls=t.SparseCE if large else b.GCN
    model=cls.__new__(cls)
    nn.Module.__init__(model)
    d=c['dim']
    model.layers=nn.ModuleList([nn.Linear(graphs[0].features.shape[1] if i==0 else d,d) for i in range(c['h'])])
    classes,y=np.unique(y,return_inverse=True)
    model.head=nn.Linear(d,len(classes))
    opt=torch.optim.Adam(model.parameters(),lr=c['lr'])
    if large: items=[t.graph_data(g) for g in graphs]
    else: x,a,n=model.pack(graphs)
    y=torch.LongTensor(y)
    rng=np.random.default_rng(seed)
    history,_=restore(path,stamp,model,opt,rng,'cpu')
    for ep in range(len(history),2 if SMOKE else 300):
        losses=[]
        for ids in torch.randperm(len(y)).split(32):
            if large:
                v=model(t.Batch.from_data_list([items[int(i)] for i in ids]))
            else:
                size=int(n[ids].max())
                v=model(x[ids,:size],a[ids,:size,:size],n[ids])
            loss=t.F.cross_entropy(model.head(v),y[ids])
            assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        history.append(float(np.mean(losses)))
        if (ep+1)%10==0 or SMOKE: checkpoint(path,stamp,model,opt,rng,'cpu',history,[])
    return model.eval()

def train_encoder(m,prep,labels,seed,epochs,path,stamp,device,validate):
    kind,obj=NEURAL[m]
    rng=np.random.default_rng(seed)
    items=[t.graph_data(g) for g in prep.numeric]
    model=t.Encoder(kind,items[0].x.size(1)).to(device)
    params=list(model.parameters())
    head=None
    if obj=='SimGRACE':
        assert labels is None
        head=t.mlp(128).to(device)
        shadow=deepcopy(model).requires_grad_(False)
        params.extend(head.parameters())
    else:
        sampler=t.Sampler(labels)
    opt=torch.optim.Adam(params,lr=.001)
    history,curve=restore(path,stamp,model,opt,rng,device,head)
    for ep in range(len(history)+1,epochs+1):
        losses=[]
        for ids in t.batches(rng.permutation(len(items))):
            idx=ids if head is not None else sampler.sample(ids,rng)
            batch=t.Batch.from_data_list([items[i] for i in idx]).to(device)
            opt.zero_grad(set_to_none=True)
            if head is not None:
                t.perturb(model,shadow)
                with torch.no_grad(): other=head(shadow(batch))
                loss=t.contrast(head(model(batch)),other)
            else:
                loss=t.ranking(*model(batch).chunk(3))
            assert torch.isfinite(loss)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        history.append(float(np.mean(losses)))
        if ep%5==0:
            if validate:
                curve.append(dict(epoch=ep,**validate(deepcopy(model).cpu())))
            checkpoint(path,stamp,model,opt,rng,device,history,curve,head)
            print(m,'epoch',ep,'loss',history[-1],flush=True)
    return model.cpu(),curve,history

def evaluate(n,m,c,prep,gs,y,part,test,path,stamp,device):
    seed=part['seed']
    b.seed_all(seed)
    labels=y[part['train']]
    assert prep.fit_ids==part['train'] and set(prep.fit_ids).isdisjoint(part['query'])
    def measure(encode):
        return score(prep,[gs[i] for i in part['query']],labels,y[part['query']],m,test,encode,c)
    if m in NEURAL:
        def evaluate_net(model):
            return measure(lambda graphs:t.embed(model,[t.graph_data(g) for g in graphs],'cpu'))
        model,curve,history=train_encoder(m,prep,labels if NEURAL[m][1]=='Triplet' else None,
             seed,c['epoch'],path,stamp,device,None if test else evaluate_net)
        if not test: return [dict(v,loss=history[v['epoch']-1]) for v in curve]
        return [dict(evaluate_net(model),trained_epochs=len(history))]
    if m=='GCN':
        encode=train_ce(prep.numeric,labels,c,seed,path,stamp,n=='REDDIT-BINARY').encode
    elif m=='Graph2Vec': encode=b.Documents(prep.symbolic,c,seed).encode
    elif m=='WL Subtree': encode=None
    else:
        net=kernel(m,c,seed,prep.numeric)
        encode=lambda graphs:b.dense_encode(net,graphs)
    return [measure(encode)]

def select(rows,choices):
    assert len(rows)==5 and all(len(row)==len(choices) for row in rows)
    means=[]
    for j,c in enumerate(choices):
        vals=[row[j] for row in rows]
        assert all(v['params']==c and 0<=v['mAP']<=1 and v['dim']>0 for v in vals)
        means.append(dict(params=c,mean=statistics.mean(v['mAP'] for v in vals),
                          dim=statistics.mean(v['dim'] for v in vals),index=j))
    return min(means,key=lambda v:(-v['mean'],v['dim'],v['index'])),means

def paths(n,o,m):
    rel=Path(n)/str(o)
    return ROOT/'validation'/rel/m,ROOT/'test'/rel/(m+'.json')
def job(cfg,n,o,m,device):
    assert m in METHODS and n in DATA and o in range(5)
    val,out=paths(n,o,m)
    split=read(split_path(n,o))
    assert digest(split)==cfg['data'][n]['folds'][o]
    gs,y,stats=b.load(n)
    assert stats['sha256']==split['sha256']
    choices=grid(n,m)
    key=digest([cfg['version'],n,o])
    stamp=digest([key,m,choices])
    with locked(out):
        if out.exists():
            assert read(out)['stamp']==stamp
            return
        rows=[]
        for i,part in enumerate(split['inner']+[split['final']]):
            test=i==5
            if test:
                winner,means=select(rows,choices)
                selected=dict(stamp=stamp,winner=winner,means=means)
                file=val/'selection.json'
                if file.exists(): assert read(file)==selected
                else: save(file,selected)
                options=[winner['params']]
            else:
                file=val/f'{i}.json'
                record=read(file) if file.exists() else dict(stamp=stamp,seed=part['seed'],scores=[])
                assert record['stamp']==stamp
                options=choices
            prep=None
            for j,c in enumerate(options):
                if not test and j<len(record['scores']): continue
                if m in NEURAL and not test: c=options[-1]
                print(n,m,o,i,c,flush=True)
                if prep is None or k!=c.get('K'):
                    k=c.get('K')
                    prep=Features(gs,stats,part,k,key)
                cp=ROOT/'checkpoints'/n/str(o)/m/f'{i}-{j}.pt'
                results=evaluate(n,m,c,prep,gs,y,part,test,cp,digest([stamp,i,c]),device)
                if test:
                    result=results[0]
                    assert [q['id'] for q in result['queries']]==part['query']
                    for q in result['queries']: q['outer']=o
                    save(out,dict(stamp=stamp,dataset=n,method=m,outer=o,seed=part['seed'],device=device,
                                  winner=winner,fit_ids=prep.fit_ids,**result))
                else:
                    if m in NEURAL: assert [r['epoch'] for r in results]==[a['epoch'] for a in choices]
                    for v in results: record['scores'].append(dict(v,params=options[len(record['scores'])]))
                    save(file,record)
                cp.unlink(missing_ok=True)
            if not test: rows.append(record['scores'])
            del prep


def check_igk():
    a=np.array([[1.,1,1,0],[1,0,0,0],[1,0,0,0],[0,0,0,0]])
    x=np.array([[0.,1],[1,0],[2,0],[0,3]])
    graphs=[b.Graph(i,sparse.csr_matrix(a),x+i,None) for i in range(3)]
    a[0,0]=0
    for m in IGK:
        c=dict(psi=8,t=100,h=3)
        net=Voronoi(m,c,7).fit(graphs)
        batched=Voronoi(m,c,7).fit(graphs,True)
        assert len(net.kernels)==(4 if m=='mIGK-sum-sum' else 1)
        assert all(k.kind=='voronoi' for k in net.kernels)
        expected=[]
        for g in graphs:
            h=net.kernels[0].transform(g.features).toarray()
            blocks=[]
            for layer in range(4):
                if layer:
                    if m in ('IGK','IGK-mean-sum'):
                        h=np.array([.5*h[0]+.25*(h[1]+h[2]),.5*(h[0]+h[1]),.5*(h[0]+h[2]),h[3]])
                    else:
                        h=np.array([h[0]+h[1]+h[2],h[1]+h[0],h[2]+h[0],h[3]])
                        if m=='mIGK-sum-sum': h=net.kernels[layer].transform(sparse.csr_matrix(h)).toarray()
                blocks.append(h.mean(0) if m in ('IGK','IGK-sum-mean') else h.sum(0))
            expected.append(np.concatenate(blocks))
        np.testing.assert_allclose(net.transform(graphs),expected)
        np.testing.assert_allclose(batched.transform(graphs),expected)
        np.testing.assert_allclose(batched.transform(graphs[:1]),expected[:1])

def check_smoke(cfg):
    assert SMOKE
    check_igk()
    cases={'MUTAG':METHODS,'Letter-low':SYMBOL+['IGK'],'IMDB-BINARY':['WL Subtree','IGK-sum-sum']}
    for n,methods in cases.items():
        for m in methods:
            assert all(('K' in c)==(n=='Letter-low' and m in SYMBOL) for c in grid(n,m))
            tests=[]
            for o in range(5 if n=='MUTAG' else 1):
                job(cfg,n,o,m,'cpu')
                val,out=paths(n,o,m)
                updated=out.stat().st_mtime_ns
                job(cfg,n,o,m,'cpu')
                assert out.stat().st_mtime_ns==updated
                split=read(split_path(n,o))
                result=read(out)
                assert result['fit_ids']==split['final']['train']
                assert [q['id'] for q in result['queries']]==split['final']['query']
                tests.extend(split['final']['query'])
                curves=[read(val/f'{i}.json')['scores'] for i in range(5)]
                means=np.array([[x['mAP'] for x in v] for v in curves]).mean(0)
                winner=result['winner']
                assert np.isclose(means.max(),winner['mean'],rtol=0,atol=1e-14)
                if m in NEURAL:
                    assert winner['params']['epoch']==result['trained_epochs']==5*(1+int(means.argmax()))
                assert np.isclose(result['mAP'],np.mean([q['ap'] for q in result['queries']]))
            if n=='MUTAG': assert sorted(tests)==sorted(cfg['data'][n]['ids'])
    caches=list((ROOT/'cache').glob('*.pt'))
    assert len(caches) in (11,12),len(caches)
    print('Cache isolation and sharing:',len(caches))
    # Resume a model from epoch 5 and compare to an uninterrupted run.
    gs,y,stats=b.load('MUTAG')
    p=read(split_path('MUTAG',0))['inner'][0]
    prep=Features(gs,stats,p,None,'resume')
    def repeat(end,name):
        b.seed_all(7)
        return train_encoder('GIN-Triplet',prep,y[p['train']],7,end,ROOT/'checkpoints'/name,'resume','cpu',None)
    repeat(5,'half.pt')
    a,_,ha=repeat(10,'half.pt')
    z,_,hz=repeat(10,'whole.pt')
    assert ha==hz and all(torch.equal(x,y) for x,y in zip(a.parameters(),z.parameters()))
    print('SMOKE PASS',flush=True)

def all_jobs():
    return [(n,o,m) for n in DATA for m in METHODS for o in range(5)]

def table(name,columns,rows,markdown=True):
    folder=ROOT/'summary'
    for ext in (['csv','md'] if markdown else ['csv']):
        dest=folder/(name+'.'+ext)
        tmp=dest.with_suffix('.'+str(os.getpid())+'.tmp')
        with tmp.open('w',encoding='utf8',newline='') as f:
            if ext=='csv':
                writer=csv.writer(f)
                writer.writerow(columns)
                writer.writerows(rows)
            else:
                def line(row): print('| '+' | '.join(map(str,row))+' |',file=f)
                line(columns)
                line(['---']*len(columns))
                for row in rows: line(row)
        tmp.replace(dest)

def report(cfg):
    folds=[]
    queries=[]
    candidates=[]
    curves=[]
    complete={}
    kcounts=Counter()
    results={}
    for n,o,m in all_jobs():
        val,out=paths(n,o,m)
        if not out.exists(): continue
        result=read(out)
        key=digest([cfg['version'],n,o])
        assert result['stamp']==digest([key,m,grid(n,m)])
        winner=result['winner']
        ids=[q['id'] for q in result['queries']]
        assert ids==read(split_path(n,o))['final']['query']
        assert abs(statistics.mean(q['ap'] for q in result['queries'])-result['mAP'])<1e-12
        assert abs(statistics.mean(q['ns'] for q in result['queries'])/1e6-result['ms'])<1e-9
        results.setdefault((n,m),[]).append(result)
        params=winner['params']
        if 'K' in params: kcounts[n,m,params['K']]+=1
        folds.append([n,m,o,result['seed'],json.dumps(params),params.get('K',''),winner['mean'],result['mAP'],result['ms'],result['dim']])
        queries.extend([n,m,o,q['id'],q['ap'],q['ns']/1e6] for q in result['queries'])
        rows=[read(val/f'{i}.json')['scores'] for i in range(5)]
        selected,means=select(rows,grid(n,m))
        assert selected==winner
        for j,entry in enumerate(means):
            row=[n,m,o,json.dumps(entry['params']),*[f[j]['mAP'] for f in rows],entry['mean'],entry['dim']]
            candidates.append(row)
            if m in NEURAL: curves.append(row)
    for (n,m),rs in results.items():
        if len(rs)<5: continue
        assert sorted(q['id'] for r in rs for q in r['queries'])==sorted(cfg['data'][n]['ids'])
        v=[r['mAP'] for r in rs]
        w=[r['ms'] for r in rs]
        complete[n,m]=[statistics.mean(v),statistics.stdev(v),statistics.mean(w),statistics.stdev(w),
                       statistics.mean(q['ap'] for r in rs for q in r['queries'])]
    table('folds',['dataset','method','outer','seed','params','K','validation','mAP','ms','dim'],folds)
    table('queries',['dataset','method','outer','id','AP','ms'],queries)
    head=['dataset','method','outer','params','v0','v1','v2','v3','v4','mean','dim']
    table('candidates',head,candidates)
    table('epochs',head,curves)
    table('K_distribution',['dataset','method','K','folds'],[[*key,v] for key,v in sorted(kcounts.items())])
    table('statistics',['dataset','method','mAP','sd','ms','ms_sd','query_weighted_AP'],
          [[n,m,*complete.get((n,m),['NA']*5)] for n in DATA for m in METHODS])
    for j,metric in [(0,'mAP'),(2,'ms')]:
        def cell(n,m):
            if (n,m) not in complete: return 'NA'
            v=complete[n,m]
            return f'{v[j]:.6f} +/- {v[j+1]:.6f}'
        table(metric,['method',*DATA],[[m,*[cell(n,m) for n in DATA]] for m in METHODS])
    groups=[]
    for g,names in dict(t.GROUPS,all=DATA).items():
        common=[n for n in names if all((n,m) in complete for m in METHODS)]
        for m in METHODS:
            def average(ns,j):
                return statistics.mean(complete[n,m][j] for n in ns) if ns and all((n,m) in complete for n in ns) else 'NA'
            groups.append([g,m,average(names,0),average(names,2),len(common),','.join(common),average(common,0),average(common,2)])
    table('groups',['group','method','mAP','ms','common_count','common_datasets','common_mAP','common_ms'],groups)
    return complete


def main():
    action=sys.argv[1]
    if action=='worker':
        n,o,m,device=sys.argv[2:6]
        cfg=read(ROOT/'config'/'run.json')
        assert cfg['source'][str(Path(__file__))]==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        job(cfg,n,int(o),m,device)
        return
    cfg=prepare()
    if action=='audit': return
    if action=='smoke' and SMOKE:
        check_smoke(cfg)
        stats=report(cfg)
        assert len(stats)==len(METHODS)
        for m in METHODS:
            folds=[read(paths('MUTAG',o,m)[1]) for o in range(5)]
            assert np.isclose(stats['MUTAG',m][1],np.std([f['mAP'] for f in folds],ddof=1))
        save(ROOT/'passed.json',dict(version=cfg['version'],source=cfg['source'],methods=METHODS))
    elif action=='report': report(cfg)
    elif action=='start' and not SMOKE:
        assert read(ROOT/'smoke'/'passed.json')['source']==cfg['source']
        from nested_schedule import schedule
        schedule(sys.modules[__name__],cfg)
    else: raise ValueError(action)

if __name__=='__main__': main()
