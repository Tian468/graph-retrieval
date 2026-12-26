'''TU11: versioned class retrieval, with the historical TU scorer.'''
import os
import sys
import time
import json
import csv
import argparse
import traceback
import statistics
import hashlib
import shutil
from pathlib import Path
from dataclasses import replace
from copy import deepcopy
from contextlib import nullcontext

os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
visible=os.environ.get('CUDA_VISIBLE_DEVICES')
import run_tu_label as base
if visible is None:
    os.environ.pop('CUDA_VISIBLE_DEVICES',None)
else:
    os.environ['CUDA_VISIBLE_DEVICES']=visible
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GCNConv,GATConv,GINConv,global_add_pool,global_mean_pool
from torch_geometric.data import Data,Batch
from torch_geometric.nn.conv.gcn_conv import gcn_norm

ROOT=Path('results-tu11')
OLD=base.ROOT
save,read=base.save,base.read
GROUPS={'continuous':base.DATA[:4],'discrete':['COLORS-3','MUTAG','PTC_MR','NCI1'],
        'degree':['IMDB-BINARY','IMDB-MULTI','REDDIT-BINARY']}
DATA=sum(GROUPS.values(),[])
ORDER=['MUTAG','PTC_MR','Letter-low','IMDB-BINARY','Letter-med','Letter-high','IMDB-MULTI','COIL-RAG','NCI1','COLORS-3','REDDIT-BINARY']
NEW=[a+'-'+b for b in ('SimGRACE','Triplet') for a in ('GCN','GAT','GIN')]
METHODS=base.METHODS+NEW
SMOKE=['Letter-low','COLORS-3','MUTAG','IMDB-BINARY','REDDIT-BINARY']
def group(m):
    if m=='GCN': return 'supervised CE (legacy)'
    return 'supervised triplet' if m.endswith('Triplet') else 'unsupervised'

class Prep(base.Preprocess):
    def __init__(self,fit,stats,seed):
        self.fit_ids=[int(g.id) for g in fit]
        if stats['dataset']=='COLORS-3':
            self.mode='color'
        elif stats['mode']=='categorical':
            self.mode='categorical'
            keys=np.unique(np.concatenate([g.node_labels for g in fit]))
            self.vocab={k:i for i,k in enumerate(keys)}
            self.eye=np.eye(len(keys)+1)
        else:
            super().__init__(fit,stats,seed)
            return
        self.numeric=[self.apply(g,False) for g in fit]
        self.symbolic=[self.apply(g,True) for g in fit]
    def apply(self,g,symbolic):
        if self.mode=='color':
            return replace(g,node_labels=g.features.astype(np.int64)@[8,4,2,1]) if symbolic else g
        return super().apply(g,symbolic)

def audit():
    old={row['dataset']:row for row in read(OLD/'datasets.json')} if (OLD/'datasets.json').exists() else {}
    rows=[]
    for name in DATA:
        graphs,y,stats=base.load(name)
        if name in old: assert stats['sha256']==old[name]['sha256']
        if name=='COLORS-3':
            x=np.vstack([g.features for g in graphs])
            assert x.shape[1]==4 and np.isin(x,[0,1]).all() and len(np.unique(x,axis=0))==9
            stats=dict(stats,mode='categorical',node_classes=9,node_labels=np.unique(x@[8,4,2,1]).tolist())
        expected=next(k for k,v in GROUPS.items() if name in v)
        assert stats['mode']==dict(discrete='categorical',degree='degree',continuous='continuous')[expected]
        dims=[]
        for seed in range(10):
            ids=base.split(y,seed)
            if name in old:
                historical=read(OLD/'splits'/name/f'{seed}.json')
                assert all(np.array_equal(ids[k],historical[k]) for k in ids)
                ids=historical
            assert len(set(ids['train'])|set(ids['val'])|set(ids['test']))==len(y)
            for key,q in [('train','val'),('db','test')]:
                assert not set(ids[key])&set(ids[q])
                assert set(y[ids[q]])<=set(y[ids[key]])
                if name=='COLORS-3' or expected=='continuous': dims.append(stats['node_attr_dim'])
                else:
                    vocab=set()
                    for i in ids[key]:
                        g=graphs[i]
                        vocab.update(g.node_labels if expected=='discrete' else base.node_degrees(g.adjacency))
                    dims.append(len(vocab)+1)
            save(ROOT/'splits'/name/f'{seed}.json',ids)
        row=dict(stats,feature_width=[min(dims),max(dims)],historical_split=name in old)
        rows.append(row)
        print(name,len(y),stats['classes'],stats['mode'],row['feature_width'],flush=True)
    save(ROOT/'datasets.json',rows)
    save(ROOT/'config.json',dict(seeds=list(range(10)),order=ORDER,grids={m:base.grid(m) for m in base.METHODS},
         new=NEW,optimizer='Adam',lr=.001,batch=128,dim=128,layers=3,temperature=.2,eta=.1,margin=1,
         epochs=100,interval=5,patience=5,query_device='CPU 1 thread',torch=torch.__version__,
         legacy_sha256=hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest()))

def graph_data(g):
    a=g.adjacency.tocoo()
    return Data(x=torch.as_tensor(g.features,dtype=torch.float32),
                edge_index=torch.from_numpy(np.stack([a.row,a.col]).astype(np.int64)))

def mlp(width):
    return nn.Sequential(nn.Linear(width,128),nn.ReLU(),nn.Linear(128,128))

class Encoder(nn.Module):
    def __init__(self,kind,width):
        super().__init__()
        self.layers=nn.ModuleList()
        for size in [width,128,128]:
            if kind=='GCN':
                layer=GCNConv(size,128,normalize=True,add_self_loops=True,bias=False)
            elif kind=='GAT':
                layer=GATConv(size,32,heads=4,concat=True,negative_slope=.2,add_self_loops=True)
            elif kind=='GIN':
                layer=GINConv(nn.Sequential(nn.Linear(size,128),nn.BatchNorm1d(128),nn.ReLU(),
                                             nn.Linear(128,128),nn.BatchNorm1d(128)),eps=0.,train_eps=False)
            else: raise ValueError(kind)
            self.layers.append(layer)
        self.readout=mlp(width+384)
    def forward(self,b):
        x=b.x
        pooled=[global_add_pool(x,b.batch,size=b.num_graphs)]
        for layer in self.layers:
            x=layer(x,b.edge_index).relu()
            pooled.append(global_add_pool(x,b.batch,size=b.num_graphs))
        return self.readout(torch.cat(pooled,1))

@torch.no_grad()
def perturb(model,shadow):
    shadow.load_state_dict(model.state_dict())
    for p in shadow.parameters():
        if p.numel()>1:
            p.add_(.1*p.std()*torch.randn_like(p))

def contrast(z,other):
    logits=F.normalize(z)@F.normalize(other.detach()).T/.2
    negatives=logits.masked_fill(torch.eye(len(z),device=z.device,dtype=torch.bool),-torch.inf)
    return (torch.logsumexp(negatives,1)-logits.diagonal()).mean()

def ranking(a,p,n):
    return F.relu(1+(a-p).square().sum(1)-(a-n).square().sum(1)).mean()

def batches(order):
    for i in range(0,len(order),128):
        if len(order)-i==1: break
        if len(order)-i==129:
            yield order[i:i+127]
            yield order[i+127:]
            break
        yield order[i:i+128]

class Sampler:
    def __init__(self,y):
        self.y=y
        self.same={k:np.flatnonzero(y==k) for k in np.unique(y)}
        self.other={k:np.flatnonzero(y!=k) for k in self.same}
        assert min(map(len,self.same.values()))>=2 and len(self.same)>1
    def sample(self,ids,rng):
        y=self.y
        pos=[]
        neg=[]
        for i in ids:
            same=self.same[y[i]]
            pos.append(rng.choice(same[same!=i]))
            neg.append(rng.choice(self.other[y[i]]))
        assert np.all(y[ids]==y[pos]) and np.all(ids!=pos) and np.all(y[ids]!=y[neg])
        return np.concatenate([ids,pos,neg])

@torch.no_grad()
def embed(model,items,device):
    model.eval()
    out=[]
    for i in range(0,len(items),128):
        b=Batch.from_data_list(items[i:i+128]).to(device)
        out.append(model(b).cpu().numpy().astype(float))
    z=np.vstack(out)
    assert z.shape==(len(items),128) and np.isfinite(z).all()
    return z

def score(model,prep,queries,labels,targets,test):
    db=embed(model,[graph_data(g) for g in prep.numeric],'cpu')
    def one(g):
        q=embed(model,[graph_data(prep.apply(g,False))],'cpu')
        return base.rank(q,db,3)[0]
    scores=[]
    times=[]
    if test:
        with base.timing_lock():
            for g in queries[:3]: one(g)
            for g,y in zip(queries,targets):
                start=time.perf_counter_ns()
                order=one(g)
                times.append(time.perf_counter_ns()-start)
                scores.append(base.ap(order,labels,y))
    else:
        q=embed(model,[graph_data(prep.apply(g,False)) for g in queries],'cpu')
        scores=[base.ap(o,labels,y) for o,y in zip(base.rank(q,db,3),targets)]
    value=float(np.mean(scores))
    assert np.isfinite(value) and 0<=value<=1
    return dict(mAP=value,dim=128,ms=float(np.mean(times)/1e6) if times else None,query_ns=times)



def train(kind,prep,labels,seed,device,epochs,log,validate=None):
    base.seed_all(seed)
    rng=np.random.default_rng(seed)
    items=[graph_data(g) for g in prep.numeric]
    model=Encoder(kind,items[0].x.size(1)).to(device)
    params=list(model.parameters())
    sim=labels is None
    if sim:
        head=mlp(128).to(device)
        shadow=deepcopy(model).requires_grad_(False)
        params.extend(head.parameters())
    else:
        sampler=Sampler(labels)
    opt=torch.optim.Adam(params,lr=.001)
    history=[]
    best=None
    for ep in range(1,epochs+1):
        losses=[]
        for ids in batches(rng.permutation(len(items))):
            idx=ids if sim else sampler.sample(ids,rng)
            b=Batch.from_data_list([items[i] for i in idx]).to(device)
            opt.zero_grad(set_to_none=True)
            if sim:
                perturb(model,shadow)
                with torch.no_grad(): other=head(shadow(b))
                loss=contrast(head(model(b)),other)
            else:
                loss=ranking(*model(b).chunk(3))
            assert torch.isfinite(loss)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        record=dict(epoch=ep,loss=float(np.mean(losses)),stage='selection' if validate else 'refit')
        if validate and ep%5==0:
            value=validate(deepcopy(model).cpu())
            record['mAP']=value
            if best is None or value>best['mAP']:
                best=dict(mAP=value,params=dict(epoch=ep),dim=128)
        history.append(record)
        with log.open('a') as f: print(json.dumps(record,allow_nan=False),file=f)
        if best and ep-best['params']['epoch']>=25: break
    return model.cpu(),best,history

def gnn(name,seed,methods,device,smoke=False):
    gs,y,stats=base.load(name)
    parts={k:np.array(v) for k,v in read(ROOT/'splits'/name/f'{seed}.json').items()}
    folder=ROOT/('smoke' if smoke else 'full')/name/str(seed)
    folder.mkdir(exist_ok=True,parents=True)
    if smoke:
        for k in ['train','val','test']:
            a=parts[k]
            parts[k]=np.concatenate([a[y[a]==v][:max(3,32//stats['classes']) if k=='train' else 1] for v in np.unique(y)])
        parts['db']=np.r_[parts['train'],parts['val']]
        save(folder/'split.json',parts)
    for m in methods:
        path=folder/(m+'.json')
        state=read(path) if path.exists() else dict(dataset=name,seed=seed,method=m,device=device,gpu=visible)
        if 'test' in state: continue
        kind,obj=m.split('-')
        log=path.with_suffix('.jsonl')
        for phase,q in [('train','val'),('db','test')]:
            final=phase=='db'
            if not final and 'winner' in state: continue
            ids=parts[phase]
            print(name,seed,m,phase,len(ids),device,flush=True)
            prep=Prep([gs[i] for i in ids],stats,seed)
            assert np.array_equal(prep.fit_ids,ids) and set(ids).isdisjoint(parts[q])
            def evaluate(model):
                return score(model,prep,[gs[i] for i in parts[q]],y[ids],y[parts[q]],final)
            epochs=state['winner']['params']['epoch'] if final else (5 if smoke else 100)
            model,best,history=train(kind,prep,None if obj=='SimGRACE' else y[ids],seed,device,epochs,log,
                                     None if final else lambda net:evaluate(net)['mAP'])
            state[phase]=dict(n=len(ids),history=history,device=device)
            if final:
                state['test']=dict(evaluate(model),params=state['winner']['params'])
                assert len(history)==epochs and state['db']['n']==len(parts['train'])+len(parts['val'])
            else: state['winner']=best
            save(path,state)
            del prep,model

def check():
    base.seed_all(0)
    assert ranking(torch.zeros(1,1),torch.tensor([[3.]]),torch.tensor([[2.]])).item()==6
    a,b=torch.randn(7,128,requires_grad=True),torch.randn(7,128,requires_grad=True)
    z=(F.normalize(a)@F.normalize(b).T/.2).exp()
    v=contrast(a,b)
    assert torch.allclose(v,-torch.log(z.diag()/(z.sum(1)-z.diag())).mean())
    v.backward()
    assert b.grad is None and a.grad is not None
    for n in [2,128,129,257,1000]:
        chunks=list(batches(np.arange(n)))
        assert min(map(len,chunks))>=2 and np.array_equal(np.concatenate(chunks),np.arange(n))
    x=torch.randn(3,4)
    edges=torch.tensor([[0,1,1,2],[1,0,2,1]])
    batch=Batch.from_data_list([Data(x=x,edge_index=edges)])
    adj=torch.tensor([[1.,1,0],[1,1,1],[0,1,1]])
    for kind in ['GCN','GAT','GIN']:
        net=Encoder(kind,4).eval()
        layer=net.layers[0]
        if kind=='GIN':
            assert not layer.eps.requires_grad and layer.eps.item()==0
            ref=layer.nn(adj@x)
        elif kind=='GCN':
            d=adj.sum(1).rsqrt()
            ref=(d[:,None]*adj*d)@layer.lin(x)
        else:
            h=layer.lin(x).reshape(3,4,32)
            logits=(h*layer.att_dst).sum(-1)[:,None]+(h*layer.att_src).sum(-1)[None,:]
            w=F.leaky_relu(logits,.2).masked_fill((adj==0)[:,:,None],-torch.inf).softmax(1)
            ref=(w[:,:,:,None]*h[None]).sum(1).reshape(3,128)+layer.bias
        torch.testing.assert_close(layer(x,edges),ref)
        assert net(batch).shape==(1,128)
        copy=deepcopy(net)
        shadow=deepcopy(net)
        perturb(net,shadow)
        assert all(torch.equal(p,q) for p,q in zip(net.parameters(),copy.parameters()))
        assert any(not torch.equal(p,q) for p,q in zip(net.parameters(),shadow.parameters()))
    gs,y,stats=base.load('MUTAG')
    prep=Prep(gs[:20],stats,0)
    unknown=replace(gs[0],node_labels=np.array([9999]))
    assert prep.apply(unknown,False).features[0,-1]==1
    for obj in [None,y[:20]]:
        def repeat():
            net,_,hist=train('GCN',prep,obj,0,'cpu',2,ROOT/'check.jsonl')
            return embed(net,[graph_data(g) for g in prep.numeric],'cpu')
        assert np.array_equal(repeat(),repeat())
    gs,_,stats=base.load('COLORS-3')
    p=Prep(gs[:10],stats,0)
    assert not hasattr(p,'km') and np.array_equal(p.symbolic[0].node_labels,gs[0].features@[8,4,2,1])
    print('Unit checks passed')



class SparseCE(nn.Module):
    # Same Ahat @ X then Linear, ReLU, mean readout, CPU Adam and training order.
    def __init__(self,graphs,targets,c):
        super().__init__()
        k=c['dim']
        self.layers=nn.ModuleList([nn.Linear(graphs[0].features.shape[1] if i==0 else k,k) for i in range(c['h'])])
        classes,y=np.unique(targets,return_inverse=True)
        self.head=nn.Linear(k,len(classes))
        opt=torch.optim.Adam(self.parameters(),lr=c['lr'])
        y=torch.LongTensor(y)
        items=[graph_data(g) for g in graphs]
        for _ in range(300):
            for ids in torch.randperm(len(y)).split(32):
                v=self(Batch.from_data_list([items[int(i)] for i in ids]))
                loss=F.cross_entropy(self.head(v),y[ids])
                assert torch.isfinite(loss)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        self.eval()
    def forward(self,b):
        x=b.x
        edge,w=gcn_norm(b.edge_index,num_nodes=len(x),dtype=torch.float64)
        a=torch.sparse_coo_tensor(edge.flip(0),w.float(),(len(x),len(x))).coalesce()
        for layer in self.layers: x=layer(torch.sparse.mm(a,x)).relu()
        return global_mean_pool(x,b.batch)
    @torch.no_grad()
    def encode(self,graphs):
        return np.vstack([self(Batch.from_data_list([graph_data(g) for g in graphs[i:i+32]])).numpy()
                          for i in range(0,len(graphs),32)]).astype(float)

def verify():
    check()
    gs,y,s=base.load('IMDB-BINARY')
    graphs=Prep(gs[:5],s,0).numeric
    net=SparseCE(graphs,y[:5],dict(h=2,dim=64,lr=.001))
    dense=base.GCN.forward(net,*base.GCN.pack(net,graphs))
    torch.testing.assert_close(net(Batch.from_data_list(list(map(graph_data,graphs)))),dense,atol=1e-5,rtol=1e-5)
    for name in SMOKE:
        for m in NEW:
            r=read(ROOT/'smoke'/name/'0'/(m+'.json'))
            assert r['test']['dim']==128 and r['test']['ms']>0 and len(r['db']['history'])==5
    save(ROOT/'verified.json',dict(smoke=30,checks='passed',splits=110,historical=10*sum(row['historical_split'] for row in read(ROOT/'datasets.json')),seed=0))
    print('Verified smoke and sparse CE')

def path(n,s,m):
    return ROOT/'full'/n/str(s)/(m+'.json')

def done(p): return p.exists() and 'test' in read(p)

def reuse():
    if not (OLD/'full'/'environment.json').exists():
        return
    env=read(OLD/'full'/'environment.json')
    original=Path(base.__file__).read_bytes().replace(b'os.environ["CUDA_VISIBLE_DEVICES"] = ""\n',b'')
    assert env['source'] in (read(ROOT/'config.json')['legacy_sha256'],hashlib.sha256(original).hexdigest())
    count=0
    for n in base.DATA:
        for s in range(10):
            for m in base.METHODS:
                symbolic=m in base.METHODS[:2]
                if (n=='COLORS-3' and symbolic) or (n in ['MUTAG','PTC_MR'] and not symbolic): continue
                p=path(n,s,m)
                old=OLD/'full'/n/str(s)/(m+'.json')
                if p.exists() or not done(old): continue
                r=read(old)
                grid=base.grid(m)
                assert env['grid'][m]==grid and [r['trials'][str(i)]['params'] for i in range(len(grid))]==grid
                assert r['winner']['params']==r['test']['params'] and len(r['test']['query_ns'])==len(read(ROOT/'splits'/n/f'{s}.json')['test'])
                save(p,dict(r,reused=str(old)))
                count+=1
    print('Reused',count,flush=True)

def worker(n,s,methods,device):
    base.OUT=ROOT/'full'
    if methods[0] in NEW:
        gnn(n,s,methods,device)
    else:
        base.ROOT=ROOT
        base.OUT=ROOT/'full'
        base.Preprocess=Prep
        if n=='REDDIT-BINARY': base.GCN=SparseCE
        base.run(n,s,methods)

def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['audit','verify','smoke','job','start','report'])
    parser.add_argument('--dataset',choices=DATA)
    parser.add_argument('--seed',type=int,choices=range(10))
    parser.add_argument('--methods',nargs='+',choices=METHODS)
    parser.add_argument('--device',default='cuda')
    a=parser.parse_args()
    assert os.environ['PYTHONHASHSEED']=='0'
    (ROOT/'full').mkdir(exist_ok=True,parents=True)
    if a.action=='audit': return audit()
    if a.action=='verify': return verify()
    if a.action=='smoke':
        for n in SMOKE: gnn(n,0,NEW,a.device,True)
        return verify()
    if a.action=='job':
        assert a.dataset and a.seed is not None and a.methods
        return worker(a.dataset,a.seed,a.methods,a.device)
    if a.action=='report': return report()
    assert read(ROOT/'verified.json')['checks']=='passed'
    reuse()
    schedule(a)


def report():
    out=ROOT/'summary'
    out.mkdir(exist_ok=True)
    rows=[]
    means=[]
    index={}
    for m in sorted(METHODS,key=group,reverse=True):
        for n in DATA:
            sample=[]
            for s in range(10):
                p=path(n,s,m)
                if not p.exists(): continue
                r=read(p)
                if 'test' not in r: continue
                t=r['test']
                row=dict(group=group(m),method=m,dataset=n,seed=s,mAP=t['mAP'],ms=t['ms'],
                         validation=r['winner']['mAP'],params=json.dumps(t['params']),epoch=t['params'].get('epoch',300 if m=='GCN' else ''),
                         training_device=r.get('device','cpu'),query_device='cpu',reused=r.get('reused',''))
                sample.append(row)
                rows.append(row)
            if len(sample)==10:
                row=dict(group=group(m),method=m,dataset=n)
                for k in ['mAP','ms']:
                    v=[x[k] for x in sample]
                    row[k]=statistics.mean(v)
                    row[k+'_std']=statistics.stdev(v)
                index[m,n]=row
                means.append(row)
    tables={'seeds':rows,'statistics':means}
    md=['# TU11 | full mAP and CPU ms/query','Mean +/- sample SD. Only complete ten-seed cells. Equal dataset weights.']
    for k in ['mAP','ms','averages']:
        table=[]
        for m in sorted(METHODS,key=group,reverse=True):
            row=dict(group=group(m),method=m)
            if k=='averages':
                for key,names in dict(GROUPS,all=DATA).items():
                    row[key]=statistics.mean(index[m,n]['mAP'] for n in names) if all((m,n) in index for n in names) else ''
            else:
                for n in DATA:
                    x=index.get((m,n))
                    row[n]=f"{x[k]:.5f} +/- {x[k+'_std']:.5f}" if x else ''
            table.append(row)
        tables[k]=table
        md.extend(['','## '+k,'|'+'|'.join(table[0])+'|','|'+'---|'*len(table[0])])
        md.extend('|'+'|'.join(map(str,row.values()))+'|' for row in table)
    save(out/'summary.json',tables)
    for k,table in tables.items():
        if not table: continue
        with (out/(k+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=table[0].keys())
            w.writeheader()
            w.writerows(table)
    (out/'summary.md').write_text('\n'.join(md))
    (out/'seeds.md').write_text('|Dataset|Method|Seed|Parameters|Epoch|Val mAP|Test mAP|ms|\n|---|---|---|---|---|---|---|---|\n'+
        '\n'.join('|{dataset}|{method}|{seed}|{params}|{epoch}|{validation}|{mAP}|{ms}|'.format(**r) for r in rows))
    return rows


def schedule(a):
    import subprocess
    from concurrent.futures import ThreadPoolExecutor
    from queue import Queue
    from datetime import datetime
    gpus=Queue()
    for g in os.environ.get('TU_GPUS','0').split(','): gpus.put(g)
    active={}
    failures=[]
    def execute(n,s,ms,gpu):
        if not gpu and n=='COLORS-3':
            for m in ms:
                old=OLD/'full'/n/str(s)/(m+'.json')
                if (OLD/'full'/'environment.json').exists() and m not in base.METHODS[:2] and not path(n,s,m).exists() and done(old):
                    r=read(old)
                    if [r['trials'][str(i)]['params'] for i in range(len(base.grid(m)))]==base.grid(m):
                        save(path(n,s,m),dict(r,reused=str(old)))
        methods=[m for m in ms if not done(path(n,s,m))]
        if not methods: return
        slot=gpus.get() if gpu else ''
        key=f'{n}-{s}-{ms[0]}'
        logfile=ROOT/'logs'/(key+'.log')
        logfile.parent.mkdir(exist_ok=True,parents=True)
        try:
            with logfile.open('a') as f:
                for attempt in range(2):
                    pending=[m for m in methods if not done(path(n,s,m))]
                    if not pending: break
                    dev='cuda' if slot and not attempt else 'cpu'
                    cmd=[sys.executable,'-u',__file__,'job','--dataset',n,'--seed',str(s),'--device',dev,'--methods',*pending]
                    proc=subprocess.Popen(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=slot if dev=='cuda' else ''),
                                          stdout=f,stderr=subprocess.STDOUT)
                    active[key]=dict(dataset=n,seed=s,methods=pending,gpu=slot if dev=='cuda' else '',pid=proc.pid,log=str(logfile))
                    if proc.wait()==0: break
                for m in methods:
                    if not done(path(n,s,m)): failures.append([n,s,m])
        finally:
            active.pop(key,None)
            if gpu: gpus.put(slot)
    start=time.time()
    count=0
    def snapshot(last=False):
        nonlocal count
        rows=report()
        current=[]
        for work in active.copy().values():
            for m in work['methods']:
                p=path(work['dataset'],work['seed'],m)
                if not done(p):
                    current.append(dict(work,method=m))
                    break
        # Rough CPU wall-clock prior for each seed, revised by completed grids.
        completed={(r['dataset'],r['seed'],r['method']) for r in rows}
        estimates=[]
        for n in ORDER:
            remaining=[]
            for s in range(10):
                for m in METHODS:
                    if (n,s,m) in completed: continue
                    p=path(n,s,m)
                    fraction=0.
                    if p.exists():
                        r=read(p)
                        fraction=.7 if m in NEW else .95*len(r['trials'])/len(base.grid(m))
                    hours=({'REDDIT-BINARY':65,'COLORS-3':6,'NCI1':7}.get(n,.35)/12 if m not in NEW
                           else {'COLORS-3':.4,'REDDIT-BINARY':.3}.get(n,.04)*3)
                    remaining.append(hours*(1-fraction))
            estimates.append(sum(remaining)/10)
        eta=sum(estimates)
        obj=dict(time=datetime.now().astimezone().isoformat(),total=1980,completed=len(rows),
                 reused=sum(bool(r['reused']) for r in rows),percent=round(len(rows)/19.8,2),
                 failed=len(failures),errors=failures.copy(),active=current,elapsed_hours=(time.time()-start)/3600,
                 rough_remaining_hours=round(eta,2),finished_queue=last)
        save(ROOT/'progress.json',obj)
        with (ROOT/'progress.jsonl').open('a') as f: print(json.dumps(obj),file=f)
        print(obj['time'],len(rows),len(current),len(failures),round(eta,1),flush=True)
    methods=a.methods or METHODS
    names=[a.dataset] if a.dataset else ORDER
    seeds=[a.seed] if a.seed is not None else range(10)
    with ThreadPoolExecutor(12) as cpu,ThreadPoolExecutor(gpus.qsize()) as gpu:
        jobs=[]
        for n in names:
            legacy=[m for m in base.METHODS[7:]+base.METHODS[:7] if m in methods]
            new=[m for m in NEW if m in methods]
            for s in seeds:
                if new: jobs.append(gpu.submit(execute,n,s,new,True))
                if legacy:
                    for batch in (legacy[:5],legacy[5:]) if n=='REDDIT-BINARY' else [legacy]:
                        if batch: jobs.append(cpu.submit(execute,n,s,batch,False))
        while any(not j.done() for j in jobs):
            snapshot()
            time.sleep(45)
        for j in jobs: j.result()
    snapshot(True)
    if failures: raise SystemExit(1)

if __name__=='__main__': run()

