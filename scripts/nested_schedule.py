'''Schedule a single process per outer-fold method, sharing one CPU timing lock.'''
import os
import time
import subprocess
import sys
import json
from queue import Queue
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from datetime import datetime

def schedule(cv,cfg):
    root=cv.ROOT
    jobs=cv.all_jobs()
    cpus=int(os.environ.get('NESTED_CPU','24'))
    devices=os.environ.get('NESTED_GPUS','5').split(',')
    assert cpus>0 and len(devices)==len(set(devices))
    avail=Queue()
    for gpu in devices: avail.put(gpu)
    state_lock=Lock()
    active={}
    failed={}
    progress=root/'progress'
    cv.save(progress/'resources.json',dict(cpu_workers=cpus,gpu_ids=devices,threads_per_worker=1,pid=os.getpid()))
    def run(task):
        n,o,m=task
        tag=f'{n}-{o}-{m}'
        val,out=cv.paths(*task)
        if out.exists():
            assert cv.read(out)['stamp']==cv.digest([cv.digest([cfg['version'],n,o]),m,cv.grid(n,m)])
            return
        gpu=avail.get() if m in cv.NEURAL else ''
        device='cuda' if gpu else 'cpu'
        log=root/'logs'/(tag+'.log')
        try:
            for attempt in range(1,4):
                with log.open('a') as f:
                    command=[sys.executable,'-u',cv.__file__,'worker',n,str(o),m,device]
                    proc=subprocess.Popen(command,env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),
                                          stdout=f,stderr=subprocess.STDOUT)
                    with state_lock:
                        active[tag]=dict(dataset=n,outer=o,method=m,gpu=gpu,pid=proc.pid,
                                         attempt=attempt,started=time.time(),log=str(log))
                    code=proc.wait()
                if code==0 and out.exists(): return
                with state_lock:
                    error=dict(job=tag,attempt=attempt,exit=code,tail=log.read_text()[-1800:],time=time.time())
                    with (progress/'errors.jsonl').open('a') as f: print(json.dumps(error),file=f)
                time.sleep(attempt*3)
            with state_lock: failed[tag]=error
        finally:
            with state_lock: active.pop(tag,None)
            if gpu: avail.put(gpu)

    def counts():
        done=dict(validation=0,inner_fits=0,training=0,test=0)
        total=dict.fromkeys(done,0)
        details={}
        for task in jobs:
            n,o,m=task
            val,out=cv.paths(*task)
            size=len(cfg['grids'][n][m])
            machine=m in cv.NEURAL
            learned=machine or m in ('GCN','Graph2Vec')
            fits=5 if machine else size*5
            total['validation']+=size*5
            total['inner_fits']+=fits
            total['training']+=int(learned)*(fits+1)
            total['test']+=1
            tested=int(out.exists())
            if tested:
                steps=[size]*5
            else:
                steps=[]
                for i in range(5):
                    file=val/f'{i}.json'
                    steps.append(len(cv.read(file)['scores']) if file.exists() else 0)
            finished=sum(v==size for v in steps) if machine else sum(steps)
            done['validation']+=sum(steps)
            done['inner_fits']+=finished
            done['test']+=tested
            done['training']+=int(learned)*(finished+tested)
            details[f'{n}-{o}-{m}']=dict(validation=steps,per_inner=size,test=tested)
        return done,total,details
    started=time.time()
    initial,_,_=counts()
    def snapshot(final=False):
        done,total,detail=counts()
        now=time.time()
        with state_lock:
            current={tag:dict(v) for tag,v in active.items()}
            failures=list(failed)
        for tag,a in current.items():
            v=detail[tag]
            a.update(v)
            a['latest']=cv.Path(a['log']).read_text()[-300:].splitlines()[-1:]
        remaining={k:total[k]-done[k] for k in total}
        delta=done['inner_fits']+done['test']-initial['inner_fits']-initial['test']
        eta=(now-started)*(remaining['inner_fits']+remaining['test'])/delta if delta else None
        obj=dict(time=datetime.now().astimezone().isoformat(),total=total,completed=done,remaining=remaining,
                 active=current,running=len(current),failed=len(failures),errors=failures,
                 queue_finished=final,eta_seconds_at_observed_fit_rate=eta,elapsed=now-started)
        cv.save(progress/'detail.json',detail)
        cv.save(progress/'status.json',obj)
        with (progress/'history.jsonl').open('a') as f:
            print(json.dumps({k:v for k,v in obj.items() if k!='active'}),file=f)
        print(obj['time'],done,'running',len(current),'failed',len(failures),'rate_eta_s',eta,flush=True)
    snapshot()
    last_report=0
    for names,limit in [(cv.DATA[:8],cpus),(['NCI1'],min(cpus,16)),(['COLORS-3'],min(cpus,10)),(['REDDIT-BINARY'],min(cpus,8))]:
        with ThreadPoolExecutor(limit) as cpu,ThreadPoolExecutor(len(devices)) as gpu:
            queue=[(gpu if task[2] in cv.NEURAL else cpu).submit(run,task) for task in jobs if task[0] in names]
            while any(not f.done() for f in queue):
                snapshot()
                if time.time()-last_report>300:
                    cv.report(cfg)
                    last_report=time.time()
                time.sleep(30)
            for f in queue: f.result()
    cv.report(cfg)
    snapshot(True)
    if failed: raise SystemExit(1)
