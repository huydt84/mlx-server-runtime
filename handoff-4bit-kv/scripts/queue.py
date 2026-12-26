"""Run queued GPU jobs when the GPU is free; exit at once when one fails."""
import json, os, re, signal, subprocess, sys, time
from pathlib import Path
S=Path('/private/tmp/claude-501/s/424900480811/scratchpad'); STATE=S/'queue'; STATE.mkdir(exist_ok=True)
MAX_FOREIGN_GPU=float(os.environ.get('Q_GPU',10)); MIN_FREE=float(os.environ.get('Q_FREE',40)); PATIENCE=float(os.environ.get('Q_PATIENCE',2700)); MAX_INTERRUPTS=6; MAX_DESKTOP=50
DESKTOP=re.compile(r'WindowServer|Claude|Google Chrome|Safari|NotificationCent|runningboardd|MenuBarAgent|replayd|Wallpaper|Antigravity|Dock|Finder|Control Cent|iconservices')
def log(m):
    line=time.strftime('%H:%M:%S ')+m; print(line,flush=True); open(STATE/'queue.log','a').write(line+'\n')
def clients():
    out=subprocess.run(['ioreg','-r','-c','AGXDeviceUserClient','-l','-w0'],capture_output=True,text=True).stdout
    found={}
    for part in re.split(r'\+-o ',out)[1:]:
        i=re.search(r'id (0x[0-9a-f]+)',part); c=re.search(r'"IOUserClientCreator" = "pid (\d+), ([^"]*)"',part)
        if i and c: found[i[1]]=(int(c[1]),c[2],sum(map(int,re.findall(r'"accumulatedGPUTime"=(\d+)',part))))
    return found
def family(root):
    kids={}
    for l in subprocess.run(['ps','-axo','pid=,ppid='],capture_output=True,text=True).stdout.splitlines():
        p,q=map(int,l.split()); kids.setdefault(q,[]).append(p)
    seen={root}; todo=[root]
    while todo:
        for k in kids.get(todo.pop(),[]):
            if k not in seen: seen.add(k); todo.append(k)
    return seen
def foreign(seconds,starting=False):
    a=clients(); mine=family(os.getpid()); t=time.monotonic(); time.sleep(seconds); b=clients(); mine|=family(os.getpid()); dt=(time.monotonic()-t)*1e9; use={}
    for i,(pid,name,v) in b.items():
        if pid not in mine: use[f'{name}:{pid}']=use.get(f'{name}:{pid}',0)+max(0,v-a.get(i,(0,0,0))[2])/dt*100
    desktop=sum(v for k,v in use.items() if DESKTOP.match(k)); work=sum(use.values())-desktop
    open(STATE/'samples.jsonl','a').write(json.dumps([time.monotonic_ns(),round(work,1),round(desktop,1),round(os.getloadavg()[0],1),free(),busiest()])+'\n')
    return (max(work,MAX_FOREIGN_GPU*desktop/MAX_DESKTOP) if starting else work),', '.join(f'{k} {v:.0f}%' for k,v in sorted(use.items(),key=lambda x:-x[1])[:3])
def busiest():
    rows=[l.split(None,2) for l in subprocess.run(['ps','-axro','pid=,%cpu=,ucomm='],capture_output=True,text=True).stdout.splitlines()[:8]]; mine=family(os.getpid())
    return [f'{n} {c}' for p,c,n in rows if int(p) not in mine][:3]
def free():
    return float(re.search(r'percentage: (\d+)',subprocess.run(['memory_pressure','-Q'],capture_output=True,text=True).stdout)[1])
def wait_free(name):
    t=time.monotonic(); quiet=0; told=False
    while quiet<3:
        g,who=foreign(10,True); f=free(); ok=g<=MAX_FOREIGN_GPU and f>=MIN_FREE; quiet=quiet+1 if ok else 0
        if not ok and not told: log(f'{name}: waiting, contention {g:.0f} of {MAX_FOREIGN_GPU:.0f} ({who}), memory free {f:.0f}%'); told=True
        if time.monotonic()-t>PATIENCE: log(f'{name}: STILL WAITING after {PATIENCE/60:.0f} min, contention {g:.0f} of {MAX_FOREIGN_GPU:.0f} ({who}), memory free {f:.0f}%'); sys.exit(75)
    log(f'{name}: GPU free (contention {g:.0f}, memory free {f:.0f}%), starting')
def main():
    for job in json.load(open(sys.argv[1])):
        name=job['name']; done=STATE/f'{name}.done'
        if done.exists(): log(f'{name}: already done, skipping'); continue
        interrupts=0
        while True:
            wait_free(name)
            with open(STATE/f'{name}.log','ab') as out:
                p=subprocess.Popen(['/bin/bash','-c',job['cmd']],stdout=out,stderr=subprocess.STDOUT,cwd=job['cwd'],start_new_session=True)
                hit=None; strikes=0; peak=0; seen=0; total=0
                while p.poll() is None:
                    g,who=foreign(10)
                    peak=max(peak,g); seen+=1; total+=g; strikes=strikes+1 if g>MAX_FOREIGN_GPU else 0
                    if strikes>=2 and p.poll() is None:
                        log(f'{name}: contention {g:.0f} of {MAX_FOREIGN_GPU:.0f} ({who})')
                        if job.get('timed'):
                            hit=who; os.kill(p.pid,signal.SIGINT); p.wait(timeout=90); break
                log(f'{name}: contention mean {total/max(seen,1):.1f}, peak {peak:.0f} of {MAX_FOREIGN_GPU:.0f}')
            if hit is None: break
            interrupts+=1; log(f'{name}: interrupted to keep timings clean ({interrupts}/{MAX_INTERRUPTS}), exit {p.returncode}')
            if interrupts>=MAX_INTERRUPTS: log(f'{name}: too many interruptions'); sys.exit(75)
        if p.returncode: log(f'{name}: FAILED, exit {p.returncode}; log {STATE/name}.log'); sys.exit(1)
        done.touch(); log(f'{name}: done')
    log('all jobs done')
main()
