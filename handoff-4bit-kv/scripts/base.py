import sys; sys.path[:0]=['/private/tmp/claude-501/s/424900480811/scratchpad/lab/run']
import nll, statistics as st, time
from nll import *
import mlx_worker; print(mlx_worker.__file__)
def loadk(mb,**k):
    mx.set_cache_limit(256<<20)
    a=build_native_artifacts(N2,memory=KVMemorySettings(utilization=0.95,kv_cache_bytes=mb<<20),**k); return a
def place(b,c,n):
    """make request c look n tokens long"""
    ps=b.page_size
    b._global.release(c.block_table); b._window.release(c.window_table)
    c.block_table=b._global.allocate(-(-n//ps)); first=max(0,n-b.window_size+1)//ps
    c.window_table=b._window.allocate(-(-n//ps)-first); c.window_base=first*ps; c.length=n
def step(a,c,toks,mode):
    ex=a.executor;b=ex.cache_backend
    r=b.reserve_batch((c,),(len(toks),))
    fb=ForwardBatch(mode,(len(toks),),(c.size(),),'causal',ex.attention_backend.contexts(r,mode))
    l=ex.model(mx.array([toks]),None,fb)[0,-1]; mx.eval(l); r.commit(); return l
def fill(b):
    for i,p in enumerate(b.kv_pages):
        if p.dtype==mx.float16:
            b.kv_pages[i]=(mx.random.randint(-1000,1000,p.shape,dtype=mx.int16).astype(mx.float16)/1000); mx.eval(b.kv_pages[i])
if __name__=='__main__':
    a=loadk(4800); b=a.executor.cache_backend; print('pages',b.num_pages*16,'ctx tokens; bytes/token',b.bytes_per_page/16,flush=True)
    fill(b); h=b.create('s'); c=b.get(h,'s'); T=a.tokenizer.encode(open(R+'docs/explanation/architecture.md').read())
    for n in (2048,8192,32768,65536,120000):
        place(b,c,n); d=[]
        for i in range(24):
            t=time.perf_counter(); step(a,c,T[i:i+1],ForwardMode.DECODE); d.append((time.perf_counter()-t)*1e3)
        p=[]
        for i in range(3):
            t=time.perf_counter(); step(a,c,T[:1024],ForwardMode.PREFILL); p.append((time.perf_counter()-t)*1e3)
        print(n,'decode ms med %.2f min %.2f'%(st.median(d[4:]),min(d)),'| prefill 1024 chunk ms %.0f'%min(p),flush=True)
