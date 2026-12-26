import sys,time,glob
import mlx.core as mx
from mlx_worker.native_mlx.bootstrap import build_native_artifacts
from mlx_worker.native_mlx.memory import KVMemorySettings
from mlx_worker.native_mlx.interfaces import ForwardBatch, ForwardMode
R='/Users/huydinhtrong/Desktop/project/mlx-server-runtime/'
N2=glob.glob('/Users/huydinhtrong/.cache/huggingface/hub/models--FermionResearch--Neutrino-2/snapshots/*')[0]
def load(m=N2,**k):
    mx.set_cache_limit(256<<20)
    t=time.time(); a=build_native_artifacts(m,memory=KVMemorySettings(utilization=0.9,kv_cache_bytes=1024<<20),**k)
    print('load',round(time.time()-t,1),'s active MB',mx.get_active_memory()>>20,flush=True); return a
def forward(a,chunks):
    ex=a.executor;b=ex.cache_backend;h=b.create('s');c=b.get(h,'s');out=[]
    for ch in chunks:
        r=b.reserve_batch((c,),(len(ch),))
        fb=ForwardBatch(ForwardMode.PREFILL,(len(ch),),(c.size(),),'causal',ex.attention_backend.contexts(r,ForwardMode.PREFILL))
        l=ex.model(mx.array([ch]),None,fb)[0]; mx.eval(l); r.commit(); out.append(l)
    b.release(h); return mx.concatenate(out)
def texts(a,n=768):
    t=[]
    for f in ['docs/explanation/architecture.md','python/mlx_worker/native_mlx/bootstrap.py','LICENSE']:
        t.append(tuple(a.tokenizer.encode(open(R+f).read())[:n]))
    return t
def nll(a,ts):
    o=[]
    for t in ts:
        l=forward(a,[t])[:-1].astype(mx.float32); y=mx.array(t[1:])
        o.append((mx.logsumexp(l,-1)-mx.take_along_axis(l,y[:,None],-1)[:,0]).mean().item())
    return [round(x,4) for x in o]
