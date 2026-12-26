import sys; sys.path[:0]=['/private/tmp/claude-501/s/424900480811/scratchpad/kv']
from base import *
import dataclasses, numpy as np
a=loadk(700); b0=a.executor.cache_backend; W='/Users/huydinhtrong/Desktop/project/mlx-server-runtime/'
enc=lambda f:a.tokenizer.encode(open(W+f).read())[:2048]
for f in ('docs/reference/native-mlx-v2.md','python/mlx_worker/native_mlx/scheduler.py','docs/explanation/architecture.md'):
    t=enc(f); ch=[t[k:k+1024] for k in range(0,len(t),1024)]; o={}
    for nm,bits,cs in (('16',16,ch),('4',4,ch),('16 chunk512',16,[t[k:k+512] for k in range(0,len(t),512)])):
        a.executor.cache_backend=dataclasses.replace(b0,global_bits=bits); l=forward(a,cs).astype(mx.float32); lp=l-mx.logsumexp(l,-1,keepdims=True); p=mx.maximum(lp,-60.); mx.eval(p); o[nm]=p
        r=o['16']; print(f[-24:],nm,'nll %.4f KL %.5f top1 %.4f'%(-mx.take_along_axis(lp[:-1],mx.array(t[1:])[:,None],-1).mean().item(),(mx.exp(r)*(r-p)).sum(-1).mean().item(),(r.argmax(-1)==p.argmax(-1)).mean().item()),flush=True)
