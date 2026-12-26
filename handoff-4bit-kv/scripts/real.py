import sys; sys.path[:0]=['/private/tmp/claude-501/s/424900480811/scratchpad/kv']
from base import *
import random, json, subprocess
from mlx_worker.native_mlx.bootstrap import build_finalized_token_ids
import mlx_worker.native_mlx.windowed_cache as wc
wc._MAX_FULL_WINDOWS=1
OUT='/private/tmp/claude-501/s/424900480811/scratchpad/kv/'
def prompt(a,n,seed=0):
    rnd=random.Random(seed); files=sorted(glob.glob(R+'docs/**/*.md',recursive=True))+sorted(glob.glob(R+'python/mlx_worker/**/*.py',recursive=True))
    ids=[]
    for f in files:
        ids+=a.tokenizer.encode(open(f).read())
        if len(ids)>n: break
    ids=ids[:n]; names=['Alder','Birch','Cedar','Dahlia','Elm','Fennel','Ginkgo','Hazel','Iris','Juniper']; codes=[str(rnd.randint(100000,999999)) for _ in names]
    parts=[];k=len(ids)//10
    order=list(range(10)); rnd.shuffle(order)
    for i,j in enumerate(order):
        seg=a.tokenizer.decode(ids[i*k:(i+1)*k]); cut=seg.find('\n',int(len(seg)*rnd.random()*.8)); cut=max(cut,0)
        parts.append(seg[:cut]+f'\nNote: the access code of vault {names[j]} is {codes[j]}.\n'+seg[cut:])
    q=''.join(parts)+'\n\nThe text above mentions ten vaults. List the access code of each vault, one per line, as "Name: code", in alphabetical order. Output only the list.'
    return tuple(build_finalized_token_ids(a.architecture.model_path,[{'role':'user','content':q}])),dict(zip(names,codes))
def greedy(a,c,first,n):
    out=[first]; ts=[]
    while len(out)<n and out[-1] not in a.eos_token_ids:
        t=time.perf_counter(); out.append(step(a,c,[out[-1]],ForwardMode.DECODE).argmax().item()); ts.append((time.perf_counter()-t)*1e3)
    return out,ts
if __name__=='__main__':
    bits,n=int(sys.argv[1]),int(sys.argv[2]); w=600<<20
    a=loadk((w>>20)+int(n*1.15*(32 if bits==16 else 9)/1024)+40,kv_bits=bits); b=a.executor.cache_backend
    P,ans=prompt(a,n); c=b.get(b.create('s'),'s'); print('bits',bits,'prompt',len(P),'cap',b.num_pages*16,flush=True)
    t=time.perf_counter()
    for i in range(0,len(P),1024): l=step(a,c,list(P[i:i+1024]),ForwardMode.PREFILL)
    print('prefill s %.1f'%(time.perf_counter()-t),flush=True)
    arr={'g%d'%i:b.kv_pages[i][mx.array(c.block_table)] for i in range(48) if i not in b.window_layers}
    arr|={'w%d'%i:b.kv_pages[i][mx.array(c.window_table)] for i in b.window_layers}
    arr|={'c%d_%d'%k:v.value() for k,v in c.conv_states.items()}; arr['last']=l
    if False: mx.save_safetensors(OUT+f'state_{bits}_{n}.safetensors',arr); json.dump([list(P),ans,c.window_base],open(OUT+f'state_{bits}_{n}.json','w'))
    o,ts=greedy(a,c,l.argmax().item(),int(sys.argv[3])); txt=a.tokenizer.decode(o); print('found',sum(v in txt for v in ans.values()),'/10','decode ms %.2f'%st.median(ts[2:])); print('tokens',len(o),'ended',o[-1] in a.eos_token_ids); print(txt[:600],'\n[...]\n',txt[-900:]); print('hash',hash(tuple(o)))
