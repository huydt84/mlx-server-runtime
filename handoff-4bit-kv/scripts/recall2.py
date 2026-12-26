import sys; sys.path[:0]=['/private/tmp/claude-501/s/424900480811/scratchpad/kv']
import real
from real import *
bits,n,seed,gen=map(int,sys.argv[1:5]); w=600<<20
a=loadk((w>>20)+int(n*1.15*(32 if bits==16 else 9)/1024)+60,kv_bits=bits); b=a.executor.cache_backend; ex=a.executor
P,ans=prompt(a,n,seed); c=b.get(b.create('s'),'s'); print('bits',bits,'seed',seed,'prompt',len(P),flush=True)
for i in range(0,len(P),1024): last=step(a,c,list(P[i:i+1024]),ForwardMode.PREFILL)
enc=lambda s:a.tokenizer.encode(s,add_special_tokens=False)
toks=[];spans={}
for k,v in ans.items():
    toks+=enc(f'Note: the access code of vault {k} is '); d=enc(v); spans[k]=(len(toks),len(d)); toks+=d+enc('.\n')
size=c.size(); r=b.reserve_batch((c,),(len(toks),))
fb=ForwardBatch(ForwardMode.PREFILL,(len(toks),),(size,),'causal',ex.attention_backend.contexts(r,ForwardMode.PREFILL))
lg=ex.model(mx.array([toks]),None,fb)[0]; mx.eval(lg); r.abort(); assert c.size()==size and lg.shape[0]==len(toks),(lg.shape,c.size(),size)
lp=lg.astype(mx.float32); lp=lp-mx.logsumexp(lp,axis=-1,keepdims=True); good=0; nl=[]
for k,(s,m) in spans.items():
    pr=lp[s-1:s+m-1]; t=mx.array(toks[s:s+m]); good+=bool((pr.argmax(-1)==t).all().item()); nl.append(-mx.take_along_axis(pr,t[:,None],-1).mean().item())
print('forced recall %d/10  nats per code token %.4f  worst %.3f'%(good,sum(nl)/10,max(nl)),flush=True)
o,ts=greedy(a,c,last.argmax().item(),gen); txt=a.tokenizer.decode(o); g=[tuple(o[i:i+20]) for i in range(len(o)-19)]
print('generated found %d/10  tokens %d  ended %s  distinct 20-grams %.2f  decode ms %.2f'%(sum(v in txt for v in ans.values()),len(o),o[-1] in a.eos_token_ids,len(set(g))/max(len(g),1),st.median(ts[2:]))); print('START',txt[:250].replace('\n','|')); print('END',txt[-250:].replace('\n','|'))
