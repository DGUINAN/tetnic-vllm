import sys, re, ast, torch
src = open('vllm/v1/attention/backends/flash_attn_v100.py').read()
m = re.search(r'^def split_uniform_decode\(.*?^def int8_decode_rows', src, re.S | re.M)
ns = {'torch': torch}
exec(m.group(0).rsplit('\ndef int8_decode_rows', 1)[0], ns)
f = ns['split_uniform_decode']
def ref(q, n, sl, piece=8):
    starts=[0]; cuts=[]; idx=[]
    for r in range(n):
        for a in range(0,q,piece):
            b=min(a+piece,q); starts.append(starts[-1]+b-a); cuts.append(sl[r]-(q-b)); idx.append(r)
    return starts,cuts,idx
d=torch.device('cuda')
bad=0
for q in (9,10,12,15,16):
  for n in (1,2,3,4):
    sl=torch.tensor([1000+7*i for i in range(n)],dtype=torch.int32,device=d)
    bt=torch.arange(n*5,dtype=torch.int32,device=d).view(n,5)
    out={}
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        a,b,c=f(bt,sl,n,q)
        out['a'],out['b'],out['c']=a,b,c
    g.replay(); torch.cuda.synchronize()
    st,cu,idx=ref(q,n,sl.tolist())
    ok=out['c'].tolist()==st and out['b'].tolist()==cu and out['a'].tolist()==[bt[i].tolist() for i in idx] and out['c'].dtype==torch.int32
    if not ok: bad+=1; print('MISMATCH',q,n,out['c'].tolist(),st,out['b'].tolist(),cu)
print('CAPTURE_OK' if not bad else 'FAILED bad=%d'%bad)
