"""CPU prototype of parallel-in-time gdn_prefill (numerics only, no timing). Run from the project root."""
import sys, math, time
sys.path.insert(0,'.')
import torch, torch.nn.functional as F
from gdnbench import reference as R
torch.set_grad_enabled(False)
H,D=16,128
bf=lambda x:x.to(torch.bfloat16).to(x.dtype)
idf=lambda x:x

def chunked(q,k,v,g,beta,S0=None,C=64,rd=idf):
    """reference.delta_rule_chunked with an initial state, chunk C, optional rounding rd of every matmul operand"""
    B,T,_,_=q.shape; Dv=v.shape[-1]
    q,k,v=(x.transpose(1,2) for x in (q,k,v)); g,beta=(x.transpose(1,2) for x in (g,beta))
    pad=(C-T%C)%C
    q,k,v=(F.pad(x,(0,0,0,pad)) for x in (q,k,v)); g,beta=(F.pad(x,(0,pad)) for x in (g,beta)); n=(T+pad)//C
    vb=(v*beta[...,None]).view(B,H,n,C,Dv); kb=(k*beta[...,None]).view(B,H,n,C,D)
    q,k=q.view(B,H,n,C,D),k.view(B,H,n,C,D); gc=g.view(B,H,n,C).cumsum(-1)
    up=torch.ones(C,C,dtype=torch.bool).triu(1)
    dec=(gc[...,:,None]-gc[...,None,:]).masked_fill(up,float('-inf')).exp()
    A=(rd(kb)@rd(k).transpose(-1,-2))*dec; at=(rd(q)@rd(k).transpose(-1,-2))*dec
    u=torch.linalg.solve_triangular(A,vb,upper=False,unitriangular=True)
    w=torch.linalg.solve_triangular(A,kb*gc.exp()[...,None],upper=False,unitriangular=True)
    S=torch.zeros(B,H,D,Dv,dtype=q.dtype) if S0 is None else S0.clone()
    o=torch.empty(B,H,n,C,Dv,dtype=q.dtype)
    qd=q*gc.exp()[...,None]; kd=k*(gc[...,-1:]-gc).exp()[...,None]; cd=gc[...,-1].exp()[...,None,None]
    for i in range(n):
        vn=u[:,:,i]-rd(w[:,:,i])@rd(S)
        o[:,:,i]=rd(qd[:,:,i])@rd(S)+rd(at[:,:,i])@rd(vn)
        S=S*cd[:,:,i]+rd(kd[:,:,i]).transpose(-1,-2)@rd(vn)
    return o.view(B,H,n*C,Dv)[:,:,:T].transpose(1,2),S

def pit(q,k,v,g,beta,P,rd=idf):
    """P pieces, each run from scratch (independent = parallel), then stitched"""
    B,T=q.shape[:2]; L=math.ceil(T/P/64)*64; outs=[];S=None;norms=[]
    for p in range(P):
        s=slice(p*L,min((p+1)*L,T))
        if s.start>=T: break
        if p==0: o,S=chunked(q[:,s],k[:,s],v[:,s],g[:,s],beta[:,s],rd=rd); outs.append(o); continue
        vv=torch.cat([v[:,s],torch.zeros_like(v[:,s])],-1)
        I=torch.eye(D,dtype=q.dtype).expand(B,H,D,D)
        o,F_=chunked(q[:,s],k[:,s],vv,g[:,s],beta[:,s],S0=torch.cat([torch.zeros_like(I),I],-1),rd=rd)
        Phi=F_[...,D:]; Psi=o[...,D:]; norms.append(torch.linalg.matrix_norm(Phi,2).max().item())
        outs.append(o[...,:D]+(rd(Psi.transpose(1,2))@rd(S)).transpose(1,2))
        S=F_[...,:D]+rd(Phi)@rd(S)
    return torch.cat(outs,1),S,norms

def err(a,b):
    d=(a.double()-b.double()); return f"{(d.norm()/b.double().norm()).item():.1e}/{(d.abs().max()/b.double().abs().max()).item():.1e}"
def inputs(T,kind,seed=0):
    gen=torch.Generator().manual_seed(seed); rn=lambda *s,sc=1.: (torch.randn(*s,generator=gen)*sc).to(torch.bfloat16)
    qkv=F.silu(rn(1,T,6144,sc=1.5)); a,b=rn(1,T,H),rn(1,T,H)
    A=torch.rand(H,generator=gen).mul(16).clamp(min=.1).log(); dt=torch.exp(torch.rand(H,generator=gen)*(math.log(.1)-math.log(.001))+math.log(.001)); dtb=dt+torch.log(-torch.expm1(-dt))
    if kind=='long memory (no decay)': A=A*0-30.; 
    if kind=='no decay, beta~1': A=A*0-30.; b=b*0+8
    if kind=='no decay, beta tiny': A=A*0-30.; b=b*0-6
    if kind=='nearly identical keys': A=A*0-30.; qkv[:,:,2048:4096]=qkv[:,:1,2048:4096]+qkv[:,:,2048:4096]*.03
    if kind=='wide dynamic range': qkv=qkv*torch.exp(torch.randn(1,T,1,generator=gen)*2).to(torch.bfloat16)
    return qkv,a,b,A,dtb
print("limits o 1.5e-2/3e-2  S 1.5e-2/2.5e-2;  each cell relL2/max")
for T in (4096,1000,37):
  for kind in ('random (bench-like)','long memory (no decay)','no decay, beta~1','no decay, beta tiny','nearly identical keys','wide dynamic range'):
    q,k,v,g,be=R.prepare(*inputs(T,kind))
    qd,kd_,vd,gd,bd=(x.double() for x in (q,k,v,g,be))
    # fp64 truth: sequential recurrence (per token), written out in fp64
    S=torch.zeros(1,H,D,D,dtype=torch.float64); ot=torch.empty(1,T,H,D,dtype=torch.float64)
    for t in range(T):
        S=S*gd[:,t].exp()[...,None,None]; de=(vd[:,t]-torch.einsum('bhkv,bhk->bhv',S,kd_[:,t]))*bd[:,t,:,None]
        S=S+kd_[:,t,:,:,None]*de[:,:,None,:]; ot[:,t]=torch.einsum('bhkv,bhk->bhv',S,qd[:,t])
    ro,rS=R.delta_rule_chunked(q,k,v,g,be)
    print(f"\nT={T} {kind}\n   reference fp32        o {err(ro,ot)}  S {err(rS,S)}")
    o64,S64,_=pit(qd,kd_,vd,gd,bd,4); print(f"   pit P=4 fp64          o {err(o64,ot)}  S {err(S64,S)}")
    for P in ((2,4,8,16) if T>1000 else (4,)):
        o,S2,n=pit(q,k,v,g,be,P); print(f"   pit P={P:<2} fp32 vs ref   o {err(o,ro)}  S {err(S2,rS)}  max|Phi| {max(n) if n else 0:.1e}")
    ob,Sb=chunked(q,k,v,g,be,rd=bf); print(f"   bf16 chunk64  vs ref  o {err(ob,ro)}  S {err(Sb,rS)}")
    o,S2,n=pit(q,k,v,g,be,4,rd=bf); print(f"   bf16 pit P=4  vs ref  o {err(o,ro)}  S {err(S2,rS)}",flush=True)
