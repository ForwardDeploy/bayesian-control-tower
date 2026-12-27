"""REFERENCE PROTOTYPE, not production code. See BUILD_PLAN.md.

Latent-factor evidence model: checks in the same family share a hidden blind-spot factor.
Run:  uv run --with numpy --with scipy python docs/prototype_core.py
"""
import numpy as np
from scipy.special import ndtr, ndtri
from dataclasses import dataclass
X,W=np.polynomial.hermite_e.hermegauss(41); W=W/W.sum()
GRID=np.linspace(0,.95,20)
@dataclass
class Model:
    names:list; fam:list; prior:float; ppass:np.ndarray   # ppass[y,i]=P(pass|y)
    w:dict                                                 # family -> posterior weights over GRID
    def _lik_f(s,y,idx,z,rho):
        t=ndtri(s.ppass[y,idx]); a=np.clip(ndtr((t[None]-np.sqrt(rho)*X[:,None])/np.sqrt(1-rho)),1e-12,1-1e-12)
        return a,(W@np.exp(np.log(np.where(z[:,None,:],a[None],1-a[None])).sum(2)).T)
    def lik(s,Z):                                          # Z: n x M in {0,1,-1 missing}
        Z=np.atleast_2d(Z); out=np.ones((len(Z),2))
        for f in dict.fromkeys(s.fam):
            idx=[i for i,g in enumerate(s.fam) if g==f]
            pat,inv=np.unique(Z[:,idx],axis=0,return_inverse=True); inv=inv.ravel()
            for r,p in enumerate(pat):
                k=[j for j in range(len(idx)) if p[j]>=0]
                if not k: continue
                for y in (0,1):
                    ii=[idx[j] for j in k]; zz=p[k][None]==1
                    out[inv==r,y]*=sum(wt*s._lik_f(y,ii,zz,rh)[1][0] for rh,wt in zip(GRID,s.w[f]) if wt>1e-6)
        return out
    def p(s,Z):
        L=s.lik(Z); a=s.prior*L[:,1]; return a/(a+(1-s.prior)*L[:,0])
def fit(y,Z,names,fam,indep=False):
    y=y.astype(bool); pp=np.empty((2,Z.shape[1]))
    for c in (0,1):
        q=Z[y==bool(c)]; pp[c]=((q==1).sum(0)+1)/((q>=0).sum(0)+2)
    m=Model(names,fam,(y.sum()+1)/(len(y)+2),pp,{})
    for f in dict.fromkeys(fam):
        idx=[i for i,g in enumerate(fam) if g==f]
        if indep or len(idx)==1: m.w[f]=np.eye(len(GRID))[0]; continue
        ll=np.zeros(len(GRID))
        for g,rh in enumerate(GRID):
            for c in (0,1):
                q=Z[y==bool(c)][:,idx]; pat,n=np.unique(q,axis=0,return_counts=True)
                for r,cnt in zip(pat,n):
                    k=[j for j in range(len(idx)) if r[j]>=0]
                    if k: ll[g]+=cnt*np.log(m._lik_f(c,[idx[j] for j in k],r[k][None]==1,rh)[1][0])
        w=np.exp(ll-ll.max()); m.w[f]=w/w.sum()
    return m
def eff_votes(y,Z):
    e=(Z!=y[:,None].astype(int)).astype(float); c=np.corrcoef(e.T); M=len(c); r=(c.sum()-M)/(M*(M-1)); return M/(1+(M-1)*r),r
def decide(m,z,bad,human,miss,check):
    """one-step lookahead. z: length-M array, -1 = not yet run"""
    term=lambda p:np.minimum(np.minimum((1-p)*bad,human),p*miss)
    p=m.p(z)[0]; L={"ACT":(1-p)*bad,"ESCALATE":human,"STOP":p*miss}
    for i,nm in enumerate(m.names):
        if z[i]>=0 or nm not in check: continue
        z1,z0=z.copy(),z.copy(); z1[i]=1; z0[i]=0
        base=m.lik(z)[0]; l1=m.lik(z1)[0]; pr=np.array([1-m.prior,m.prior])
        pp=(pr*l1).sum()/(pr*base).sum()
        L["CHECK:"+nm]=check[nm]+pp*term(m.p(z1)[0])+(1-pp)*term(m.p(z0)[0])
    return min(L,key=L.get),float(p),{k:round(float(v),3) for k,v in L.items()}
def demo_model(rho):
    names=["rev_a","rev_b","rev_c","tests"]; fam=["llm"]*3+["tool"]
    w=np.zeros(len(GRID)); w[np.argmin(abs(GRID-rho))]=1
    return Model(names,fam,.6,np.array([[.25,.25,.25,.05],[.85,.85,.85,.95]]),{"llm":w,"tool":np.eye(len(GRID))[0]})
# ---- generators
r=np.random.default_rng(0)
def gen(n,rho,M=5,se=.85,sp=.75,prior=.6):
    y=r.random(n)<prior; z=np.sqrt(rho)*r.standard_normal((n,1))+np.sqrt(1-rho)*r.standard_normal((n,M))
    return y,(z<np.where(y,ndtri(se),ndtri(1-sp))[:,None]).astype(int)
def gen_copy(n,c,M=5,se=.85,sp=.75,prior=.6):     # misspecified: reviewers copy one shared verdict w.p. c
    y=r.random(n)<prior; p=np.where(y,se,1-sp)[:,None]; s=r.random((n,1))<p; o=r.random((n,M))<p
    return y,np.where(r.random((n,M))<c,s,o).astype(int)
if __name__=="__main__":
    ck={"rev_a":.2,"rev_b":.2,"rev_c":.2,"tests":1.}
    for rho in (0.,.6): print("three reviewers pass, rho",rho,decide(demo_model(rho),np.array([1,1,1,-1]),50.,5.,10.,ck))
    BAD,CHK=50.,2.; N=["r%d"%i for i in range(5)]; F=["llm"]*5
    def cost(y,p):
        act=(1-p)*BAD<CHK; return np.where(act,np.where(y,0,BAD),CHK).mean()/CHK*100
    for lab,g,a in [("indep",gen,0.),("factor .3",gen,.3),("factor .6",gen,.6),("copy .4",gen_copy,.4),("copy .7",gen_copy,.7)]:
        yt,Zt=g(60000,a); ev,rb=eff_votes(yt,Zt); res=[]
        for _ in range(40):
            y,Z=g(200,a); res.append((cost(yt,fit(y,Z,N,F,True).p(Zt)),cost(yt,fit(y,Z,N,F).p(Zt))))
        res=np.array(res); print(f"{lab:10s} err-corr {rb:.2f} eff votes {ev:.1f} | check-all 100 | independent {res[:,0].mean():.0f}±{res[:,0].std():.0f} | factor {res[:,1].mean():.0f}±{res[:,1].std():.0f}")
