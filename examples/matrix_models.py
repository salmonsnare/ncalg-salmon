"""Matrix models: Catalan moments, KMS states, birth-death, GKSL, Ohya entropy, and low-order Moyal products."""

import numpy as np, sympy as sp, itertools, math
from ncalg.representations import expm
res=[]
def rep(name,ok,extra=""):
    res.append((name,bool(ok),extra)); print(("PASS " if ok else "FAIL "),name,extra)

# Catalan numbers from a truncated shift matrix.
N=60
S=np.zeros((N,N)); 
for n in range(N-1): S[n+1,n]=1   # S e_n = e_{n+1}
Sd=S.T
X=S+Sd
e0=np.zeros(N); e0[0]=1
cat=lambda n: math.comb(2*n,n)//(n+1)
ok=True
for n in range(0,12):
    m=e0@np.linalg.matrix_power(X,2*n)@e0
    ok&= abs(m-cat(n))<1e-6
    ok&= abs(e0@np.linalg.matrix_power(X,2*n+1)@e0)<1e-9
rep("N1 Toeplitz vacuum moments of S+S* = Catalan (n<=11), odd=0",ok)
rep("N1b S*S=1 on truncation (except last), SS* = 1-|e0><e0|", np.allclose((Sd@S)[:N-1,:N-1],np.eye(N-1)) and np.allclose((S@Sd)[1:,1:],np.eye(N-1)) )
# semicircle integral
def semicircle_even(n):
    # x = 2 cos t turns the radius-2 moment into a Wallis integral.
    from fractions import Fraction
    wallis = lambda m: Fraction(math.comb(2 * m, m), 4**m)
    return Fraction(2 ** (2 * n + 1)) * (wallis(n) - wallis(n + 1))
ok=True
for n in range(0,9):
    ok &= semicircle_even(n) == cat(n)
rep("N2 semicircle radius 2 moments = Catalan n<=8",ok)
# Catalan recursion
C=[1]
for n in range(1,12): C.append(sum(C[i]*C[n-1-i] for i in range(n)))
rep("N3 Catalan recursion",all(C[n]==cat(n) for n in range(12)))

# 2 KMS numeric independent, incl. negative controls
rng=np.random.default_rng(1)
def herm(n):
    A=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n)); return (A+A.conj().T)/2
ok=True; neg=True
for trial in range(20):
    n=3; H=herm(n); beta=rng.uniform(0.2,2)
    rho=expm(-beta*H); rho/=np.trace(rho)
    A=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n)); B=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n))
    aB=expm(-beta*H)@B@expm(beta*H)     # alpha_{i beta}(B)
    lhs=np.trace(rho@A@aB); rhs=np.trace(rho@B@A)
    ok&=abs(lhs-rhs)<1e-9
    # negative control: wrong sign alpha_{-i beta}
    aBw=expm(beta*H)@B@expm(-beta*H)
    neg&= abs(np.trace(rho@A@aBw)-rhs)>1e-6
    # non-Gibbs state fails
    sig=herm(n)@herm(n).conj().T; sig/=np.trace(sig)
rep("K1 Gibbs state satisfies phi(A alpha_{i beta}(B))=phi(BA) (random 3x3, 20 trials)",ok)
rep("K2 wrong-sign control fails (checks test is sensitive)",neg)
# KMS for a fixed 2 by 2 Hamiltonian.
H=np.array([[1,.5],[.5,2]]); A=np.array([[0,1],[1,0]],complex); B=np.array([[0,-1j],[1j,1]])
for beta in (0.3,1.0,2.7):
    rho=expm(-beta*H); rho/=np.trace(rho)
    aB=expm(-beta*H)@B@expm(beta*H)
    rep(f"K3 example beta={beta}",abs(np.trace(rho@A@aB)-np.trace(rho@B@A))<1e-12)
# modular: rho A rho^-1 = alpha_{i beta}(A)
rho=expm(-1.0*H); Z=np.trace(rho); rho=rho/Z
rep("K4 rho A rho^{-1} = e^{-bH}Ae^{bH}",np.allclose(rho@A@np.linalg.inv(rho),expm(-H)@A@expm(H)))

# 3 Doi-Peliti birth-death
lam,mu=2.0,3.0; M=80
a=np.zeros((M,M)); ad=np.zeros((M,M))
for n in range(M):
    if n>=1: a[n-1,n]=n
    if n+1<M: ad[n+1,n]=1
I=np.eye(M)
L=lam*(ad-I)@ad@a+mu*(I-ad)@a
# direct master equation matrix
Mm=np.zeros((M,M))
for n in range(M):
    Mm[n,n]-= (lam+mu)*n
    if n>=1: Mm[n,n-1]+=lam*(n-1)
    if n+1<M: Mm[n,n+1]+=mu*(n+1)
rep("D1 L equals master matrix away from cutoff",np.allclose(L[:M-2,:M-2],Mm[:M-2,:M-2]))
# mean and extinction probability vs closed form (n0=1), supercritical lam<mu here (subcritical) use both
for lam_,mu_ in [(0.7,1.0),(1.0,0.7)]:
    Lm=np.zeros((M,M))
    for n in range(M):
        Lm[n,n]-= (lam_+mu_)*n
        if n>=1: Lm[n,n-1]+=lam_*(n-1)
        if n+1<M: Lm[n,n+1]+=mu_*(n+1)
    t=1.3; p0=np.zeros(M); p0[1]=1
    pt=expm(t*Lm)@p0
    r=lam_-mu_
    ext=mu_*(np.exp(r*t)-1)/(lam_*np.exp(r*t)-mu_)
    mean=np.exp(r*t)
    rep(f"D2 lam={lam_},mu={mu_}: P0(t) closed form & mean e^((lam-mu)t)",abs(pt[0]-ext)<1e-8 and abs(np.arange(M)@pt-mean)<1e-6, f"P0={pt[0]:.6f} vs {ext:.6f}")
# generating function PDE
x,t_,l,m=sp.symbols('x t l m',positive=True)
G=(m*(1-x)-(m-l*x)*sp.exp(-(l-m)*t_))/(l*(1-x)-(m-l*x)*sp.exp(-(l-m)*t_))
pde=sp.diff(G,t_)-(l*x*(x-1)+m*(1-x))*sp.diff(G,x)
rep("D3 closed-form G(x,t) solves dG/dt=(l x(x-1)+m(1-x))dG/dx",sp.simplify(pde.subs({l:sp.Rational(7,10),m:1,x:sp.Rational(1,3),t_:sp.Rational(13,10)}))==0 and sp.simplify(pde.subs({l:2,m:sp.Rational(3,2),x:sp.Rational(1,5),t_:sp.Rational(1,2)}))==0)
rep("D4 CCR [a,a+]=1 away from cutoff, Doi rep",np.allclose((a@ad-ad@a)[:M-1,:M-1],np.eye(M-1)))

# 4 GKSL amplitude damping: Choi PSD, TP, Kraus, generic GKSL form
g=0.8
sm=np.array([[0,0],[1,0]],complex)  # |g><e|, basis (e,g)
Nn=sm.conj().T@sm
def Lsup(H,Ls,gam):
    # vec column-stacking: vec(AXB)= (B^T kron A) vec X
    I2=np.eye(2); Sup=-1j*(np.kron(I2,H)-np.kron(H.T,I2))
    for Lk,gk in zip(Ls,gam):
        LdL=Lk.conj().T@Lk
        Sup+=gk*(np.kron(Lk.conj(),Lk)-0.5*np.kron(I2,LdL)-0.5*np.kron(LdL.T,I2))
    return Sup
Sup=Lsup(np.zeros((2,2)),[sm],[g])
rho=np.array([[0.4,1/7],[1/7,0.6]],complex)
out=(Sup@rho.reshape(-1,order='F')).reshape(2,2,order='F')
direct=g*(sm@rho@sm.conj().T-0.5*(Nn@rho+rho@Nn))
rep("G1 superoperator form = direct form",np.allclose(out,direct))
ok=True
for t in (0.1,0.7,3.0):
    Phi=expm(t*Sup)
    # Choi: sum_ij |i><j| ⊗ Phi(|i><j|)
    Ch=np.zeros((4,4),complex)
    for i in range(2):
        for j in range(2):
            E=np.zeros((2,2),complex); E[i,j]=1
            PE=(Phi@E.reshape(-1,order='F')).reshape(2,2,order='F')
            Ch+=np.kron(E,PE)
    ev=np.linalg.eigvalsh((Ch+Ch.conj().T)/2)
    ok&= ev.min()>-1e-12
    # Kraus closed form
    p=1-np.exp(-g*t); E0=np.diag([np.exp(-g*t/2),1]); 
    kr=E0@rho@E0.conj().T+p*rho[0,0]*np.diag([0,1])
    ok&= np.allclose((Phi@rho.reshape(-1,order='F')).reshape(2,2,order='F'),kr)
rep("G2 exp(tL) is CP (Choi PSD) and equals the Kraus channel for t=0.1,0.7,3",ok)
# GKSL negative control: a "generator" with negative rate is not CP
Sup2=Lsup(np.zeros((2,2)),[sm],[-g]); Phi=expm(0.5*Sup2)
Ch=np.zeros((4,4),complex)
for i in range(2):
    for j in range(2):
        E=np.zeros((2,2),complex); E[i,j]=1
        PE=(Phi@E.reshape(-1,order='F')).reshape(2,2,order='F'); Ch+=np.kron(E,PE)
rep("G3 negative-rate control is not CP (test sensitive)",np.linalg.eigvalsh((Ch+Ch.conj().T)/2).min()<-1e-3)

# 5 Ohya mutual entropy full-matrix for BSC
def S_rel(r,s):
    wr,vr=np.linalg.eigh(r); ws,vs=np.linalg.eigh(s)
    lr=vr@np.diag(np.where(wr>1e-15,np.log(np.where(wr>1e-15,wr,1)),0))@vr.conj().T
    # log sigma (support must contain)
    ls=vs@np.diag(np.log(ws))@vs.conj().T
    return np.real(np.trace(r@lr)-np.trace(r@ls))
for p,q in [(.5,.25),(1/3,.2),(.6,.5),(.3,.1)]:
    E0=np.diag([1,0]).astype(float);E1=np.diag([0,1]).astype(float)
    Lam=lambda E: np.diag([(1-q)*E[0,0]+q*E[1,1], q*E[0,0]+(1-q)*E[1,1]])
    rho=p*E0+(1-p)*E1
    sE=p*np.kron(E0,Lam(E0))+(1-p)*np.kron(E1,Lam(E1))
    s0=np.kron(rho,Lam(rho))
    I_=S_rel(sE,s0)
    h=lambda z:-z*np.log(z)-(1-z)*np.log(1-z)
    r=(1-q)*p+q*(1-p)
    rep(f"O1 full-matrix Ohya I(p={p:.3f},q={q})=H(Y)-H(Y|X)",abs(I_-(h(r)-h(q)))<1e-10,f"{I_:.6f}")
rep("O2 value log(3^{3/4}/2)=0.1308",abs(0.75*np.log(3)-np.log(2)-0.130813)<1e-5)
# identity channel I = S(rho)
p=1/3; E0=np.diag([1,0.]);E1=np.diag([0,1.]); rho=p*E0+(1-p)*E1
sE=p*np.kron(E0,E0)+(1-p)*np.kron(E1,E1)
rep("O3 identity channel: I=S(rho)",abs(S_rel(sE,np.kron(rho,rho))-(-p*np.log(p)-(1-p)*np.log(1-p)))<1e-10)
# Ohya with non-commutative input: check sup over decompositions for rho=I/2 identity channel: any decomposition into orthogonal pure states gives log 2
th=0.7; v0=np.array([np.cos(th),np.sin(th)]);v1=np.array([-np.sin(th),np.cos(th)])
P0=np.outer(v0,v0);P1=np.outer(v1,v1); rho=0.5*np.eye(2)
sE=0.5*np.kron(P0,P0)+0.5*np.kron(P1,P1)
rep("O4 rho=I/2 identity: I=log2 for rotated decomposition",abs(S_rel(sE,np.kron(rho,rho))-np.log(2))<1e-10)

# 6 Moyal products via an independent implementation (sympy; double sum of mixed derivatives)
u,v,hb=sp.symbols('u v hbar'); I=sp.I
def star(f,g,kind='M',order=8):
    res=0
    for n in range(order+1):
        for k in range(n+1):
            # general bidifferential: coefficients per (dv<- du->)^(n-k) and (du<- dv->)^k
            if kind=='M': ca=I*hb/2; cb=-I*hb/2
            if kind=='N': ca=I*hb; cb=0
            if kind=='A': ca=0; cb=-I*hb
            cf=ca**(n-k)*cb**k/(sp.factorial(n-k)*sp.factorial(k))
            if cf==0: continue
            res+=cf*sp.diff(f,v,n-k,u,k)*sp.diff(g,u,n-k,v,k)
    return sp.expand(res)
for kind in 'NAM':
    rep(f"M1 [u,v]_{kind} = -i hbar",sp.simplify(star(u,v,kind)-star(v,u,kind)+I*hb)==0)
# associativity on polynomials
f=u**2*v+u; g_=v**2*u+v**2; h_=u*v**2+u**3
for kind in 'NAM':
    rep(f"M2 associativity {kind}",sp.simplify(star(star(f,g_,kind),h_,kind)-star(f,star(g_,h_,kind),kind))==0)
# commutator u^2,v^2 vs -iħ{.,.}
c=sp.expand(star(u**2,v**2)-star(v**2,u**2))
rep("M3 (u^2*v^2-v^2*u^2)/(i hbar) = -4uv exactly",sp.simplify(c/(I*hb)+4*u*v)==0)
# intertwiner T=exp(c du dv), c=-i hb/2: N -> M
def T(f,c):
    res=0
    for n in range(0,8): res+=c**n/sp.factorial(n)*sp.diff(f,u,n,v,n)
    return sp.expand(res)
cc=-I*hb/2
f1=u**2*v+3*u*v**2; g1=u*v**3+v
lhs=T(star(f1,g1,'N'),cc); rhs=star(T(f1,cc),T(g1,cc),'M')
rep("M4 exp(-(i hbar/2) du dv) intertwines normal-order product with Moyal",sp.simplify(lhs-rhs)==0)
# inverse Moyal: *_0 f g = f exp(-(i hbar/2)(Dv<- Du'-> ...)) with D=dv, D'=du using * (Moyal) inside
def inv_moyal(f,g,sign=-1,order=6):
    res=0
    D=lambda F:sp.diff(F,v); Dp=lambda F:sp.diff(F,u)
    for n in range(order+1):
        for k in range(n+1):
            ca=sign*I*hb/2; cb=-sign*I*hb/2
            cf=ca**(n-k)*cb**k/(sp.factorial(n-k)*sp.factorial(k))
            term=star(sp.diff(f,v,n-k,u,k),sp.diff(g,u,n-k,v,k),'M')
            res+=cf*term
    return sp.expand(res)
rep("M5 inverse Moyal with coefficient -i hbar/2 gives commutative product",sp.simplify(inv_moyal(f1,g1,-1)-sp.expand(f1*g1))==0)
rep("M5b coefficient +i hbar/2 does NOT",sp.simplify(inv_moyal(u,v,+1)-u*v)!=0)
# D definitions: D=-(1/(i hb)) ad(u)=d_v ; D'=(1/(i hb)) ad(v)=d_u
ad=lambda a,fn: sp.expand(star(a,fn)-star(fn,a))
ff=u**3*v**2+u*v
rep("M6 D=-(1/(i hb))ad(u)=d_v, D'=(1/(i hb))ad(v)=d_u",sp.simplify(-ad(u,ff)/(I*hb)-sp.diff(ff,v))==0 and sp.simplify(ad(v,ff)/(I*hb)-sp.diff(ff,u))==0)
# translation generator
a_,b_=sp.symbols('a b')
gen=(b_*I*u-a_*I*v)/hb
rep("M7 ad((1/hb)(b i u - a i v)) = a d_u + b d_v",sp.simplify(ad(gen,ff)-(a_*sp.diff(ff,u)+b_*sp.diff(ff,v)))==0)
# Adjoint action of a quadratic form on (u, v).
aa,bb,cc_=sp.symbols('a b c')
Q=aa*u**2+bb*v**2+2*cc_*u*v
Qg=I/(2*hb)*Q
r1=sp.simplify(ad(Qg,u)-(-cc_*u-bb*v)); r2=sp.simplify(ad(Qg,v)-(aa*u+cc_*v))
rep("M8 ad(i/(2hb) Q)(u,v)^T=[[-c,-b],[a,c]](u,v)^T",r1==0 and r2==0)
rep("M8b transpose is NOT the action",sp.simplify(ad(Qg,u)-(-cc_*u+aa*v))!=0)
# iota
print("moyal ι: u*v ->",sp.expand(star(v,u)))
# const term of e^{l uv} * e^{m uv} Moyal: compute series coefficient via truncated sums
l_,m_=sp.symbols('l m')
def expuv(lmb,K): return sum((lmb*u*v)**k/sp.factorial(k) for k in range(K+1))
K=5
prod=star(expuv(l_,K),expuv(m_,K),'M',order=2*K)
const=sp.expand(prod.subs({u:0,v:0}))
print("const term of partial-sum product (K=5, Moyal):",sp.factor(const))
ser=sum((-(hb**2)/4*l_*m_)**k for k in range(K+1))  # guess 1/(1+hb^2 l m/4)
print("matches geometric guess sum (-(hb^2/4) l m)^k up to deg:", sp.simplify(sp.expand(const)-sp.expand(ser)).as_poly(l_,m_).total_degree() if sp.simplify(sp.expand(const)-sp.expand(ser))!=0 else 0)
print(sp.expand(const - ser))
