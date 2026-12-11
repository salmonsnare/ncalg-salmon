"""Closed forms of the harmonic-oscillator Wigner functions and a truncated KMS identity."""

import sympy as sp, numpy as np
from ncalg.representations import expm
q,p,y=sp.symbols('q p y',real=True); hb=sp.symbols('hbar',positive=True)
psi0=(1/(sp.pi*hb))**sp.Rational(1,4)*sp.exp(-q**2/(2*hb))
psi1=sp.sqrt(2/hb)*q*psi0
def W(psi):
    integrand=sp.conjugate(psi.subs(q,q+y))*psi.subs(q,q-y)*sp.exp(2*sp.I*p*y/hb)
    return sp.simplify(sp.integrate(sp.expand(integrand),(y,-sp.oo,sp.oo))/(sp.pi*hb))
W0=W(psi0); W1=W(psi1)
print(W0); print(sp.simplify(W1), sp.simplify(W1.subs({q:0,p:0})))
print("norm W1:",sp.simplify(sp.integrate(sp.integrate(W1,(q,-sp.oo,sp.oo)),(p,-sp.oo,sp.oo))))
# thermal KMS for oscillator
N=120; w=1.3; beta=0.9
a=np.diag(np.sqrt(np.arange(1,N)),1); ad=a.T
H=w*ad@a
rho=expm(-beta*H); rho/=np.trace(rho)
nbar=1/(np.exp(beta*w)-1)
print("nbar:",np.trace(rho@ad@a),nbar)
# KMS: phi(a alpha_{i beta}(a†)) = phi(a† a); alpha_{ib}(B)=e^{-bH} B e^{bH}
aB=expm(-beta*H)@ad@expm(beta*H)
print(np.trace(rho@a@aB), np.trace(rho@ad@a))
