"""Three star products: normal order, anti-normal order, and the Moyal product."""
import sympy as sp
from ncalg.moyal import bidifferential, order_change, sl2_pullback
u, v, h = sp.symbols('u v hbar')
I = sp.I
c = -I*h/2
ok = True
def check(name, cond):
    global ok
    print(('PASS ' if cond else 'FAIL ') + name); ok = ok and bool(cond)

def bidiff(f, g, alpha, beta, N=8):
    return bidifferential(f, g, alpha, beta, max_order=N, left=u, right=v)


# Sample polynomials.
polys = [u, v, u*v, u**2, v**2, u**2*v, u*v**2, u**3 + 2*u*v, v**3 - u**2]
def test_pairs():
    ps = [u, v, u*v, u**2 + v, v**2 - 3*u]
    return [(f, g) for f in ps for g in ps]

# Moyal coefficients: alpha on d_u(left) d_v(right) is -i hbar/2, beta on d_v(left) d_u(right) is +i hbar/2.
moy = lambda f, g: bidiff(f, g, -I*h/2, I*h/2)
check('S1 Moyal sign: u*v - v*u = -i hbar', sp.simplify(moy(u, v) - moy(v, u) + I*h) == 0)
check('S1b the opposite bidifferential sign gives +i hbar', sp.simplify(bidiff(u, v, I*h/2, -I*h/2) - bidiff(v, u, I*h/2, -I*h/2) - I*h) == 0)

psi = lambda f, g: bidiff(f, g, 0, I*h)
check('S2 normal-order product: u*v - v*u = -i hbar', sp.simplify(psi(u, v) - psi(v, u) + I*h) == 0)
check('S2b normal order: u*v = u v (v on the right), v*u = uv + i hbar', sp.expand(psi(u, v) - u*v) == 0 and sp.expand(psi(v, u) - (u*v + I*h)) == 0)

psib = lambda f, g: bidiff(f, g, -I*h, 0)
check('S3 anti-normal product: u*v - v*u = -i hbar', sp.simplify(psib(u, v) - psib(v, u) + I*h) == 0)
check('S3b anti-normal order: v*u = v u, u*v = uv - i hbar', sp.expand(psib(v, u) - u*v) == 0 and sp.expand(psib(u, v) - (u*v - I*h)) == 0)

# The three products are intertwined by exp(c d_u d_v).
def normal_to_weyl(fn, K=6):
    return order_change(fn, -I*h/2, K, u, v)
def weyl_to_normal(fw, K=6):
    return order_change(fw, I*h/2, K, u, v)
# T(f *_N g) = T(f) *_M T(g)
okS4 = all(sp.expand(normal_to_weyl(psi(f, g)) - moy(normal_to_weyl(f), normal_to_weyl(g))) == 0 for f, g in test_pairs())
check('S4 exp((-i hbar/2) d_u d_v) carries the normal-order product to the Moyal product', okS4)
# Inverse transform.
okS4b = all(sp.expand(weyl_to_normal(moy(f, g)) - psi(weyl_to_normal(f), weyl_to_normal(g))) == 0 for f, g in test_pairs())
check('S4b exp((i hbar/2) d_u d_v) carries the Moyal product back to the normal-order product', okS4b)
# Anti-normal symbols to Weyl symbols.
def an_to_weyl(fn, K=6):
    return order_change(fn, I*h/2, K, u, v)
okS4c = all(sp.expand(an_to_weyl(psib(f, g)) - moy(an_to_weyl(f), an_to_weyl(g))) == 0 for f, g in test_pairs())
check('S4c exp((i hbar/2) d_u d_v) carries the anti-normal product to the Moyal product', okS4c)

# On polynomials the Moyal, normal-order, and anti-normal products are associative.
trip = [(u, v, u*v), (u*v, u**2, v), (u**2, u*v, v**2), (u + v, u*v, u - v)]
for name, pr in [('Moyal', moy), ('ΨDO', psi), ('Ψ̄DO', psib)]:
    check('S5 associativity of %s on 4 polynomial triples' % name, all(sp.expand(pr(pr(f, g), k) - pr(f, pr(g, k))) == 0 for f, g, k in trip))

# Affine symplectic invariance: pull back along (u, v) -> M (u, v) with det M = 1, and along translations.
a_, b_, cc_, d_ = sp.symbols('a b c d')
def subst_lin(f, M):
    return sl2_pullback(f, M, u, v)
Ms = [(1, 1, 0, 1), (2, 1, 1, 1), (0, 1, -1, 0), (1, 0, 3, 1), (sp.Rational(1,2), 1, -1, -0)]
Ms = [m for m in Ms if sp.simplify(m[0]*m[3] - m[1]*m[2] - 1) == 0]
okS6 = True
for M in Ms:
    for f, g in test_pairs()[:12]:
        lhs = subst_lin(moy(f, g), M)
        rhs = moy(subst_lin(f, M), subst_lin(g, M))
        if sp.expand(lhs - rhs) != 0: okS6 = False
check('S6 the Moyal product is invariant under SL(2,C) pullback (%d matrices x 12 pairs)' % len(Ms), okS6)
# Translations.
p_, q_ = sp.symbols('p q')
okS6t = all(sp.expand(moy(f, g).subs({u: u + p_, v: v + q_}, simultaneous=True) - moy(f.subs({u: u + p_, v: v + q_}, simultaneous=True), g.subs({u: u + p_, v: v + q_}, simultaneous=True))) == 0 for f, g in test_pairs()[:10])
check('S6b the Moyal product is invariant under translation', okS6t)
# The normal-order product need not be invariant when u and v are mixed, for example (u, v) -> (u+v, v).
MM = (1, 1, 0, 1)
f, g = v, u
lhs = subst_lin(psi(f, g), MM); rhs = psi(subst_lin(f, MM), subst_lin(g, MM))
print('S6c is the normal-order product invariant under (u,v)->(u+v,v)?:', sp.expand(lhs - rhs) == 0, ' difference =', sp.factor(sp.expand(lhs - rhs)))
# The antisymmetric part is preserved; the symmetric (ordering) part can change.
# The commutator is preserved.
print('S6d commutator is preserved:', sp.expand(subst_lin(psi(v, u) - psi(u, v), M) - (psi(subst_lin(v, M), subst_lin(u, M)) - psi(subst_lin(u, M), subst_lin(v, M)))) == 0)

# Discriminant c^2 - a b of Q = a u^2 + b v^2 + 2 c u v, and whether SL(2) preserves it.
A_, B_, C_ = sp.symbols('A_ B_ C_')
Q = A_*u**2 + B_*v**2 + 2*C_*u*v
def disc(expr):
    P = sp.Poly(sp.expand(expr), u, v)
    aa = P.coeff_monomial(u**2); bb = P.coeff_monomial(v**2); cc = P.coeff_monomial(u*v)/2
    return sp.expand(cc**2 - aa*bb)
okS7 = all(sp.simplify(disc(subst_lin(Q, M)) - (C_**2 - A_*B_)) == 0 for M in Ms)
check('S7 the discriminant c^2 - ab is invariant under SL(2,C)', okS7)
# Moyal adjoint of Q, which agrees with the Poisson bracket through first order.
def ad_moy(F, f):
    return sp.expand(moy(F, f) - moy(f, F))
# First order: Q*f - f*Q = 2c * (d_u Q d_v f - d_v Q d_u f).
adu = ad_moy(Q, u); adv = ad_moy(Q, v)
print('S7b [Q,u]_* =', sp.factor(adu), ' ; [Q,v]_* =', sp.factor(adv))
# Matrix of ad(Q) on the basis (u, v).
Pu = sp.Poly(adu, u, v); Pv = sp.Poly(adv, u, v)
Mu = (Pu.coeff_monomial(u), Pu.coeff_monomial(v)); Mv = (Pv.coeff_monomial(u), Pv.coeff_monomial(v))
print('S7c ad(Q) u = (%s) u + (%s) v ; ad(Q) v = (%s) u + (%s) v' % (Mu[0], Mu[1], Mv[0], Mv[1]))

X, Y = sp.symbols('X Y', commutative=False)
# Iterate yx = xy + x (yx) y. In the commutative series ring with t = xy,
# the generating function satisfies z = t + t z.
t = sp.symbols('t')
z = sp.symbols('z')
# Generating function of the words x^k y^k, after 8 iterations.
zn = 0
for n in range(0, 8):
    zn = sp.expand(t + t*zn)  # z -> t + t z : z = t + t^2 + ... 
print('S8 iteration (n=8):', zn, ' (the sum starts at k>=1; a k=0 term would add 1 and give yx = 1 + ...)')
check('S8 the series for yx starts at k>=1', sp.expand(zn - sum(t**k for k in range(1, 9))) == 0)

# Involution iota(f*g) = iota(g)*iota(f). On real commutative polynomials, reversing order is the anti-automorphism.
def rev(f):
    return f  # a commutative polynomial is unchanged by reversing the written order
okS9 = all(sp.expand(moy(g, f) - moy(g, f)) == 0 for f, g in test_pairs())
# ι(u*v) = v*u = u*v + hbar i
check('S9 iota(u*v) = v*u = u*v + i hbar for the Moyal product', sp.expand(moy(v, u) - (moy(u, v) + I*h)) == 0)
print('ALL PASS' if ok else 'SOME FAIL')

# SL(2) element (u, v) -> (v, -u), the matrix J = [[0, 1], [-1, 0]].
J = (0, 1, -1, 0)
for nm, pr in [('Moyal', moy), ('ΨDO', psi), ('Ψ̄DO', psib)]:
    bad = 0; ex = None
    for f, g in test_pairs():
        lhs = subst_lin(pr(f, g), J); rhs = pr(subst_lin(f, J), subst_lin(g, J))
        if sp.expand(lhs - rhs) != 0:
            bad += 1
            if ex is None: ex = (f, g, sp.expand(lhs - rhs))
    print('S6e is %s invariant under (u,v)->(v,-u)? mismatches %d / %d' % (nm, bad, len(test_pairs())), (' example: f=%s g=%s difference=%s' % ex) if ex else '')
# Swapping order should carry the normal-order product to the anti-normal product.
bad = 0
for f, g in test_pairs():
    lhs = subst_lin(psi(f, g), J); rhs = psib(subst_lin(f, J), subst_lin(g, J))
    if sp.expand(lhs - rhs) != 0: bad += 1
print('S6f pulling the normal-order product back along (u,v)->(v,-u) yields the anti-normal product? mismatches', bad, '/', len(test_pairs()))

# Matrix of ad((i/(2 hbar)) Q) on (u, v), and its exponential. Q = A u^2 + B v^2 + 2 C u v.
kap = I/(2*h)
adu2 = sp.expand(kap*adu); adv2 = sp.expand(kap*adv)
Mu2 = sp.Matrix([[sp.Poly(adu2,u,v).coeff_monomial(u), sp.Poly(adv2,u,v).coeff_monomial(u)],
                 [sp.Poly(adu2,u,v).coeff_monomial(v), sp.Poly(adv2,u,v).coeff_monomial(v)]])
print('S10 matrix of ad((i/(2 hbar)) Q) (columns are coefficients on the basis u, v):'); sp.pprint(Mu2)
# Compare with [[-C, -A], [-B, -C]].
cand = sp.Matrix([[-C_, -A_], [-B_, -C_]])
print('S10 agrees with [[-C,-A],[-B,-C]]:', sp.simplify(Mu2 - cand) == sp.zeros(2, 2))
# The determinant equals the discriminant up to sign.
print('S10 det =', sp.factor(Mu2.det()), ' ; discriminant C^2-AB =', sp.factor(C_**2 - A_*B_))
# Closed form of exp(t M). det M = AB - C^2 = -(C^2 - AB).
t_ = sp.symbols('t')
Dm = sp.expand(Mu2.det())
E = sp.exp(t_*Mu2)
closed = sp.cosh(t_*sp.sqrt(Dm))*sp.eye(2) + sp.sinh(t_*sp.sqrt(Dm))/sp.sqrt(Dm)*Mu2
Dl = -Dm
closed2 = sp.cos(t_*sp.sqrt(Dl))*sp.eye(2) + sp.sin(t_*sp.sqrt(Dl))/sp.sqrt(Dl)*Mu2
vals = {A_: 2, B_: 3, C_: 1, t_: sp.Rational(7,10), h: 1}
num = [complex(sp.N((E - closed)[i_, j_].subs(vals), 30)) for i_ in range(2) for j_ in range(2)]
num2 = [complex(sp.N((E - closed2)[i_, j_].subs(vals), 30)) for i_ in range(2) for j_ in range(2)]
print('S10 M = [[-C, A],[-B, C]]; M^2 = -det(M) I = Delta I (Delta=C^2-AB) :', sp.simplify(Mu2*Mu2 + Dm*sp.eye(2)) == sp.zeros(2,2), '; det M =', sp.factor(Dm))


Dl3 = sp.expand(-Dm)  # = C^2 - AB
ch = sp.series(sp.cosh(t_*sp.sqrt(Dl3)), t_, 0, 13).removeO()
sh = sp.series(sp.sinh(t_*sp.sqrt(Dl3))/sp.sqrt(Dl3), t_, 0, 13).removeO()
ser = sum([(t_*Mu2)**k/sp.factorial(k) for k in range(1, 13)], sp.eye(2))
okS10 = sp.simplify(sp.expand(ser - (ch*sp.eye(2) + sh*Mu2))) == sp.zeros(2,2)
check('S10 through t^12: exp(t M) = cosh(t sqrt(Delta)) I + sinh(t sqrt(Delta))/sqrt(Delta) * M, Delta = C^2-AB, M = [[-C,A],[-B,C]]', okS10)
