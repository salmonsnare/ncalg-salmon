"""Bidifferential star products, the inverse Moyal product, translations, and associativity in each degree."""
import sympy as sp
from ncalg.moyal import exp_bidiff as _exp_bidiff, star_from as _star_from, wedge_action as _wedge_action, order_change
u, v, h = sp.symbols('u v hbar')
I = sp.I
nu = sp.symbols('nu')
ok = True
def check(name, cond):
    global ok
    print(('PASS ' if cond else 'FAIL ') + name); ok = ok and bool(cond)

# Exponential of a sum of bidifferential operators, with the ordinary commutative product.
# Each triple (X, Y, coef) contributes coef * (X on the left factor) * (Y on the right factor).
DU = lambda f: sp.diff(f, u)
DV = lambda f: sp.diff(f, v)
def apply_ops(f, g, ops):
    """Apply sum_j c_j (X_j on f) (Y_j on g)."""
    return sp.expand(sum(c*Xf(f)*Yg(g) for (Xf, Yg, c) in ops))
def exp_bidiff(f, g, ops, N=10):
    return _exp_bidiff(f, g, ops, max_order=N)

pairs = [(u, v), (v, u), (u*v, u*v), (u**2, v**2), (u**2*v, u*v**2), (v**2 - 3*u, u**2 + v), (u**3, v**3), (u*v**2, v*u**2)]

# Products built on the commutative product.
# Normal order: f exp(i hbar d_v(left) d_u(right)) g.
psi   = lambda f, g: exp_bidiff(f, g, [(DV, DU, I*h)])
# Anti-normal order: f exp(-i hbar d_u(left) d_v(right)) g.
psib  = lambda f, g: exp_bidiff(f, g, [(DU, DV, -I*h)])
# Moyal: f exp((hbar i/2)(<-dv ->du - <-du ->dv)) g
moy   = lambda f, g: exp_bidiff(f, g, [(DV, DU, I*h/2), (DU, DV, -I*h/2)])

check('T0 Moyal: u*v - v*u = -i hbar', sp.simplify(moy(u, v) - moy(v, u) + I*h) == 0)

# Product f exp(hbar D(left) D'(right)) g with D = d_u and D' = i d_v.
st1 = lambda f, g: exp_bidiff(f, g, [(DU, DV, I*h)])   # hbar * D⊗Dp = hbar * i * du⊗dv
print('T1 product with D=d_u, D\'=i d_v: u*v =', st1(u, v), ' ; v*_1 u =', st1(v, u), ' → [u,v] =', sp.simplify(st1(u, v) - st1(v, u)))
# D = d_u and D' = i d_v gives i hbar d_u(left) d_v(right), which is not the anti-normal product.
print('T1b agrees with the anti-normal product:', all(sp.expand(st1(f, g) - psib(f, g)) == 0 for f, g in pairs))

# The Moyal product is f exp((i hbar/2)(d_v(left) d_u(right) - d_u(left) d_v(right))) g.
# With coefficient hbar (not hbar/2), D = i d_v and D' = d_u, the same wedge is twice as large.
w14_D = lambda f, g: exp_bidiff(f, g, [(DV, DU, I*h), (DU, DV, -I*h)])
print('T2 wedge with coefficient hbar, D=i d_v, D\'=d_u: [u,v] =', sp.simplify(w14_D(u, v) - w14_D(v, u)), ' (the Moyal bracket is -i hbar)')
# With coefficient hbar/2 the wedge is the Moyal product.
w14_half = lambda f, g: exp_bidiff(f, g, [(DV, DU, I*h/2), (DU, DV, -I*h/2)])
print('T2b coefficient hbar/2 agrees with the Moyal product:', all(sp.expand(w14_half(f, g) - moy(f, g)) == 0 for f, g in pairs))
# D = (i/2) d_v and D' = d_u also gives the Moyal product when the coefficient is hbar.
w14_Dhalf = lambda f, g: exp_bidiff(f, g, [(DV, DU, I*h/2), (DU, DV, -I*h/2)])

# Composition of bidifferential exponentials, for constant-coefficient derivations D = p d_u + q d_v.
def dop(p_, q_):
    return lambda f: sp.expand(p_*sp.diff(f, u) + q_*sp.diff(f, v))
def star_from(f, g, prod, ops, N=8):
    return _star_from(f, g, prod, ops, max_order=N)

comm = lambda f, g: sp.expand(f*g)
Da = dop(1, 0); Dap = dop(0, I)          # D = d_u, D' = i d_v
Db = dop(0, 1); Dbp = dop(1, 0)          # D_1 = d_v, D_1' = d_u
star1g = lambda f, g: star_from(f, g, comm, [(Da, Dap, h)])
star2_nested = lambda f, g: star_from(f, g, star1g, [(Db, Dbp, h)])
star2_direct = lambda f, g: star_from(f, g, comm, [(Da, Dap, h), (Db, Dbp, h)])
check('T3 composing exp(hbar D_1(left) *_1 D_1\'(right)) equals one exponential of the sum of the two operators', all(sp.expand(star2_nested(f, g) - star2_direct(f, g)) == 0 for f, g in pairs))
# If D_1 = -D and D_1' = D', the second product is the commutative product.
star2_cancel = lambda f, g: star_from(f, g, star1g, [(Da, Dap, -h)])
check('T4 D_1=-D and D_1\'=D\' recovers the commutative product', all(sp.expand(star2_cancel(f, g) - sp.expand(f*g)) == 0 for f, g in pairs))
# If D_1 = -D' and D_1' = D, the product is the wedge exp(hbar (D(left) D'(right) - D'(left) D(right))).
star_w = lambda f, g: star_from(f, g, star1g, [(Dap, Da, -h)])   # <-D_1 = -Dp, ->D1p = D
star_wedge = lambda f, g: star_from(f, g, comm, [(Da, Dap, h), (Dap, Da, -h)])
check('T4b D_1=-D\' and D_1\'=D gives the wedge product', all(sp.expand(star_w(f, g) - star_wedge(f, g)) == 0 for f, g in pairs))
# Commutator of that wedge.
cw = sp.simplify(star_wedge(u, v) - star_wedge(v, u))
print('T4c [u,v] for the wedge with D=d_u, D\'=i d_v =', cw, ' ; the Moyal bracket is -i hbar')
# The first-order product with D = d_u and D' = i d_v.
c1 = sp.simplify(star1g(u, v) - star1g(v, u))
print('T4d [u,v] for D=d_u, D\'=i d_v:', c1)

# Inverse Moyal product: the bidifferential that returns the commutative product.
# The normal-order to Weyl map is exp(s d_u d_v); the sign of s is compared on products.
def T_nw(fn, s, K=8):
    return order_change(fn, s, K, u, v)
ok = ok
okT5a = all(sp.expand(T_nw(psi(f, g), -I*h/2) - moy(T_nw(f, -I*h/2), T_nw(g, -I*h/2))) == 0 for f, g in pairs)
check('T5a normal order to Weyl: exp(-(i hbar/2) d_u d_v)', okT5a)
okT5b = all(sp.expand(T_nw(moy(f, g), I*h/2) - psi(T_nw(f, I*h/2), T_nw(g, I*h/2))) == 0 for f, g in pairs)
check('T5b Weyl to normal order: exp(+(i hbar/2) d_u d_v)', okT5b)

# Apply exp(kappa (D wedge D')) using the Moyal product as the coefficient product.
# The claim is that one choice of kappa returns the commutative product.
def ad(a, f, prod):
    return sp.expand(prod(a, f) - prod(f, a))
Dx = lambda f: sp.expand(-ad(u, f, moy)/(h*I))
Dy = lambda f: sp.expand(ad(v, f, moy)/(h*I))
print('T5c D u =', Dx(u), ', D v =', Dx(v), ' ; D\' u =', Dy(u), ', D\' v =', Dy(v))
# [u, v] = -i hbar, so D = -(1/(i hbar)) ad(u) equals -d_v, not d_u.
print('T5d D equals -d_v:', all(sp.expand(Dx(p) + sp.diff(p, v)) == 0 for p in [u, v, u*v, u**2, v**3, u**2*v**2]))
print('T5e D\' equals -d_u:', all(sp.expand(Dy(p) + sp.diff(p, u)) == 0 for p in [u, v, u*v, u**2, v**3, u**2*v**2]))
print('T5f D equals d_u:', all(sp.expand(Dx(p) - sp.diff(p, u)) == 0 for p in [u, v, u*v, u**2, v**3, u**2*v**2]))

# Inverse Moyal operator, with the Moyal product used to multiply the differentiated factors.
def wedge_action(f, g, kappa, prod, D1, D2, N=8):
    return _wedge_action(f, g, kappa, prod, D1, D2, max_order=N)

for name, kap in [('-(hbar i/2)', -I*h/2), ('+(hbar i/2)', I*h/2), ('-hbar i', -I*h), ('+hbar i', I*h)]:
    res = [(f, g, wedge_action(f, g, kap, moy, Dx, Dy)) for f, g in pairs]
    comm_ok = all(sp.expand(r - sp.expand(f*g)) == 0 for (f, g, r) in res)
    # Does the result equal the commutative product?
    print('T6 coefficient %s equals the commutative product:' % name, comm_ok, '' if comm_ok else ' example u,v -> %s' % sp.expand(res[0][2]))
print('ALL PASS' if ok else 'SOME FAIL')

a_, b_, t_ = sp.symbols('a b t')
# Translation tau: f(u, v) -> f(u+a, v+b) is an isomorphism of each product.
def tau(f, aa=a_, bb=b_):
    return sp.expand(f.subs({u: u + aa, v: v + bb}, simultaneous=True))
for nm, pr in [('commutative', comm), ('normal-order', psi), ('anti-normal', psib), ('Moyal', moy)]:
    check('T7 translation is an isomorphism of the %s product' % nm, all(sp.expand(tau(pr(f, g)) - pr(tau(f), tau(g))) == 0 for f, g in pairs))

# Associativity degree by degree: pi_k is the order-k term of the Moyal bidifferential, c = -i hbar/2.
def moy_coeff(f, g, k):
    """Order-k term of the Moyal bidifferential, (c P)^k / k!."""
    return sp.expand(sum((-I*h/2)**k*sp.binomial(k, j)*(-1)**j*sp.diff(f, u, k-j, v, j)*sp.diff(g, v, k-j, u, j) for j in range(0, k+1))/sp.factorial(k))
trip = [(u, v, u*v), (u**2, u*v, v**2), (u*v, v**2, u**2*v), (u + v, u*v, u**2 - v)]
for m in range(0, 5):
    okm = True
    for (f_, g_, k_) in trip:
        L = sum(moy_coeff(f_, moy_coeff(g_, k_, l), m-l) for l in range(0, m+1))
        R = sum(moy_coeff(moy_coeff(f_, g_, l), k_, m-l) for l in range(0, m+1))
        if sp.expand(L - R) != 0: okm = False
    check('T8 associativity at degree %d: sum_{k+l=m} pi_k(a, pi_l(b,c)) = sum pi_k(pi_l(a,b), c)' % m, okm)

# iota is conjugate-linear, fixes u and v, and sends i to -i.
def iota(f):
    f = sp.expand(f)
    return sp.expand(f.subs(I, -I))
ok_iota = all(sp.expand(iota(moy(f, g)) - moy(iota(g), iota(f))) == 0 for f, g in pairs)
check('T9 iota(f*g) = iota(g)*iota(f) for the Moyal product on polynomials', ok_iota)
check('T9b ι(u*v) = v*u = u*v + hbar i', sp.expand(iota(moy(u, v)) - moy(v, u)) == 0 and sp.expand(moy(v, u) - (moy(u, v) + I*h)) == 0)
# When u and v are real, iota(f) agrees with complex conjugation of the coefficients.
def fbar(f):
    f = sp.expand(f)
    g_ = f.subs({u: sp.conjugate(u), v: sp.conjugate(v)}, simultaneous=True)
    return sp.expand(sp.conjugate(g_))
# Compare iota with coefficient-wise conjugation, treating u and v as real.
ok_p12 = all(sp.expand(iota(p).subs({sp.conjugate(u): u, sp.conjugate(v): v}) - fbar(p).subs({sp.conjugate(u): u, sp.conjugate(v): v})) == 0 for p in [u, v, u*v, u**2 + I*v, (1+I)*u*v**2])
check('T9c when u and v are real, iota(f) equals coefficient-wise conjugation', ok_p12)

# Under an SL(2) change of coordinates, d_v' wedge d_u' = (1/det A) d_v wedge d_u.
al, be, ga, de = sp.symbols('alpha beta gamma delta')
Up = al*u + be*v; Vp = ga*u + de*v     # (u',v')^T = A (u,v)^T
def d_up(f):  # d/du' via the chain rule, written in the (u, v) coordinates.
    det = al*de - be*ga
    # d/du' = (du/du') d_u + (dv/du') d_v.
    # [[al,be],[ga,de]]^{-1} = (1/det)[[de,-be],[-ga,al]]; u = (de u' - be v')/det, v = (-ga u' + al v')/det
    return sp.expand((de*sp.diff(f, u) - ga*sp.diff(f, v))/det)
def d_vp(f):
    det = al*de - be*ga
    return sp.expand((-be*sp.diff(f, u) + al*sp.diff(f, v))/det)
det = al*de - be*ga
# Compare the pulled-back wedge with (1/det) times the coordinate wedge, at first order.
def wedge_prime(f, g):
    return sp.expand(d_vp(f)*d_up(g) - d_up(f)*d_vp(g))
def wedge_(f, g):
    return sp.expand(sp.diff(f, v)*sp.diff(g, u) - sp.diff(f, u)*sp.diff(g, v))
ok17 = all(sp.simplify(wedge_prime(f, g)*det - wedge_(f, g)) == 0 for f, g in pairs)
check('T10 d_v\' wedge d_u\' = (1/det A) d_v wedge d_u, hence they agree when det A = 1', ok17)

# Infinitesimal generator of translation: ad((1/hbar)(b i u - a i v)).
gen = (b_*I*u - a_*I*v)/h
def ad_m(p, f): return sp.expand(moy(p, f) - moy(f, p))
ok11 = all(sp.expand(ad_m(gen, f) - (a_*sp.diff(f, u) + b_*sp.diff(f, v))) == 0 for f in [u, v, u*v, u**2, v**3, u**2*v**2 + 3*u])
check('T11 ad((1/hbar)(b i u - a i v)) = a d_u + b d_v, so exp(t ad) translates f', ok11)
gen_noi = (b_*u - a_*v)/h
print('T11b without the factors of i, ad((1/hbar)(b u - a v)) equals a d_u + b d_v:', all(sp.expand(ad_m(gen_noi, f) - (a_*sp.diff(f, u) + b_*sp.diff(f, v))) == 0 for f in [u, v, u*v]))
# Opposite sign: (1/hbar)(a i v - b i u).
gen_s = (a_*I*v - b_*I*u)/h
print('T11c ad((1/hbar)(a i v - b i u)) equals a d_u + b d_v:', all(sp.expand(ad_m(gen_s, f) - (a_*sp.diff(f, u) + b_*sp.diff(f, v))) == 0 for f in [u, v, u*v]))
# Conjugation e_*^{t g} * f * e_*^{-t g} equals the translation, as a series in t.
def exp_star(p, s, K=7):
    """Star-exponential of a linear polynomial. For a linear p the star square equals p^2."""
    tot = 0; pw = sp.Integer(1)
    for k in range(0, K+1):
        tot += s**k*pw/sp.factorial(k)
        pw = moy(pw, p)
    return sp.expand(tot)
f0 = u**2*v + 3*v
lhs = moy(exp_star(gen, t_), moy(f0, exp_star(gen, -t_)))
rhs = sp.expand(f0.subs({u: u + a_*t_, v: v + b_*t_}, simultaneous=True))
def trunc_t(e, n=4):
    return sp.expand(sum(e.coeff(t_, k)*t_**k for k in range(0, n+1)))
check('T11d conjugation by the star-exponential translates f, through order t^4', sp.expand(trunc_t(sp.expand(lhs)) - trunc_t(rhs)) == 0)
lhs2 = moy(exp_star(gen, I*t_), moy(f0, exp_star(gen, -I*t_)))
print('T11e the same identity with an extra factor of i in the exponent:', sp.expand(trunc_t(sp.expand(lhs2)) - trunc_t(rhs)) == 0)

# Matrix of ad((i/(2 hbar)) Q) for Q = A u^2 + B v^2 + 2 C u v.
A_, B_, C_ = sp.symbols('A_ B_ C_')
Q = A_*u**2 + B_*v**2 + 2*C_*u*v
kap = I/(2*h)
aq_u = sp.expand(kap*ad_m(Q, u)); aq_v = sp.expand(kap*ad_m(Q, v))
# Column vector: the first row is the image of u.
M_col = sp.Matrix([[sp.Poly(aq_u, u, v).coeff_monomial(u), sp.Poly(aq_u, u, v).coeff_monomial(v)],
                   [sp.Poly(aq_v, u, v).coeff_monomial(u), sp.Poly(aq_v, u, v).coeff_monomial(v)]])
print('T12 matrix of ad((i/(2 hbar)) Q) on the column (u, v):'); sp.pprint(M_col)
column_ad = sp.Matrix([[-C_, -B_], [A_, C_]])
altM = sp.Matrix([[-C_, A_], [-B_, C_]])
print('T12 [[-c,-b],[a,c]] matches:', sp.simplify(M_col - column_ad) == sp.zeros(2, 2))
print('T12 M=[[-C,A],[-B,C]] matches:', sp.simplify(M_col - altM) == sp.zeros(2, 2))
print('T12 transpose of that M matches:', sp.simplify(M_col - altM.T) == sp.zeros(2, 2))
print('T12 transpose of [[-c,-b],[a,c]] matches:', sp.simplify(M_col - column_ad.T) == sp.zeros(2, 2))
# The same matrix acts on row vectors on the right.

print('T13 Dx (D=-(1/(hbar i)) ad(x), x=u) = d_v ?', all(sp.expand(Dx(p) - sp.diff(p, v)) == 0 for p in [u, v, u*v, u**2*v**2]))
print('T13 D\' = (1/(i hbar)) ad(v) equals d_u:', all(sp.expand(Dy(p) - sp.diff(p, u)) == 0 for p in [u, v, u*v, u**2*v**2]))
# First-order product f exp(hbar D(left) D'(right)) g with D = d_u and D' = i d_v.
ex1 = lambda f, g: star_from(f, g, comm, [(DU, DV, I*h)])
print('T13b that product agrees with normal order:', all(sp.expand(ex1(f, g) - psi(f, g)) == 0 for f, g in pairs),
      ' ; agrees with anti-normal order:', all(sp.expand(ex1(f, g) - psib(f, g)) == 0 for f, g in pairs))
# The same product with D and D' swapped.
ex1s = lambda f, g: star_from(f, g, comm, [(DV, DU, I*h)])
print('T13c with D=i d_v and D\'=d_u, the product agrees with anti-normal order:', all(sp.expand(ex1s(f, g) - psib(f, g)) == 0 for f, g in pairs),
      ' ; agrees with normal order:', all(sp.expand(ex1s(f, g) - psi(f, g)) == 0 for f, g in pairs))

def band_zero(Mx, d):
    """True when every entry with |i-j| > d is zero."""
    n = Mx.shape[0]
    return all(Mx[i, j] == 0 for i in range(n) for j in range(n) if abs(i-j) > d)
N_ = 7
def rand_band(d, seed):
    import random
    rnd = random.Random(seed)
    M_ = sp.zeros(N_, N_)
    for i in range(N_):
        for j in range(N_):
            if abs(i-j) <= d: M_[i, j] = rnd.randint(-3, 3)
    return M_
def rand_full(seed):
    import random
    rnd = random.Random(seed)
    return sp.Matrix(N_, N_, lambda i, j: rnd.randint(-3, 3))
# A product of banded matrices of widths d1 and d2 is banded of width d1+d2.
ok_b = True
for s1 in range(3):
    A1 = rand_band(1, s1); B1 = rand_band(2, s1+10)
    P = A1*B1
    ok_b = ok_b and band_zero(P, 3)
check('T14b a product of matrices of bandwidths d1 and d2 has bandwidth d1+d2', ok_b)
# A diagonal matrix times a full matrix need not stay diagonal.
A1 = rand_band(0, 1); F1 = rand_full(2)
print('T14b2 is a diagonal matrix times a full matrix still diagonal?:', band_zero(A1*F1, 0))
# Matrices with finitely many nonzero entries: a full matrix times E_00 has one nonzero column.
def finite_support(Mx):
    return True
E_ = sp.zeros(N_, N_); E_[0, 0] = 1
print('T14e number of nonzero entries of (full matrix) * E_00:', sum(1 for i in range(N_) for j in range(N_) if (F1*E_)[i, j] != 0), f'(only column 0 of the {N_} by {N_} corner is nonzero)')
# Matrix multiplication is associative.
check('T14c associativity of finite matrix products', all((rand_full(k)*(rand_band(1, k+3)*rand_full(k+5)) - (rand_full(k)*rand_band(1, k+3))*rand_full(k+5)) == sp.zeros(N_, N_) for k in range(3)))
print('ALL PASS(b)' if ok else 'SOME FAIL(b)')

A2, B2, C2 = sp.symbols('A2 B2 C2')
Q2 = A2*u**2 + B2*v**2 + 2*C2*u*v
disc = C2**2 - A2*B2
sq = sp.sqrt(disc)
# When the discriminant is nonzero, B Q factors as a product of linear forms.
f1 = A2*u + (C2 + sq)*v
f2 = A2*u + (C2 - sq)*v
print('T15 (Cu+(B+√D)v)(Cu+(B-√D)v) =', sp.expand(f1*f2), ' ; B·Q =', sp.expand(B2*Q2))
ok15 = sp.simplify(sp.expand(f1*f2 - A2*Q2)) == 0
check('T15 when the discriminant is nonzero, B Q equals the product of those two linear forms (A != 0)', ok15)
# Determinant of the coefficient matrix of the two linear factors.
M1 = sp.Matrix([[C2, B2 + sq], [C2, B2 - sq]])
print('T15 determinant of the two linear factors =', sp.simplify(M1.det()), ' (= -2 C √D ... )')
# Discriminant zero.
ex = Q2.subs({A2: 1, B2: 1, C2: 1})
print('T15 discriminant zero: u^2+v^2+2uv =', sp.factor(ex))
check('T15 D=0: Q = (u+v)^2', sp.expand(ex - (u+v)**2) == 0)
