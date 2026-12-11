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


# 多項式の例
polys = [u, v, u*v, u**2, v**2, u**2*v, u*v**2, u**3 + 2*u*v, v**3 - u**2]
def test_pairs():
    ps = [u, v, u*v, u**2 + v, v**2 - 3*u]
    return [(f, g) for f in ps for g in ps]

#     -> alpha (<-du ->dv の係数) = -(hbar i/2), beta = +(hbar i/2)
moy = lambda f, g: bidiff(f, g, -I*h/2, I*h/2)
check('S1 (1.10) の符号: u*v - v*u = -i hbar', sp.simplify(moy(u, v) - moy(v, u) + I*h) == 0)
check('S1b (1.10) の逆符号（-hbar i/2）なら +i hbar', sp.simplify(bidiff(u, v, I*h/2, -I*h/2) - bidiff(v, u, I*h/2, -I*h/2) - I*h) == 0)

psi = lambda f, g: bidiff(f, g, 0, I*h)
check('S2 (1.8) ΨDO: u*v - v*u = -i hbar', sp.simplify(psi(u, v) - psi(v, u) + I*h) == 0)
check('S2b (1.8) 正規順序: u*v = u v （v が右）, v*u = uv + hbar i', sp.expand(psi(u, v) - u*v) == 0 and sp.expand(psi(v, u) - (u*v + I*h)) == 0)

psib = lambda f, g: bidiff(f, g, -I*h, 0)
check('S3 (1.9) Ψ̄DO: u*v - v*u = -i hbar', sp.simplify(psib(u, v) - psib(v, u) + I*h) == 0)
check('S3b (1.9) 反正規: v*u = v u, u*v = uv - hbar i ?', sp.expand(psib(v, u) - u*v) == 0 and sp.expand(psib(u, v) - (u*v - I*h)) == 0)

# S4: 三つの積公式は互いに順序変換で結ばれる。正規順序記号 -> Weyl 記号 = exp( (hbar i/2) d_u d_v )
def normal_to_weyl(fn, K=6):
    return sp.expand(sum((-I*h/2)**n/sp.factorial(n)*sp.diff(fn, u, n, v, n) for n in range(0, K+1)))
def weyl_to_normal(fw, K=6):
    return sp.expand(sum((I*h/2)**n/sp.factorial(n)*sp.diff(fw, u, n, v, n) for n in range(0, K+1)))
# 積の整合: T(f *_N g) = T(f) *_W T(g)
okS4 = all(sp.expand(normal_to_weyl(psi(f, g)) - moy(normal_to_weyl(f), normal_to_weyl(g))) == 0 for f, g in test_pairs())
check('S4 正規順序表示 -> Weyl 表示の変換 exp((hbar i/2) d_u d_v) が ΨDO 積を Moyal 積に移す', okS4)
# 逆変換
okS4b = all(sp.expand(weyl_to_normal(moy(f, g)) - psi(weyl_to_normal(f), weyl_to_normal(g))) == 0 for f, g in test_pairs())
check('S4b 逆変換 exp(-(hbar i/2) d_u d_v)（逆 Moyal: 可換な積への戻し）', okS4b)
# 反正規 -> Weyl
def an_to_weyl(fn, K=6):
    return sp.expand(sum((I*h/2)**n/sp.factorial(n)*sp.diff(fn, u, n, v, n) for n in range(0, K+1)))
okS4c = all(sp.expand(an_to_weyl(psib(f, g)) - moy(an_to_weyl(f), an_to_weyl(g))) == 0 for f, g in test_pairs())
check('S4c 反正規順序表示 -> Weyl 表示の変換 exp(-(hbar i/2) d_u d_v)', okS4c)

# S5: 結合律（多項式では Moyal, ΨDO, Ψ̄DO はすべて結合的）
trip = [(u, v, u*v), (u*v, u**2, v), (u**2, u*v, v**2), (u + v, u*v, u - v)]
for name, pr in [('Moyal', moy), ('ΨDO', psi), ('Ψ̄DO', psib)]:
    check('S5 %s の結合律（多項式の例 4 組）' % name, all(sp.expand(pr(pr(f, g), k) - pr(f, pr(g, k))) == 0 for f, g, k in trip))

# S6: アフィン・シンプレクティック不変性。線形変換 (u,v) -> (u',v') = M (u,v), det M = 1 （SL(2,C)）と平行移動
a_, b_, cc_, d_ = sp.symbols('a b c d')
def subst_lin(f, M):
    # 新しい座標での関数: f(M^{-1} (u,v))  ... 引き戻し。det M = 1 なので M^{-1} = [[d,-b],[-c,a]]
    A, B, C, D = M
    return sp.expand(f.subs({u: D*u - B*v, v: -C*u + A*v}, simultaneous=True))
Ms = [(1, 1, 0, 1), (2, 1, 1, 1), (0, 1, -1, 0), (1, 0, 3, 1), (sp.Rational(1,2), 1, -1, -0)]
Ms = [m for m in Ms if sp.simplify(m[0]*m[3] - m[1]*m[2] - 1) == 0]
okS6 = True
for M in Ms:
    for f, g in test_pairs()[:12]:
        lhs = subst_lin(moy(f, g), M)
        rhs = moy(subst_lin(f, M), subst_lin(g, M))
        if sp.expand(lhs - rhs) != 0: okS6 = False
check('S6 Moyal 積は SL(2,C) の引き戻しで不変（%d 個の行列 × 12 組）' % len(Ms), okS6)
# 平行移動
p_, q_ = sp.symbols('p q')
okS6t = all(sp.expand(moy(f, g).subs({u: u + p_, v: v + q_}, simultaneous=True) - moy(f.subs({u: u + p_, v: v + q_}, simultaneous=True), g.subs({u: u + p_, v: v + q_}, simultaneous=True))) == 0 for f, g in test_pairs()[:10])
check('S6b Moyal 積は平行移動で不変', okS6t)
# ΨDO は u,v を混ぜる変換で不変でない: 例 (u,v)->(u+v,v)
MM = (1, 1, 0, 1)
f, g = v, u
lhs = subst_lin(psi(f, g), MM); rhs = psi(subst_lin(f, MM), subst_lin(g, MM))
print('S6c ΨDO 積が (u,v)->(u+v,v) で不変か:', sp.expand(lhs - rhs) == 0, ' 差 =', sp.factor(sp.expand(lhs - rhs)))
# 反対称部分は保存されるが、対称部分（順序）が変わる
# 交換子は保たれる
print('S6d 交換子は保たれる:', sp.expand(subst_lin(psi(v, u) - psi(u, v), M) - (psi(subst_lin(v, M), subst_lin(u, M)) - psi(subst_lin(u, M), subst_lin(v, M)))) == 0)

# S7: 判別式 c^2 - a b と二次形式 Q = a u^2 + b v^2 + 2 c u v。SL(2) で不変か
A_, B_, C_ = sp.symbols('A_ B_ C_')
Q = A_*u**2 + B_*v**2 + 2*C_*u*v
def disc(expr):
    P = sp.Poly(sp.expand(expr), u, v)
    aa = P.coeff_monomial(u**2); bb = P.coeff_monomial(v**2); cc = P.coeff_monomial(u*v)/2
    return sp.expand(cc**2 - aa*bb)
okS7 = all(sp.simplify(disc(subst_lin(Q, M)) - (C_**2 - A_*B_)) == 0 for M in Ms)
check('S7 判別式 c^2 - ab は SL(2,C) で不変', okS7)
# Q の Moyal 積・Poisson: {Q, u}, {Q, v} の係数行列
# ad(Q) f = Q*f - f*Q = 2c ( <-du ->dv ... ) : 1 次の項だけ
def ad_moy(F, f):
    return sp.expand(moy(F, f) - moy(f, F))
# 1 次: Q*f - f*Q = 2c * (du Q dv f - dv Q du f)
adu = ad_moy(Q, u); adv = ad_moy(Q, v)
print('S7b [Q,u]_* =', sp.factor(adu), ' ; [Q,v]_* =', sp.factor(adv))
# ad(Q) の (u,v) への作用の行列を求める: ad(Q) u = p u + q v など
Pu = sp.Poly(adu, u, v); Pv = sp.Poly(adv, u, v)
Mu = (Pu.coeff_monomial(u), Pu.coeff_monomial(v)); Mv = (Pv.coeff_monomial(u), Pv.coeff_monomial(v))
print('S7c ad(Q) u = (%s) u + (%s) v ; ad(Q) v = (%s) u + (%s) v' % (Mu[0], Mu[1], Mv[0], Mv[1]))

X, Y = sp.symbols('X Y', commutative=False)
# 関係 yx = xy + x (yx) y を反復: yx = xy + x(xy + x(yx)y)y = ...
# 係数を可換な形式冪級数環 C[[t]], t = xy とみなして、yx の級数 z: z = t + t z (語の順序を保つ)
t = sp.symbols('t')
z = sp.symbols('z')
# 語 x^k y^k の生成級数。反復 n 回
zn = 0
for n in range(0, 8):
    zn = sp.expand(t + t*zn)  # z -> t + t z : z = t + t^2 + ... 
print('S8 iteration (n=8):', zn, ' (the sum starts at k>=1; a k=0 term would add 1 and give yx = 1 + ...)')
check('S8 注11 の和は k>=1', sp.expand(zn - sum(t**k for k in range(1, 9))) == 0)

# S9: ι 対合的反自己同型: ι(f*g) = ι(g)*ι(f)。多項式で係数の複素共役なし（実係数）なら反自己同型は順序反転
def rev(f):
    return f  # 可換多項式としての表示は同じ
okS9 = all(sp.expand(moy(g, f) - moy(g, f)) == 0 for f, g in test_pairs())
# ι(u*v) = v*u = u*v + hbar i
check('S9 ι(u*v) = v*u = u*v + hbar i （Moyal）', sp.expand(moy(v, u) - (moy(u, v) + I*h)) == 0)
print('ALL PASS' if ok else 'SOME FAIL')

# S6e: u,v を入れ替える SL(2) 元 (u,v)->(v,-u)  J = [[0,1],[-1,0]]
J = (0, 1, -1, 0)
for nm, pr in [('Moyal', moy), ('ΨDO', psi), ('Ψ̄DO', psib)]:
    bad = 0; ex = None
    for f, g in test_pairs():
        lhs = subst_lin(pr(f, g), J); rhs = pr(subst_lin(f, J), subst_lin(g, J))
        if sp.expand(lhs - rhs) != 0:
            bad += 1
            if ex is None: ex = (f, g, sp.expand(lhs - rhs))
    print('S6e %s が (u,v)->(v,-u) で不変か: 不一致 %d / %d' % (nm, bad, len(test_pairs())), (' 例: f=%s g=%s 差=%s' % ex) if ex else '')
# S6f: 正規順序 <-> 反正規順序: ΨDO の反対は Ψ̄DO。順序を入れ替える変換で ΨDO は Ψ̄DO に移るはず
bad = 0
for f, g in test_pairs():
    lhs = subst_lin(psi(f, g), J); rhs = psib(subst_lin(f, J), subst_lin(g, J))
    if sp.expand(lhs - rhs) != 0: bad += 1
print('S6f ΨDO を (u,v)->(v,-u) で引き戻すと Ψ̄DO になるか: 不一致', bad, '/', len(test_pairs()))

# S10: ad( (i/(2 hbar)) Q ) の (u,v) への作用行列と exp。Q = A u^2 + B v^2 + 2 C u v
kap = I/(2*h)
adu2 = sp.expand(kap*adu); adv2 = sp.expand(kap*adv)
Mu2 = sp.Matrix([[sp.Poly(adu2,u,v).coeff_monomial(u), sp.Poly(adv2,u,v).coeff_monomial(u)],
                 [sp.Poly(adu2,u,v).coeff_monomial(v), sp.Poly(adv2,u,v).coeff_monomial(v)]])
print('S10 ad((i/2hbar)Q) の行列 (列 = 像の係数, 基底 u,v):'); sp.pprint(Mu2)
# 期待: [[-C, -A],[ -B? ...]] 直接比較
cand = sp.Matrix([[-C_, -A_], [-B_, -C_]])
print('S10 候補 [[-C,-A],[-B,-C]] と一致:', sp.simplify(Mu2 - cand) == sp.zeros(2, 2))
# 行列式 = C^2 - A B = 判別式
print('S10 det =', sp.factor(Mu2.det()), ' ; 判別式 C^2-AB =', sp.factor(C_**2 - A_*B_))
# S10 exp(t M) を閉形式で表す（det M = A B - C^2 = -(C^2-AB)）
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
check('S10 級数 (t^12 まで): exp(t M) = cosh(t√Δ) I + sinh(t√Δ)/√Δ · M  （Δ = C^2-AB; M = ad((i/2hbar)Q) の行列 [[-C,A],[-B,C]]）', okS10)
