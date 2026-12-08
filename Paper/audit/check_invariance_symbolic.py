"""Symbolic verification of the identities stated in Section 3 of manuscript.tex.

Covers, for generic C^2 functions psi_i, psi_j of the weight x (no numerical values of psi):
  * Prop. 1: k(1+e)=1+b, k(1-e)=1-s, e<1 iff s<1; the weight map (eq:map).
  * Cor. 1: exact and first-order formulas for x-y and dx/dy.
  * Prop. 2 (a),(b),(c): gradient-constraint identities, invariance of the coupling term,
    F_i[phi](y(x)) = F_i[psi](x) and N_i[phi](y(x)) = N_i[psi](x), where
    phi(y(x)) = psi(x) - log D(x), D = 1 + (k-1)x, y = kx/D.
    The proof in the paper argues by pathwise equivalence; this script instead differentiates
    with the chain rule, so it is an independent check.
  * Section 4: Ito generator of g = W^theta e^{theta psi}/theta and the sign of the time factor.
  * Prop. 3 example, Remark 2 reversed-fee order, and the GGMS special case (b,s)=(0,eps).
Run:  python3 -I check_invariance_symbolic.py      (needs sympy)
Exit status 0 iff every difference simplifies to exactly 0.
"""
import sympy as sp

x = sp.symbols('x', real=True)
b, s = sp.symbols('b s', nonnegative=True)
r, mu = sp.symbols('r mu', real=True)
gam, sig = sp.symbols('gamma sigma', positive=True)
q, beta = sp.symbols('q_ij beta', real=True)
theta = 1 - gam

k = 1 + (b - s) / 2
e = (b + s) / (2 * k)
D = 1 + (k - 1) * x
y = k * x / D
psi_i, psi_j = sp.Function('psi_i')(x), sp.Function('psi_j')(x)

fails = []


def zero(name, expr):
    v = sp.simplify(sp.together(expr))
    ok = v == 0
    print(f"{'OK  ' if ok else 'FAIL'} {name}" + ("" if ok else f"  -> {v}"))
    if not ok:
        fails.append(name)


print("sympy", sp.__version__)
print("--- Proposition 1: quoting identities and weight map")
zero("k(1+e) - (1+b)", k * (1 + e) - (1 + b))
zero("k(1-e) - (1-s)", k * (1 - e) - (1 - s))
zero("1 - e - (1-s)/k   (so e<1 iff s<1, given k>0)", 1 - e - (1 - s) / k)
zero("2k - (2 + b - s)   (adding the identities forces k)", 2 * k - (2 + b - s))
zero("2ke - (b + s)      (subtracting forces ke)", 2 * k * e - (b + s))
zero("x(y(x)) - x", y / (k - (k - 1) * y) - x)
zero("y'(x) - k/D^2", sp.diff(y, x) - k / D**2)

print("--- Corollary 1: apparent displacement")
Y = sp.symbols('Y')
x_of_y = Y / (k - (k - 1) * Y)
zero("x - y exact formula", (x_of_y - Y) + (k - 1) * Y * (1 - Y) / (k - (k - 1) * Y))
zero("dx/dy exact formula", sp.diff(x_of_y, Y) - k / (k - (k - 1) * Y)**2)
eps = sp.symbols('epsilon')            # eps = k-1
xy = (Y / ((1 + eps) - eps * Y)) - Y
zero("x - y = -(k-1) y(1-y) + O((k-1)^2): first-order coefficient",
     sp.diff(xy, eps).subs(eps, 0) + Y * (1 - Y))
dxdy = (1 + eps) / ((1 + eps) - eps * Y)**2
zero("dx/dy = 1 + (k-1)(2y-1) + O((k-1)^2): first-order coefficient",
     sp.diff(dxdy, eps).subs(eps, 0) - (2 * Y - 1))

print("--- Proposition 2: value-function, constraint and QVI identities")


def phi_derivs(psi):
    ph = psi - sp.log(D)
    d1 = sp.diff(ph, x) / sp.diff(y, x)
    d2 = sp.diff(d1, x) / sp.diff(y, x)
    return ph, d1, d2


ph_i, ph1_i, ph2_i = phi_derivs(psi_i)
ph_j, _, _ = phi_derivs(psi_j)
psi1_i, psi2_i = sp.diff(psi_i, x), sp.diff(psi_i, x, 2)

# intermediate identities used in the proof of (a)
zero("D + k e x - (1 + b x)", D + k * e * x - (1 + b * x))
zero("D - k e x - (1 - s x)", D - k * e * x - (1 - s * x))
zero("(k-1)(1+bx) + ke - bD", (k - 1) * (1 + b * x) + k * e - b * D)
zero("(k-1)(1-sx) - ke + sD", (k - 1) * (1 - s * x) - k * e + s * D)
zero("phi'(y) - (D^2 psi' - (k-1) D)/k", ph1_i - (D**2 * psi1_i - (k - 1) * D) / k)

buy_old, sell_old = b / (1 + b * x) - psi1_i, psi1_i + s / (1 - s * x)
buy_new, sell_new = e / (1 + e * y) - ph1_i, ph1_i + e / (1 - e * y)
zero("(a) buy slack:  new - (D^2/k) old", buy_new - D**2 / k * buy_old)
zero("(a) sell slack: new - (D^2/k) old", sell_new - D**2 / k * sell_old)
zero("(b) (phi_j - phi_i) - (psi_j - psi_i)", (ph_j - ph_i) - (psi_j - psi_i))


def F(var, p1, p2, drift_mu):
    G = r + var * (drift_mu - r) - gam * sig**2 * var**2 / 2
    dr = var * (1 - var) * (drift_mu - r - gam * sig**2 * var)
    a = sig**2 * var**2 * (1 - var)**2 / 2
    return G + dr * p1 + a * (p2 + theta * p1**2)


F_old, F_new = F(x, psi1_i, psi2_i, mu), F(y, ph1_i, ph2_i, mu)
C_old = q / theta * (sp.exp(theta * (psi_j - psi_i)) - 1)
C_new = q / theta * (sp.exp(theta * (ph_j - ph_i)) - 1)
zero("(c) F_i[phi](y(x)) - F_i[psi](x)", F_new - F_old)
zero("(c) C_i[phi] - C_i[psi]", C_new - C_old)
zero("(c) N_i[phi](y(x)) - N_i[psi](x)", (F_new + C_new) - (F_old + C_old))

print("--- Section 4: Ito generator and sign of the time factor")
W, t, T = sp.symbols('W t T', positive=True)
psi = sp.Function('psi')(x)
g = W**theta * sp.exp(theta * psi) / theta
dW, sW = W * (r + x * (mu - r)), W * x * sig
dx, sx = x * (1 - x) * (mu - r - x * sig**2), x * (1 - x) * sig
Lg = (dW * sp.diff(g, W) + dx * sp.diff(g, x)
      + sp.Rational(1, 2) * (sW**2 * sp.diff(g, W, 2) + 2 * sW * sx * sp.diff(g, W, x) + sx**2 * sp.diff(g, x, 2)))
zero("Ito: (L g)/g - theta*F[psi]  (no switching; jumps add theta*C)",
     Lg / g - theta * F(x, sp.diff(psi, x), sp.diff(psi, x, 2), mu))

# V(t) = e^{c theta beta (T-t)} g.   eq:obj: (1/(theta T)) log V(0)/g -> c*beta, so c = +1 is forced.
for c in (+1, -1):
    V = sp.exp(c * theta * beta * (T - t)) * g
    Vt_over_V = sp.simplify(sp.diff(V, t) / V)                 # = -c*theta*beta
    rate = sp.simplify(sp.expand_log(sp.log(V / g).subs(t, 0), force=True) / (theta * T))   # = c*beta
    # V_t + L V = 0 with L g = theta g (F + C)  =>  F + C = -V_t/(theta V)
    implied = sp.simplify(-Vt_over_V / theta)
    verdict = "consistent with eq:obj and eq:qvi (F+C-beta=0)" if (rate - beta) == 0 and (implied - beta) == 0 \
        else "INCONSISTENT: growth rate is -beta and the equation would read F+C+beta=0"
    print(f"c={c:+d}:  d_t V / V = {Vt_over_V};  (1/(theta T)) log(V(0)/g) = {rate};  HJB gives F+C = {implied}  ->  {verdict}")
    if c == +1 and ((rate - beta) != 0 or (implied - beta) != 0):
        fails.append("time-factor sign c=+1")
    if c == -1 and ((rate + beta) != 0 or (implied + beta) != 0):
        fails.append("time-factor sign c=-1 diagnosis")

print("--- Proposition 3 example, Remark 2, GGMS special case")
for (bb, ss) in [(sp.Rational(12, 1000), sp.Rational(8, 1000)), (sp.Rational(22, 1000), sp.Rational(18, 1000))]:
    kk = 1 + (bb - ss) / 2
    print(f"   (b,s)=({bb},{ss}): k={kk}={float(kk)}, e={float((bb+ss)/(2*kk)):.5f}")
    zero(f"   k = 1.002 for ({bb},{ss})", kk - sp.Rational(1002, 1000))
d_rev = (b + s) / (2 + b - s) - (b + s) / (2 - b + s)
zero("Remark 2: e(b,s) - e(s,b) + (b^2 - s^2)/2 is O(third order)",
     sp.series(sp.simplify((d_rev + (b**2 - s**2) / 2).subs({b: eps * b, s: eps * s})), eps, 0, 3).removeO())
epsl = sp.symbols('varepsilon', positive=True)
k_g, e_g = k.subs({b: 0, s: epsl}), e.subs({b: 0, s: epsl})
zero("GGMS market ask=S, bid=(1-eps)S is (b,s)=(0,eps): k = 1 - eps/2", k_g - (1 - epsl / 2))
zero("GGMS market: e = eps/(2-eps)", e_g - epsl / (2 - epsl))
zero("GGMS market: k(1+e) = 1 and k(1-e) = 1-eps", (k_g * (1 + e_g) - 1) + (k_g * (1 - e_g) - (1 - epsl)))

print("\nALL IDENTITIES VERIFIED" if not fails else f"\nFAILURES: {fails}")
raise SystemExit(1 if fails else 0)
