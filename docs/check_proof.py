"""Exact SymPy checks of the algebra in proof.md (symbolic, no floating point)."""
import sympy as sp

x, y, z, t = sp.symbols("x y z t")
R = sp.Rational

# 1. A conic restricted to the circle is a quartic in t = tan(phi/2); if it vanishes identically it is the circle.
c = sp.symbols("c0:6")
conic = c[0]*x*x + c[1]*x*y + c[2]*y*y + c[3]*x + c[4]*y + c[5]
num = sp.cancel(conic.subs({x: (1 - t*t)/(1 + t*t), y: 2*t/(1 + t*t)}) * (1 + t*t)**2)
p = sp.Poly(num, t)
assert p.degree() == 4                                   # so >= 5 roots force it to be identically zero
sol = sp.solve(p.coeffs(), c, dict=True)[0]
ratio = sp.factor(conic.subs(sol) / (x*x + y*y - 1))     # solve() picks which c stays free
assert ratio != 0 and not ratio.has(x, y) and len(ratio.free_symbols) == 1
print("2D: quartic; only conic containing the circle is a multiple of x^2+y^2-1")

# 2. Parameter counts: (c, B) modulo O(D) equals the number of monomials.
for D, m in [(2, 5), (3, 9)]:
    assert D + D*D - D*(D - 1)//2 == m == D*(D + 1)//2 + D
print("parameter counts 5 (2D) and 9 (3D)")

def pt2(a):
    return [(1 - a*a)/(1 + a*a), 2*a/(1 + a*a)]

def pt3(a, b):                                           # rational point on the sphere
    d = 1 + a*a + b*b
    return [2*a/d, 2*b/d, (a*a + b*b - 1)/d]

def rank(pts):
    D = len(pts[0])
    return sp.Matrix([[u[i]*u[j] for i in range(D) for j in range(i, D)] + list(u) for u in pts]).rank()

# 3. Exact ranks
five = [pt2(R(a)) for a in (0, 1, 2, -3, R(1, 3))]
assert rank(five) == 5 and rank(five[:4]) == 4
nine = [pt3(R(a), R(b)) for a, b in [(0, 0), (1, 0), (0, 2), (3, 1), (-1, 2), (2, -3), (R(1, 2), R(1, 3)), (-2, -1), (1, 4)]]
assert rank(nine) == 9 and rank(nine[:8]) == 8
print("exact: 5 circle points rank 5; a 9-point sphere example has rank 9")

# 4. Degenerate sets
def band(h, n):                                          # n rational points on the circle z = h
    r = sp.sqrt(1 - h*h)
    return [[r*u, r*v, h] for u, v in (pt2(R(a, 7)) for a in range(1, n + 1))]

two = band(R(3, 5), 7) + band(R(-5, 13), 7)
assert rank(two) < 9
b711 = band(R(3, 5), 7) + band(R(-5, 13), 1) + band(R(7, 25), 1)
assert rank(b711) == 7
anti = nine[:5] + [[-v for v in u] for u in nine[:5]]
assert rank(anti) == 8
print("exact: two bands rank", rank(two), "; 7/1/1 bands rank 7; 5 antipodal pairs rank 8")
