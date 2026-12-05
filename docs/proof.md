# Identifiability of carrier-phase structure from motion (far field)

## Setting

$K$ emitters, unit directions $u_k\in S^{D-1}$, $D\in\{2,3\}$. After single-differencing two receivers,

$$y_k[n] = \theta_n + \kappa\, b_n\cdot u_k = a_n^\top v_k,\qquad a_n=(\theta_n,\kappa b_n),\; v_k=(1,u_k).$$

In matrix form $Y^\top = V A^\top$, with $V\in\mathbb R^{K\times(D+1)}$ (rows $v_k^\top$) and $A\in\mathbb R^{N\times(D+1)}$ (rows $a_n^\top$). Data are noise-free.

**(M) Motion.** The $b_n$ span $\mathbb R^D$.
**(Q) Directions.** The only quadratic polynomials vanishing at every $u_k$ are multiples of $|x|^2-1$.

Equivalently, the $K\times m$ matrix with rows $\big(u_iu_j\,(i\le j),\;u_i\big)$ has full column rank, $m=5$ ($D=2$) or $9$ ($D=3$). (A vanishing quadratic with constant term $r$ becomes constant-free after adding $r(|x|^2-1)$.) (Q) implies that $V$ has full column rank, since a hyperplane $\ell(x)=0$ through all $u_k$ would give the vanishing quadratics $x_i\,\ell(x)$.

## Theorem (global)

Under (M) and (Q), any $(\theta', b', u')$ with $|u'_k|=1$ producing the same data satisfies $u'_k=Ru_k$, $b'_n=Rb_n$, $\theta'_n=\theta_n$ with $R\in O(D)$.

**Proof.** Let $W=\mathrm{col}\,V$ and $W'=\mathrm{col}\,V'$, so $\dim W=D+1\ge\dim W'$. Each data vector $y_n=(y_k[n])_k = \theta_n\mathbf 1+\kappa U b_n$ lies in $W'$, and $\mathbf 1\in W'$. Hence $\kappa U b_n\in W'$ for all $n$, and by (M) every column of $U$ is in $W'$. So $W\subseteq W'$, therefore $W=W'$. Consequently the columns of $U'$ lie in $\mathrm{col}[\mathbf 1\;U]$:
$$u'_k=c+Bu_k .$$
Because $W'$ has dimension $D+1$, $B$ is invertible. Unit norm gives $f(x)=|c+Bx|^2-1=0$ at every $u_k$. By (Q), $f(x)=s(|x|^2-1)$:
$$B^\top B=sI,\qquad B^\top c=0,\qquad |c|^2-1=-s.$$
$B$ invertible gives $s>0$ and $c=0$, hence $s=1$ and $B\in O(D)$. Then $V'$ has full column rank and $V'A'^\top=VA^\top$ fixes $\theta'=\theta$, $b'=Bb$. $\qquad\blacksquare$

**Oscillator wander is not needed.** The proof never uses $\mathrm{rank}\,A=D+1$. The constant vector $\mathbf 1$ is in $W'$ by construction, so the result holds even if $\theta_n\equiv0$ or $\theta_n$ is a linear function of $b_n$. This differs from the original sketch, which assumed rank-3 data.

## Local theorem and null-space dimension

An infinitesimal change is invisible iff $\delta\theta_n+\kappa\,\delta b_n\cdot u_k+\kappa\, b_n\cdot\delta u_k=0$, with $u_k^\top\delta u_k=0$. So $b_n^\top\delta u_k\in W$ (as a vector over $k$) for every $n$, and by (M) $\delta u_k=q+Pu_k$. Tangency reads
$$u_k^\top S u_k+q^\top u_k=0,\qquad S=\tfrac12(P+P^\top).$$
This is $m$ unknowns ($5$ or $9$), one linear equation per emitter. The antisymmetric part of $P$ is the rotation gauge. If $V$ has full column rank, each solution $(S,q)\ne0$ is a non-rotation deformation ($q+Su_k=\Omega u_k$ with $\Omega$ antisymmetric forces $q=0$, $S=\Omega=0$). Therefore

$$\dim\ker J=\tfrac{D(D-1)}2+\big(m-\mathrm{rank}\,M(U)\big).$$

## Necessity

**(Q) is necessary** (given $V$ full rank). Let $g$ be a vanishing quadratic not proportional to $|x|^2-1$ and $f_t=|x|^2-1+tg$. For small $t$ the quadratic part $I+tS$ is positive definite, so $f_t=0$ is an ellipse/ellipsoid, writable as $|c_t+B_tx|^2=1$ and passing through all $u_k$. Then $u'_k=c_t+B_tu_k$ fits the data, with $A'$ obtained by the inverse linear map. $B_t$ is not orthogonal for $t\ne0$ (otherwise $g$ would reduce to a hyperplane through all $u_k$, contradicting full rank of $V$). So there is a continuum.

**(M) is necessary.** If all $b_n$ lie in a proper subspace $E$, the data depend on $u_k$ only through its projection onto $E$, and that only up to an affine map absorbed by $\theta_n, b_n$. The directions then have free parameters for any $K$.

## When (Q) holds

**2D.** (Q) holds iff there are at least 5 distinct directions. On the circle a quadratic restricts to a trigonometric polynomial of degree 2. With $t=\tan(\varphi/2)$ (rotated so no $u_k$ is at $\varphi=\pi$) it is a quartic divided by $(1+t^2)^2$. Five roots make it vanish identically, so the quadratic is a multiple of $x^2+y^2-1$. With $K\le4$, $M$ has fewer rows than columns. Hence the minimum is **$K=5$**.

**3D.** $K\ge9$ is necessary ($M$ has 9 columns), and generic sets of 9 directions satisfy (Q) (one exact example is verified in `check_proof.py`, so the determinant is not identically zero). **$K\ge9$ is not sufficient.** (Q) fails whenever all directions lie on a quadric other than the sphere.

## Corollaries and degenerate cases

| Case | Result | Reason |
|---|---|---|
| Radial-only motion ($b_n\parallel e$) | fails, any $K$ | (M) |
| Planar motion, plane through zero baseline | fails, any $K$ | (M) |
| 3D, one elevation band | fails | $V$ rank deficient |
| 3D, two elevation bands | fails | quadric $(z-h_1)(z-h_2)$ |
| 3D, any two plane sections (tilted circles) | fails | product of the two planes |
| 3D, 9 emitters with 7 on one circle | fails, even with 3 bands | a circle imposes at most 5 independent conditions; $5+1+1<9$ |
| 3D, all emitters in exact antipodal pairs | needs $\ge6$ pairs ($K\ge12$) | $S$ and $q$ equations decouple: needs rank 6 and rank 3 |
| 2D antipodal pairs, $\ge5$ distinct | identifiable | 2D result |
| Clustered or near-degenerate directions | identifiable but ill-conditioned | continuity |

## Phase changes (integer-free)

With only $y_k[n]-y_k[0]=(a_n-a_0)^\top v_k$, apply everything above to $a_n-a_0$. (M) becomes: **the baseline changes $b_n-b_0$ span $\mathbb R^D$**. This is stronger. A straight linear stage that does not pass through zero baseline satisfies (M) with integers resolved but fails with phase changes. The same holds for level flight with a fixed height difference. The starting baseline $b_0$ is not determined by this step.

## Numerical evidence (simulation, `results/wp2/full.json`, seed 0)

Every prediction above was checked by a Fisher-rank Monte Carlo over $10^5$ random geometries per case, and by multi-start LM (500 geometries, 200 starts, noise-free).

- **Thresholds:** 0% identifiable below $K=5$ (2D) and $K=9$ (3D), 100% at and above them. Rank and prediction (Q)+(M) agree in ≥99.3% of draws in every case; the disagreements are borderline-conditioned geometries (sector clusters).
- **Degenerate cases:** every row of the table above behaves as stated, including 7/1/1 bands (0%) and antipodal 3D (10 fail, 12 pass).
- **Phase changes only:** an offset line (2D) or level flight (3D) fails integer-free, as stated.
- **Uniqueness:** at $K\ge5$ (2D) and $K\ge9$ (3D) every converged start reaches one solution modulo $O(D)$, and it is the truth. Below that there are as many distinct solutions as starts. The same holds with $\theta\equiv0$.
- **Tolerance stability:** results are unchanged for rank tolerances $10^{-8}$ to $10^{-11}$, except borderline sector clusters (2D, $K=5$: 99.73% to 100%).

## Limits of this proof (not covered)

- Far field only. Near-field curvature is not analysed.
- Noise-free. Nothing here bounds the error under noise or multipath.
- Phases are assumed unwrapped (integers known, or changes tracked without cycle slips).
- $K$ is the number of distinct directions. The gauge includes reflection as well as rotation.
- The data model assumes $\theta_n$ is common to all emitters at epoch $n$. TDMA slot drift (WP3) breaks this unless corrected.
