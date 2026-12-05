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

**Oscillator wander is not needed.** The proof never uses $\mathrm{rank}\,A=D+1$. The constant vector $\mathbf 1$ is in $W'$ by construction, so the result holds even if $\theta_n\equiv0$ or $\theta_n$ is a linear function of $b_n$. This differs from the original sketch, which assumed rank-3 data. This is the **sufficiency** direction only. The minimum count (necessity, below) does depend on $\theta_n$ being free: see "Scope of the minimum count".

## Local theorem and null-space dimension

An infinitesimal change is invisible iff $\delta\theta_n+\kappa\,\delta b_n\cdot u_k+\kappa\, b_n\cdot\delta u_k=0$, with $u_k^\top\delta u_k=0$. So $b_n^\top\delta u_k\in W$ (as a vector over $k$) for every $n$, and by (M) $\delta u_k=q+Pu_k$. Tangency reads
$$u_k^\top S u_k+q^\top u_k=0,\qquad S=\tfrac12(P+P^\top).$$
This is $m$ unknowns ($5$ or $9$), one linear equation per emitter. The antisymmetric part of $P$ is the rotation gauge. If $V$ has full column rank, each solution $(S,q)\ne0$ is a non-rotation deformation ($q+Su_k=\Omega u_k$ with $\Omega$ antisymmetric forces $q=0$, $S=\Omega=0$). Therefore

$$\dim\ker J=\tfrac{D(D-1)}2+\big(m-\mathrm{rank}\,M(U)\big).$$

## Necessity

**(Q) is necessary** (given $V$ full rank). Let $g$ be a vanishing quadratic not proportional to $|x|^2-1$ and $f_t=|x|^2-1+tg$. For small $t$ the quadratic part $I+tS$ is positive definite, so $f_t=0$ is an ellipse/ellipsoid, writable as $|c_t+B_tx|^2=1$ and passing through all $u_k$. Then $u'_k=c_t+B_tu_k$ fits the data, with $A'$ obtained by the inverse linear map. $B_t$ is not orthogonal for $t\ne0$ (otherwise $g$ would reduce to a hyperplane through all $u_k$, contradicting full rank of $V$). So there is a continuum.

*This construction needs $\theta_n$ free at every epoch.* The alternative solution has $b'_n=B_t^{-\top}b_n$ and $\theta'_n=\theta_n-\kappa\,b'_n\cdot c_t$, so it changes the oscillator phase by a term that follows the motion. If $\theta_n$ is constrained (known, or a constant offset and drift), that change is not allowed for generic motion unless $c_t=0$. Only quadrics through the $u_k$ with no linear part then survive: $u^\top S u=0$, with 3 unknowns in 2D and 6 in 3D.

**(M) is necessary.** If all $b_n$ lie in a proper subspace $E$, the data depend on $u_k$ only through its projection onto $E$, and that only up to an affine map absorbed by $\theta_n, b_n$. The directions then have free parameters for any $K$.

## When (Q) holds

**2D.** (Q) holds iff there are at least 5 distinct directions. On the circle a quadratic restricts to a trigonometric polynomial of degree 2. With $t=\tan(\varphi/2)$ (rotated so no $u_k$ is at $\varphi=\pi$) it is a quartic divided by $(1+t^2)^2$. Five roots make it vanish identically, so the quadratic is a multiple of $x^2+y^2-1$. With $K\le4$, $M$ has fewer rows than columns. Hence the minimum is **$K=5$**.

**3D.** $K\ge9$ is necessary ($M$ has 9 columns), and generic sets of 9 directions satisfy (Q) (one exact example is verified in `check_proof.py`, so the determinant is not identically zero). **$K\ge9$ is not sufficient.** (Q) fails whenever all directions lie on a quadric other than the sphere.

## Scope of the minimum count (C2b wording for the proposal)

**Five emitters (2D), or nine in general position (3D), are the minimum when the oscillator phase is an arbitrary unknown at each epoch. Given a known oscillator spectrum, fewer emitters are weakly informative: 16–17° against 0.13° held-out error at the fitted Pluto noise level, about 130× worse. That is useless in practice, but not impossible.**

- **Why it is not a contradiction.** The theorem and the necessity argument treat $\theta_n$ as an arbitrary unknown at each epoch. The receivers' phase is not arbitrary: it is a continuous oscillator with known statistics. A bound that uses this (raw single differences, offset and drift unknown, phase noise with the fitted spectrum, `cpsfm/bound_raw.py`) is finite below the minimum.
- **Numbers** (`results/wp3/bound_check.json`; simulation, 2D, 915 MHz, rotary arm, 20 dB, 60° target): K = 3: 17.3°, K = 4: 16.2°, K = 5: 0.128° (0.134° for the per-epoch-free model).
- **How informative depends entirely on oscillator stability.** Same geometry:

| oscillator | K = 3 | K = 4 | K = 5 |
|---|---|---|---|
| ideal (only a constant phase and frequency offset unknown) | 0.21° | 0.16° | 0.12° |
| fitted Pluto spectrum (nominal) | 17.3° | 16.2° | 0.128° |
| −80 dBc/Hz stress spectrum | 198° | 178° | 0.43° |

- **Counts with a constrained oscillator** (Fisher rank, generic motion, `tools/c2b_constrained.py`, `results/wp2/c2b_constrained.json`; numerical, not proven): with $\theta_n$ known, or offset plus drift, the minimum drops to **3 (2D) and 6 (3D)**. This matches the $c_t=0$ count above. With $\theta_n$ free per epoch the same code gives 5 and 9.
- **Consequence for the proposal.** "Five is the minimum" is a statement about the per-epoch-free model, which is what the solver uses. It is not a physical limit. With much more stable oscillators than the Pluto's, a solver that models the oscillator could work with fewer emitters. No such solver was built.
- **Near field is a different count.** See `results/FINDINGS.md`, near-field section: rank minimum 4 (2D) and 5 (3D), but usable only from 5 and 9.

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

- Far field only. Near-field identifiability was checked numerically, not proven (FINDINGS, near-field section).
- The minimum count assumes the oscillator phase is free at every epoch (see "Scope of the minimum count").
- Noise-free. Nothing here bounds the error under noise or multipath.
- Phases are assumed unwrapped (integers known, or changes tracked without cycle slips).
- $K$ is the number of distinct directions. The gauge includes reflection as well as rotation.
- The data model assumes $\theta_n$ is common to all emitters at epoch $n$. TDMA slot drift (WP3) breaks this unless corrected.
