# B1 and B1-d mathematical implementation

## Frozen objective and regional certificates

The prepared feature coordinates are `(X - t) @ R0` in row notation. A native rotvec `theta` gives current camera coordinates `p = Exp(theta).T @ p_nominal` in column notation. For each visible feature, the original loss is the negative sum of the ten Gaussian correlations with denominator 162. Invisible terms are zero. The frame objective sums weighted feature terms without dividing by the feature count. The original cameras use the projective denominator `z`. The implementation accepts off-diagonal intrinsic entries such as skew and requires the original pinhole depth row `[0, 0, 1]`.

The covering radius of a rotvec box is its Euclidean half diagonal about the box midpoint, capped at π. Lift the straight line between rotvec values through the exponential. With the standard rotation-angle metric, the right SO(3) Jacobian has singular values (1, 2|\sin(r/2)|/r, 2|\sin(r/2)|/r), all at most one. The length of the lifted path is therefore at most the rotvec distance. The geodesic distance is at most this path length. In particular a cube with a per-component 18° range is covered using `sqrt(3) × 18°` at the origin.

A relative rotation with angle at most (\rho) moves a camera point by at most (b=2\|p\|\sin(\rho/2)), obtained by resolving the point perpendicular to the rotation axis and applying the chord-length formula. Every frustum plane (n) therefore has an interval with center (n^Tp_c) and half width (\|n\|b). The lower left half-space includes its boundary. Depth and the upper right boundary are strict. An interval wholly on the invalid side of any plane certifies invisibility. Intervals wholly on the valid side of all planes certify visibility. Ambiguous boundary cases use the original projection test.

For homogeneous projection rows (k_a,k_z), let (u_{c,a}=k_a^Tp_c/z_c). The exact difference after a point displacement (s) is
\[
u_a(p_c+s)-u_{c,a}
=\frac{(k_a-u_{c,a}k_z)^Ts}{z_c+k_z^Ts}.
\]
For (z_c>b), Cauchy–Schwarz gives the image-displacement bound
\[
\eta=\frac{b}{z_c-b}
\sqrt{\sum_{a=1}^2\|k_a-u_{c,a}k_z\|^2}.
\]
This is the protocol's no-skew expression when (k_z=[0,0,1]^T) and the intrinsic has no skew. Crossing the camera plane invalidates the finite bound. The implementation uses a conservative float64 allowance for the projection, half-space, center-distance and accumulation computations. Uncertain near-boundary points fall back to the original calculation.

Moving an image center by at most (\eta) changes the distance to each fixed edge by at most (\eta). The same holds for order statistics of all those distances. If the center's 11th and 10th distances differ by more than (2\eta), all ten original edges remain closer than every outsider. Otherwise any possible top-ten edge lies within center-radius (d_{10}+2\eta), since the ten original edges give a witness that the new tenth radius is at most (d_{10}+\eta). A square tile uses the same result with half its diagonal as (\eta). Distances and Gaussian terms are recomputed at the candidate, and oversized sets use exact tree queries. Equal-distance ties may exchange edge IDs without changing the sorted distance vector or objective.

For a lower bound, every ordered candidate distance is at least (\max(0,d_j(p_c)-\eta)). The negative Gaussian is monotonically increasing in distance. Summing these ten lower terms gives a lower bound whenever the feature is visible, and the same bound applies when its term becomes zero. Certified invisible features contribute zero. Without a finite image bound, use −10. Tiny negative frozen weights are preserved in exact evaluation and use the zero upper feature bound for their contribution to the weighted lower bound. The admissible mean and box deviations follow the archived Numerical Oracle's (2\times10^{-7}) tolerance. A prefix averages its per-frame bounds from the same observed support. The bound alone makes no statement about future observations.

## Complete Hessian and coordinate conversion

Let (E_a=[e_a]_\times) be the standard skew generators. The camera point after a right correction is (p(\delta)=\mathrm{Exp}(-\delta)p). Its first derivative is (-E_ap) and its symmetric second derivative is ((E_aE_b+E_bE_a)p/2), directly from the matrix exponential series. For each projected coordinate write (q=k^Tp(\delta)), (z=k_z^Tp(\delta)), (u=q/z). Then
\[
u_a=(q_a-u z_a)/z, \qquad
u_{ab}=(q_{ab}-u z_{ab}-u_a z_b-u_b z_a)/z.
\]
Combining these expressions with the image Gaussian gradient and Hessian gives
\[
g=J^Tg_u,\qquad H=J^TH_uJ+\sum_i g_{u,i}\nabla^2u_i.
\]
Omitting the second term would discard the curvature of projection and rotation. The implementation includes it.

At nonzero native rotvec (	heta), the derivative of (\delta(u)=\log(\mathrm{Exp}(-\theta)\mathrm{Exp}(\theta+u))) at (u=0) is (J_r(\theta)). The symmetric second derivative is the symmetric part of the differential of (J_r), since the antisymmetric commutator from the inverse differential of Exp cancels between the two indices. The native scalar Hessian is (J_r^THJ_r+g\cdot \mathrm{sym}(D J_r)). The code uses the analytic derivative of (J_r=I-A[\theta]_\times+B[\theta]^2_\times), with stable small-angle series. Synthetic mixed second differences exercise both coordinates at a nonzero rotvec and with skewed intrinsic geometry.

Analytic response refers to the current fixed branch. It is a separate optimization method. D-Hybrid requires both independently frozen development approval and an unchanged visibility/neighbor certificate throughout the requested region. Its default is finite-difference fallback until approval exists. Native D-FD uses the unchanged 0.001 rad stencil and reports signed second differences. The original tracker still takes absolute values at its original step.

## Local verification and remaining evidence

Run `python -B -m unittest discover -s tests -p 'test_b1_exact.py' -v` from the candidate directory. The synthetic checks compare exact kernels across all certified strategies, test image boundaries and degeneracies, verify geodesic region containment, test negative roundoff weights and cover candidate membership, projection bounds and both coordinate derivatives.

A separate 40-frame synthetic replay used the locally retained, unchanged `PaperTracker` and scalar objective from `ocamo/full_method/core.py`. The retained source digest was `16e9b2f75ec883b3d597229d9209bbcc8d1ad6d831a22d94b6b7e77eea56524b`. Both paths made 280 calls, accepted 30 updates and agreed to (5.17\times10^{-15}) rad on the recorded native coordinate trajectory. This is synthetic tracker evidence from an archived source copy. The matching immutable checkout and real 12-track comparisons still require cloud input and execution authorization. Preparation strategies and speed gains cannot be selected from synthetic timings.

[Foundation protocol and implementation context](https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/1c8191b73eedd34561733a2536c5ff2b463bbba8/docs/ocamo/studies/conditional-audit-optimization-cloud-2026-11-27/LINE-B.md)
