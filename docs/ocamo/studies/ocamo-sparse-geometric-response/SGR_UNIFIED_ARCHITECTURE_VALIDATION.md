# SGR unified architecture exploration · Validation deployment

Historical Test stays locked. Only free private CPU sessions are admitted. This is an execution record. Phase III remains conditional. Start from the [session readback](SGR_IV_SESSION_RECOVERY_AND_QUEUE_STATUS.md) and the [24-track baseline](SGR_EXTREME_SPARSITY_POPULATION_VALIDATION.md).

## Decision rules and scope

Measure five consecutive fresh estimates within 1° and maintenance without a later fresh violation. Report fresh coverage separately. For the fixed-call pilot, compare each mapping with Uniform on the same selected IDs and nominal support, on trajectories 000, 006, 012 and 018. Require no loss in confirmed or maintained counts and at most 0.1° increase in mean final error before expansion. Empty supports, reduced physical cardinality and underfilled calls must be identified separately. On full Validation use the prespecified paired scene/trajectory bootstrap, seed 1213, 10,000 replicates and one-sided 95% upper limits of 0.05 recovery loss and 0.1° final error increase. Inspect maintenance separately. CPU identity, clock boundaries and resource slots must match for a deployment claim.

- P0 reuses the eleven verified OW tracks and four existing Q3 pilot tracks. Q3 uses 1.25% and three neighbors to propose candidates and 2.5% and ten neighbors for final checking. Compare OU and OW separately with their exact arms. A matching percentage alone cannot establish timing parity.
- Nine first-epoch Gates run with the sensor tree ready, on two supports and two slots. Descriptor construction, prediction, selection and compression are charged. Edge gap requires neighbor eleven. This excludes initial tree construction.
- U1 pilot uses T2 and the nine scores sampled at the frame's nominal pose. Reuse that support for all ten mappings per source. Compare A, privileged B normalized by mean, rectified C, standardized bounded D at four amplitudes, centered rank E, standardized unit-temperature F and reversed G. The latter two bounded rank/reverse controls use 0.25. The raw OW records remain separate. Record degeneracies and losses of physical support from zero weights. This pilot shares nearest neighbors. Its build times cannot rank standalone policies.
- U2 pilot compares complete, visible, top 20% by Jacobian Frobenius norm and count-matched random pools. Intersect, refill by restricted T2 or seek a different binary support using three starts and at most eight exchanges. A separate full-pool search uses the same search limits. The finite proxy uses the 78 signed construction loss differences. Search failure gives no impossibility certificate. Held-out banks, extensions and timing remain separate gates.
- U3 first tests spatial supplementation of F2 MLP. U4 and U5 compare a rolling eight-step damped local solver with full versus certified neighbor queries on T2 Uniform. A strict half-gap radius with a pixel guard permits reuse of coordinates only. Distances and visibility are recomputed. Evaluate candidate steps on the true loss. The synthetic test had 280 certified accesses of 900 with equal final loss. Real checking overhead and fallback matter. Fixed-support diagnostics do not qualify a legal architecture.
- ALG-G is scheduled after a lane closes. Two matched epochs retain the original G0 first epoch and optimizer state. From matched initialization, mask explicit response derivatives and related moments, or keep compact residual/depth/gap/gradient channels, or extend them with local curvature and neighborhood channels. Zero masking measures information dependence. It cannot establish a descriptor extraction speedup. Retained X0 and observability proxies may still carry correlated information.
- U6, unified learning selection and the minimum-slot frontier depend on measured recovery. No state decision may consult true error. A complete frontier needs all preparation, model, selection, compaction, solver, verification and system time, shared operations counted once, and the 5/10/15/20/23.165933/50 ms trials on competitive systems. No minimum viable slot has been certified.

## Method checks

| Evidence | Transfer to this study and limitation |
|---|---|
| [Yi et al., CVPR 2018](https://openaccess.thecvf.com/content_cvpr_2018/papers/Yi_Learning_to_Find_CVPR_2018_paper.pdf) | Learned correspondence confidence can drive a weighted geometric estimate. Check calibration of the score against this loss independently. |
| [Xu et al., JMLR 2014](https://www.jmlr.org/papers/volume15/xu14a/xu14a.pdf) | Evaluate expensive features conditionally. Charge shared features once and count the cost of the cascade. |
| [Rusinkiewicz and Levoy, 2001](https://gfx.cs.princeton.edu/pubs/Rusinkiewicz_2001_EVO/index.php) and [Gelfand et al., 2003](https://gfx.cs.princeton.edu/gfx/pubs/Gelfand_2003_GSS/index.php) | Normal diversity and weakly constrained modes motivate complementary sets. Projected edge residuals require their own check. |
| [Zhao and Vela, IROS 2018](https://ieeexplore.ieee.org/document/8593641/) | Select for the pose system under a budget. Gradient outer products here are local proxies only. |
| [Zhang et al., Fast and Robust ICP](https://arxiv.org/abs/2007.07627) | Welsch majorization motivates aggregate local statistics. After projection linearization, verify actual descent. |
| [OA-LICalib](https://arxiv.org/abs/2205.03276) | Truncated directions can protect ill-constrained updates. LiDAR–IMU batch observability does not certify camera tracking. |
| [CalibNet](https://arxiv.org/abs/1803.08181), [LCCNet](https://openaccess.thecvf.com/content/CVPR2021W/WAD/papers/Lv_LCCNet_LiDAR_and_Camera_Self-Calibration_Using_Cost_Volume_Network_CVPRW_2021_paper.pdf), [CalibFormer](https://arxiv.org/abs/2311.15241) | Geometric supervision, matching volumes and cross-modal attention offer different routes to pose prediction. Their feature computation must be charged and none is a measured SGR baseline here. |
| [Theseus, NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/185969291540b3cd86e70c51e8af5d08-Abstract.html) | Differentiable structured solvers motivate learning low-dimensional controls. Discrete neighbor switches remain a separate issue. |
| [OCAMO and LTO](https://ieeexplore.ieee.org/document/10374278) | Preserve preselection, explicit monitoring and temporal memory in the original baseline. A different objective with the same update rule is a separate control. |

These comparisons motivate checks only. No novelty or generalization claim is made.

## First representative trajectory · 000

Forty frames, fixed 12 BOBYQA calls per frame. Values are final degrees with first five-output confirmation in parentheses, using one-based frame numbers. All confirmed arms in the table maintained. These are diagnostics with supports selected from privileged T2 except the last row. The learned score here is computed at the nominal pose. This is separate from the rolling legal budget experiment.

| Mapping | 2.5% | 5% |
|---|---:|---:|
| Uniform | 0.0549 (36) | 0.0431 (20) |
| Normalized Oracle | 0.1075 (21) | 0.0272 (14) |
| Positive T2 | 0.1770 (17) | 0.0505 (21) |
| Bounded 0.1 | 0.0712 (11) | 0.0220 (11) |
| Bounded 0.25 | 0.1845 (16) | 0.0240 (18) |
| Bounded 0.5 | 0.2447 (16) | 0.0158 (10) |
| Bounded 0.9 | 0.2557 (21) | 0.1488 (22) |
| Rank 0.25 | 0.0945 (28) | 0.0206 (23) |
| Softmax | 9.9945 (failed) | 10.4979 (failed) |
| Reversed 0.25 | 0.1047 (16) | 0.0367 (11) |
| F2 MLP Uniform | 10.6460 (failed) | 9.5041 (failed) |

Mean within-support Spearman correlation of T2 and original weights was 0.179 and 0.331 respectively. Reversed weighting also improved confirmation time here. Do not attribute the change to correct ranking or infer population gains.

The 20% sensitivity pool with privileged exchange finished at 0.0099° and 0.0122° with maintained recovery. Random pools under the same exchange budget failed at 7.7241° and 6.4015°. The full-pool exchange confirmed but relapsed at both ratios. Pool search is heuristic. The identical intersection and refill outcomes for current visibility and sensitivity require support overlap checks. No legal prefilter has been selected.

| Support | Certified feature accesses | Uncached / certified ms per local solve | Maximum absolute loss discrepancy | Final error |
|---|---:|---:|---:|---:|
| 2.5% | 5.66% | 10.585 / 10.115 | 5.69e-13 | 1.1454° |
| 5% | 8.48% | 15.976 / 15.480 | 9.10e-13 | 3.7375° |

Neither eight-step local arm confirmed. The maximum paired final rotation-vector difference per frame was below 4e-18 rad. The loss check uses direct exact evaluation at the returned candidate. Ordered timing is exploratory and excludes the independent audit. The solver comparison does not establish an end-to-end speedup.

R2 objects under `s3://ocamo-research/projects/ocamo/sparse-geometric-response/` require authorized read access. Check SHA-256 before decoding JSON.

- `runs/ocamo-sgr-u-selection-1797228699/track-000.json` · `78450b2e74e5c780b76917824a1319723119ca34f50c575c4e6b1ae767f4be00`
- `SGR_U_FIRST_TRACK_DIAGNOSTIC_fa16f60cde25.json` · `fa16f60cde2558e82cd80d5c554222b4fa3e012587f03b8200403056a14d5fe7`

Deployment snapshot `SGR_U_CONTINUATION_8631fdf6eb05.json` · `8631fdf6eb0595350d93db2d62417fcd6f11429683df5f36fc1a3837aa2f9274`. Read the source reference, then resolve the newest queue receipts. The existing local CLI control process must remain available for later submissions. No automatic Test access.
