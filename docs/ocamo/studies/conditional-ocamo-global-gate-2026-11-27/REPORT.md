# Minimal global oracle gate

**Decision: inconclusive coverage. The provisional training gate did not pass.** The GT-neighborhood solution ranked first in all 12 sampled trajectories, and no evaluated pose outside 1° beat it. Only **2/12** trajectories had at least three distinct endpoints passing the final local poll, including two distant endpoints. The gate requires **9/12** with adequate coverage and a top-three GT-neighborhood rank. No systematic severe objective failure was observed among the candidates tested. The short search left distant coverage too sparse to recommend training on the basis of this gate.

## Outcome on the frozen 12 trajectories

Twelve independent scenes were chosen by a predeclared SHA-256 order and assigned two runs per camera across all six camera channels. Each run used all 40 original observations and the frozen numerical weights at `δ = 0.01°`.

| Case | Camera | Best near / distant error (°) | Best overall minus GT | Distant minus near, original / scaled | Distinct endpoints | GT-near rank | Adequate |
|---|---|---:|---:|---:|---:|---:|:---:|
| G01 | FRONT | 0 / 1.252 | 0 | 666.65 / 13.42 | 2 | 1 | No |
| G02 | FRONT_LEFT | 0 / 1.050 | 0 | 340.47 / 6.86 | 1 | 1 | No |
| G03 | FRONT_RIGHT | 0 / 1.032 | 0 | 245.89 / 4.95 | 1 | 1 | No |
| G04 | BACK | 0.005 / 1.018 | −0.007422 | 734.09 / 14.78 | 1 | 1 | No |
| G05 | BACK_LEFT | 0 / 1.069 | 0 | 328.50 / 6.62 | 3 | 1 | Yes |
| G06 | BACK_RIGHT | 0 / 1.168 | 0 | 542.03 / 10.92 | 1 | 1 | No |
| G07 | FRONT | 0 / 1.329 | 0 | 442.75 / 8.92 | 1 | 1 | No |
| G08 | FRONT_LEFT | 0 / 1.107 | 0 | 491.65 / 9.90 | 4 | 1 | Yes |
| G09 | FRONT_RIGHT | 0 / 1.201 | 0 | 724.28 / 14.59 | 1 | 1 | No |
| G10 | BACK | 0 / 1.075 | 0 | 886.34 / 17.85 | 1 | 1 | No |
| G11 | BACK_LEFT | 0 / 1.600 | 0 | 703.80 / 14.17 | 2 | 1 | No |
| G12 | BACK_RIGHT | 0 / 1.003 | 0 | 324.63 / 6.54 | 1 | 1 | No |

The best overall candidate came from within 1° in every case. G04 was the only best overall candidate below GT, by **−0.0001495** in scaled units. The smallest best-distant gap was **+245.89** original units, or **+4.95** scaled. The best evaluated distant pose can be a search probe near the 1° boundary. Among distinct distant endpoints that also passed the local poll, the closest loss competitor was **+841.41** original units above its first-ranked near-GT endpoint, or **+16.94** scaled. Every archived Ceiling wrong candidate that beat GT under the original unweighted loss was worse than GT under the frozen weighted objective. Six of those 12 candidates were more than 1° from GT.

## Search coverage and numerical checks

The accepted domain is the native correction rotvec cube of **±18° per component**, mapped to the GT-centered physical pose by (Q\operatorname{Exp}(\theta)). The search included GT, existing near-GT probes and Powell endpoints, 12 injected poses, 12 Ceiling candidates and a 26-point broad grid per trajectory. Seven starts per trajectory had at most three sweeps at each of 1°, 0.25° and 0.05°, followed by a right-composed SO(3) axis poll at 0.05°. Endpoints with a feasible improving poll move were omitted from the basin ranks. Passing endpoints were clustered in loss order at **0.25°** geodesic separation. This is discrete local evidence at one resolution, with no global-minimum certification.

There were **8,522 unique candidates** across the 12 tracks, including **3,468 new pose evaluations**. The new-pose request budget was 460 per trajectory, with 329–371 requests including archive cache hits. **51 of 84 starts** still had an improving terminal poll move. Among the broad-grid starts, 32/36 were in that category. Sparse basin coverage is the observed cause of the inconclusive decision.

Loss is the original mean over 40 frames of per-frame weighted feature **sums**. The fixed normalization scale was **49.6591031098** in those same units, computed before evaluation as the development-track median of each trajectory’s P95 absolute loss difference on the archived 0.1° sphere. Reconstructing from archived extracted LiDAR features, edge pixels, frozen extrinsics and locally archived camera metadata matched all 480 pre-repair pixel checks exactly and matched the selected archived feature-loss controls within **(2.94\times 10^{-13})**. The first weighted GT check caught the storage normalization and the final computation restores original units using each frame’s feature count. New evaluations did not require raw sensor replay or cloud compute.

## Training readiness

Verified **8,640** nuScenes observations, all **216** scene-camera tracks, and **864** chronological prefixes at lengths 5, 10, 20 and 40. Each scene and every sample token are confined to one split. Feature identities, the pre-repair descriptor axis, numerical oracle row, and signed responses are associated. Odd/even components are derived exactly from alternating antipodes. Use the input allowlist in the readiness record to exclude privileged GT and annotation fields. The selected 12 scenes remain evaluation-only and their gate results have now been examined.

The previous development-only scales pooled both probe sets. For strict probe holdout, the supplied [construction-only scales](construction-normalization.json) use development scenes, A directions and the three construction radii exclusively. B directions and other radii remain held out. Archive structure is ready for those training windows. The engineering gate remains inconclusive.

[Frozen protocol](frozen.json) · [Candidate table](candidates.csv) · [Trajectory table](trajectory-gate.csv) · [Search receipts](search-receipts.csv) · [Representative landscapes](representative-landscapes.png) · [Training-readiness record](TRAINING_READINESS.json) · [Window manifest](training-windows.jsonl.gz)

Outputs are local and unpublished. The original volume and scientific archives were preserved. [Official OCaMo implementation](https://github.com/moravecj/OCaMo/blob/1ac55de3c0eabb02f155cd44f7481117536c9526/python/inference/ocamo_drift_tracking.py) · [Published CARLA reproduction](https://github.com/Strange-Noah/Camera-LiDAR-backfire/blob/85f489a840a65bacbbe139b9781fc062faac58e0/docs/ocamo/RESULTS.md)
