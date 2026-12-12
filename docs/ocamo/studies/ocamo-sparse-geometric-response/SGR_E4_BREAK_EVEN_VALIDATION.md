# SGR E4 break-even evidence and Validation admission

## E2 static selector evidence

The following scene means cover 24 Validation trajectories and 960 matched frames at each pose, with equal-cardinality Top 10% retention. The complete all-ratio tables include paired gains over five random controls.

| Pose | Current Loss | Nearest edge | Gradient norm | 0.5° probe | Dual probe |
|---|---:|---:|---:|---:|---:|
| Initial | 86.7221% | 86.7296% | 87.0015% | 89.7601% | 89.8170% |
| Original | 86.9860% | 86.9891% | 87.2869% | 90.2565% | 90.3213% |
| Conditional | 85.8092% | 85.8058% | 86.3089% | 89.5248% | 89.5506% |
| N2 | 85.1130% | 85.1172% | 85.5271% | 87.7984% | 87.8285% |

The dual probe gains 0.026–0.065 percentage points across the four poses. The single and dual probes request six and twelve evaluations respectively. Selection wall time and full output coverage are separate requirements. Only the Original pose crosses 90% with these Top 10% probes. Natural visibility is compared with matched random controls at its natural retained size. X0 kNN8 covers 296–302 frames per pose and Xnew kNN8 covers 10 per pose. Their incomplete rows are outside the full-population ranking. E2 measures retention of original response importance. T7 evaluates retention of Oracle-weighted geometry.

## E4 observed costs

These results use one 40-frame Validation trajectory and nine existing isolated engineering runs. Each comparison is within one run on the same pinned CPU, optimizer and resource condition. The predictor-only path evaluates Loss on the full feature population. The full-subset path evaluates on nearest-edge Top 10%. For each path, compute the median across paired frames of objective wall time divided by its recorded objective count. Divide the median full-subset selector time by the difference between those two median objective costs.

| Resource | Optimizer | Full ms per objective | Subset ms per objective | Selection ms | Estimated K* |
|---|---|---:|---:|---:|---:|
| 2% | BOBYQA | 2.558 | 1.837 | 11.467 | 15.90 |
| 2% | SGDSchaul | 2.383 | 1.642 | 9.533 | 12.87 |
| 2% | Analytical Trust | 1.872 | 1.344 | 6.325 | 11.97 |
| 5% | BOBYQA | 2.284 | 1.636 | 9.578 | 14.79 |
| 5% | SGDSchaul | 2.529 | 1.806 | 10.241 | 14.17 |
| 5% | Analytical Trust | 2.481 | 1.896 | 10.309 | 17.62 |
| 23.165933 ms | BOBYQA | 1.686 | 1.279 | 6.537 | 16.06 |
| 23.165933 ms | SGDSchaul | 2.256 | 1.663 | 9.961 | 16.81 |
| 23.165933 ms | Analytical Trust | 2.524 | 1.837 | 11.605 | 16.90 |

This is an objective-cost estimate from optimizer-only traces. The optimizers can take different candidate paths. The same-start sensitivity in the raw reduction covers 1–40 frames per cell and yields K* of 9.81–22.00. It still allows different subsequent candidates. The estimate excludes prediction, restoration, and derivative work. All three E4 paths produced zero fresh outputs in both kernel-ready and archive-to-output modes across these nine runs, out of 360 observations per path and timing mode. The actual end-to-end outputs govern deployment eligibility.

On the 14 common privileged trajectories, kernel-ready T2 Top 5% BOBYQA produced 560/560 fresh outputs at both the fixed slot and 2%. At 2%, it averaged 279.93 Loss calls per trajectory, recovered 1/14 within 0.5°, and had a restricted mean confirmation time of 18.861 s. At 23.165933 ms the respective values were 456.50 calls, 14/14, and 7.224 s. At 2%, Top 10% and 20% recovered 0/14 for both BOBYQA and Analytical Trust despite the same fresh-output coverage. Full Oracle with matched BOBYQA and Analytical Trust remains required to isolate the effect of feature population.

Selector admission, T7, condition-level coverage and independently verified PRETEST_FREEZE are pending. Historical Test stays locked.

- [Frozen selector rule](VALIDATION_SELECTION.md)
- [All E2 ratios and natural-size controls](https://github.com/Strange-Noah/Camera-LiDAR-backfire/tree/ed7b6a44cd8ee6c27f75d30e709eab77846c62c7/docs/ocamo/studies/ocamo-sparse-geometric-response)
- R2 E4 evidence `s3://ocamo-research/projects/ocamo/sparse-geometric-response/SGR_E4_BREAK_EVEN_22d0b97744c7.json`
- SHA-256 `22d0b97744c72d6b7e7b78c4e714691ac877c2683f21aa1b97cc71413d47d8d8`
