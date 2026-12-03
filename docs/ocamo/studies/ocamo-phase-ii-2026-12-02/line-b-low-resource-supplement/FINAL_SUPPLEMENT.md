# Line B · Low-resource supplement final scientific closure

Independent GitHub readback verified all 11 Historical Test fragments against their SHA-256 manifest and all 2,160 original receipt hashes. All 656 previously accepted Test cells have identical hashes. The complete Test comprises 108 trajectories, 18 scenes and 20 supplement conditions. The development benchmark has 108 trajectories, Validation has 480 cells and the seven-Loss control has eight cells. The original freeze and original B2/B12 decisions remain in force.

## Historical Test results

Stable recovery is five successive fresh outputs within 0.5° SO(3). The cells below show stable recoveries out of 108. The 23.166 ms slot is the development-only fixed SGDSchaul P95. Original high-share CPU3M arms are joined by frozen trajectory ordinal and shown with separate provenance. Their wall measurements and the supplement are from separate acquisitions. Historical analysis did not alter deployment settings.

| Resource | Fixed SGDSchaul | Adaptive SGDSchaul | BOBYQA | Analytical Trust |
|---|---:|---:|---:|---:|
| 1% | 0 | 0 | 0 | 5 |
| 2% | 7 | 1 | 14 | 28 |
| 23.166 ms | 34 | 54 | 100 | 62 |
| 5% | 36 | 52 | 105 | 64 |
| 10% | 38 | 86 | 106 | 95 |
| 25% | 38 | 92 | 107 | 101 |
| 50% | 38 | 84 | 107 | 101 |
| 100% | 38 | 86 | 107 | 105 |

## Deployment interpretation

**Fixed wall slot.** At 23.166 ms, BOBYQA recovered 100/108 versus fixed SGDSchaul 34/108. Restricted mean recovery was 6.93 versus 17.03 s. The scene-paired recovery difference was +61.1 percentage points (95% interval +41.7 to +78.7). The time difference was −10.10 s (95% interval −11.63 to −8.38). Final median errors were 0.007° and 2.347°. BOBYQA consumed 88.80 optimizer CPU seconds versus 42.91 seconds, a 2.07× increase. It is the preferred alternative when that fixed wall slot and additional CPU use are acceptable. The fixed SGDSchaul stencil in this comparison uses Numerical Oracle Loss.

**Original CPU expenditure.** At 1%, Analytical Trust used 13.81 optimizer CPU seconds versus 12.41 for the fixed arm, with 5 versus zero stable recoveries. At 2%, Analytical Trust recovered 28/108 and BOBYQA 14/108, using about 32.5 CPU s each. The fixed arm recovered 7/108 at 27.63 CPU s. These are measured, nearby work points. The fixed-resource grid did not match actual CPU expenditure per trajectory. At the 23.166 ms slot, all three alternatives consumed more CPU than the fixed arm. A deployment strictly capped at original CPU work should retain the fixed control until a matched-cost benefit is established.

**Candidate availability.** In the 23.166 ms condition, first eligible candidate median latency was 1.8 ms for both numerical methods, versus 7.2 ms for the fixed stencil. Median first changed candidate took 5.2 ms for Analytical Trust and 13.3 ms for BOBYQA. A fresh incumbent publication can occur without a changed rotation. At 1%, BOBYQA returned 2,317 fresh outputs and 350 changed rotations, with zero stable recoveries. Fixed SGDSchaul had no output on 99 tracks, so its final-error median at that operating point has very narrow coverage. At 23.166 ms, next-arrival misses were 51 for Analytical Trust, 55 for BOBYQA and 609 for fixed SGDSchaul. Slot overruns and quota boundaries are available separately.

**Seven-Loss work control.** All eight Validation cells respect the seven-Loss cap. In the two fixed trajectories no arm reached stable 0.5° recovery. Final medians were 8.58° for each SGDSchaul variant, 2.15° for BOBYQA and 5.10° for Analytical Trust. Derivatives and model formation have separate costs, so this small descriptive control does not establish equal total CPU cost.

**Relationship to the original conclusion.** The original 50% B2 comparisons support the independent benefits of using more of the slot and choosing a stronger local optimizer. Their Grid and history controls retain the original Curve A/B/C/G evidence. At 50%, the added trust arm recovered 101/108 and the archived BOBYQA arm recovered 107/108. The B12 negative result on forced RAEE remains in force. Original 10–100% Validation fixed-SGDSchaul replay rows were unavailable in the accepted ratios export, and no such paired Validation contrast is inferred. Historical Test coverage is complete for all 32 combined arm/condition series.

The provider verified withdrawal of the final CPU instance. The Line B supplement compute queue is closed. Its completed checkpoint inventory stays on the original volume for recovery.

[Independent acceptance](results/FINAL_ACCEPTANCE.json) · [Raw Test manifest](results/historical-test-supplement-index.json) · [All resource and scene-paired statistics](results/paired-resource-results.json) · [CSV](results/historical-test-resource-table.csv) · [Resource figure](results/supplement-resource-curves.png) · [FEU traces](results/validation-feu.jsonl.gz) · [Provider exit and charges](results/continuation-provider-exit.json) · [Original B2 and B12 closure](../line-b-cpu3m-interim/FINAL_CLOSURE.md)
