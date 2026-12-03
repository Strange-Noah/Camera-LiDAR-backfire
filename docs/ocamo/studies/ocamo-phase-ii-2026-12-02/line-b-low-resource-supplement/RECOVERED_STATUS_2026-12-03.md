# Line B supplement · Post-shutdown result recovery

The provider confirmed the computation Pod exited. A separate bounded readback recovered the durable Test cells and then exited. The original queue contains 656/2,160 Historical Test results. The first 32 trajectories have all 20 conditions. Two more have eight conditions each. This covers parts of six scenes, of which five have all trajectories and conditions. The remaining 1,504 cells did not appear in the volume inventory. Both worker logs show the provider work deadline control signal. The stage process exited with code 1 after checking the partial count. A later launch was rejected by the prepaid balance gate. There is no complete Test or scientific-closure marker for this supplement.

## Complete CPU3M Validation

Stable 0.5° recovery means five consecutive fresh outputs at or below 0.5° SO(3). Every entry uses 24 trajectories within the same frozen time condition. The fixed matched slot is 23.165933 ms, the P95 of on-time complete seven-evaluation stencil publication from 108 Train and Validation trajectories. Benchmark P50/P95/P99 output latency was 9.48/23.17/34.67 ms. The measured worker CPU used 1.21% of total physical inter-frame time. Mean optimizer CPU for a complete stencil was 6.50 ms. Archive preparation and kernel-ready replay are recorded separately in the linked data.

| Physical budget | Fixed SGDSchaul | Adaptive SGDSchaul | BOBYQA | Analytical Trust |
|---|---:|---:|---:|---:|
| 1% | 0 | 0 | 0 | 0 |
| 2% | 0 | 1 | 1 | 5 |
| 23.166 ms | 4 | 12 | 22 | 12 |
| 5% | 5 | 11 | 24 | 11 |
| 10% | — | — | — | 19 |
| 25% | — | — | — | 24 |
| 50% | — | — | — | 23 |
| 100% | — | — | — | 23 |

The additional high-share entries are the supplement's Analytical Trust series. Historical high-share baseline receipts retain their original provenance. The matched-slot BOBYQA restricted recovery mean was 6.03 s, compared with 17.85 s for Fixed SGDSchaul. The scene-paired recovery-rate lift was +75.0 percentage points (95% percentile interval +37.5 to +100.0). The restricted recovery difference was −11.82 s (95% interval about −14.00 to −8.92 s). BOBYQA used approximately 2.55× the aggregate optimizer CPU in the same wall slot, 17.75 s versus 6.96 s. Its next-arrival misses fell from 80 to 35. The result supports using extra available work within the same slot. The near-original CPU-cost deployment question remains open.

Analytical Trust and BOBYQA produced the first eligible candidate in roughly 1.5–1.6 ms at the low shares. A published incumbent can count as a fresh output without a changed rotation. At 1%, Analytical Trust and BOBYQA produced 514 and 509 fresh outputs out of 960, yet only 43 and 77 were changed. Neither recovered stably in the complete Validation set. At 2%, Analytical Trust had 5/24 stable recoveries and BOBYQA had 1/24. At 5%, BOBYQA had 24/24 while Analytical Trust had 11/24. Selection depends on the resource regime. Separate counters retain budget boundaries, actual slot overruns, failures to publish by the next real arrival and output latency. The eight FEU records cover two Validation trajectories and all four arms. All respect the seven-Loss-call cap; derivative work is independently counted. Fixed SGDSchaul here uses the Numerical Oracle Loss.

## Historical Test prefix

The recovered prefix is ordered by the frozen replay queue. Its 32 fully matched trajectories give provisional descriptive counts under the locked conditions. For example, the 23.166 ms slot has 12/32 for Fixed SGDSchaul, 21/32 for Adaptive SGDSchaul, 32/32 for BOBYQA and 23/32 for Analytical Trust. The observations cover part of the formal Test population. They are preserved without changing the pre-Test configuration, inference or deployment selection. The original B2, Curve A/B/C/G and B12 closure remain in their established archive.

[Historical Test coverage and stage receipts](results/historical-test-recovery-coverage.json) · [Historical Test prefix and hashes](results/historical-test-recovered-prefix-index.json) · [Complete Validation, FEU and paired statistics](results/supplement-validation-stage-analysis.json) · [Frozen configuration](supplement.json) · [Original CPU3M closure](../line-b-cpu3m-interim/FINAL_CLOSURE.md)
