# Phase III · Stage A shared Validation acceptance

Stage A finished all 30 matched epochs for four architectures. The original volume inventory verifies the 120 saved checkpoint SHA-256 hashes. The shared finite search finished and returned exit 0. Its bank receipts cover 24 Validation trajectories across four scenes and five fixed frames per trajectory. Every bank carries the exact source checkpoint identities, candidate rotations and matching loss columns. The provider independently confirmed exit. Historical Test remains sealed.

| Checkpoint or reference | Banks within 0.5° | Mean best-bank SO(3) error (°) | Held-out probe correct | Mean held-out hard minimum | Mean far-minus-near Loss |
|---|---:|---:|---:|---:|---:|
| Numerical Oracle | 109/120 | 0.974 | 97.26% | −0.073 | +152.49 |
| N2 epoch 21 | 14/120 | 6.073 | 60.42% | −3.630 | −331.46 |
| N0 epoch 21 | 11/120 | 5.608 | 61.30% | −4.009 | −263.77 |
| N1-medium epoch 21 | 10/120 | 5.471 | 60.42% | −3.694 | −246.84 |
| N3 epoch 8 | 12/120 | 8.788 | 59.54% | −4.511 | −588.05 |
| Uniform | 11/120 | 10.854 | 59.65% | −2.420 | −295.00 |

These probe means are over the same 120 bank frames. The frozen gate ranks the nondegenerate direct-weight candidates using the 0.5° success criterion and advances N2 epoch 21 as the Stage V reference. Its paired success difference relative to N0 is +2.50 percentage points, with the four-scene bootstrap interval extending across zero. Its mean SO(3) error is 0.465° higher than N0's and 4.781° below Uniform's. N2's near-ground-truth success trails the privileged Numerical Oracle by 79.17 percentage points. On average, the best far candidate scores lower than the best near candidate for every learned representative. The numerical Oracle uses privileged weights. The bank is a finite offline landscape measurement.

The revised Stage V matrix deduplicates to N2 W0-hard from Stage A, plus N2 W0-smooth, Wv-hard and Wv-smooth. The teacher response target stays fixed across those conditions. Stage V and Stage X remain pending real-cache, training-throughput and budget admission. Historical Test and online evaluation are pending the final freeze.

[Full bank manifest and SHA-256](results/real-execution/stage-a-shared-banks-120-index.json) · [Coverage and shutdown receipt](results/real-execution/stage-a-shared-provider-and-coverage-120.json) · [Architecture decision and matrix](results/real-execution/stage-a-validation-architecture-selection.json) · [All checkpoint metrics and scene-paired intervals](results/real-execution/stage-a-shared-validation-scene-analysis.json) · [Analysis code](deploy/analyze_recovered_validation.py)
