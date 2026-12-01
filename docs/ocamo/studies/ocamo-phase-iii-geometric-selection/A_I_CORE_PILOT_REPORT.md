# A-I core · complete Train pilot

All 480 frozen T1 frames across 12 Train scenes passed. The largest reconstructed M primal–dual gap was 1.523e-08. Original scalar M certificate values were cross-checked for every frame. Full feature-aligned weights with solver certificates remain on the original volume; the public frame records retain exact hashes and paths.

| Frozen scheme | Construction correct % | Held-out correct % | Construction minimum, mean | Held-out minimum, mean |
|---|---:|---:|---:|---:|
| Uniform | 54.597 | 57.106 | -1.242760 | -2.577819 |
| Oracle | 99.228 | 97.091 | 0.001361 | -0.070079 |
| M | 100.000 | 98.185 | 0.086210 | -0.051696 |
| D2 | 98.737 | 96.234 | 0.027386 | -0.126626 |
| D3 | 98.737 | 96.234 | 0.027386 | -0.126626 |
| D4 | 99.746 | 98.584 | 0.066518 | -0.025636 |

Matched scene differences with 2,000 scene bootstrap draws appear below. “Held-out” refers to probe geometry on Train scenes.

| Variant minus baseline | Held-out correct delta pp [95% interval] | Construction minimum delta [95% interval] |
|---|---|---|
| M-Oracle | +1.094 [+0.298, +1.979] | +0.085 [+0.068, +0.103] |
| D2-M | -1.951 [-2.756, -1.274] | -0.059 [-0.067, -0.051] |
| D3-M | -1.951 [-2.756, -1.274] | -0.059 [-0.067, -0.051] |
| D4-M | +0.399 [-0.301, +1.139] | -0.020 [-0.024, -0.016] |

At tolerance 1e-6 a typical M solution has 6 interior features. Their mean directional share of absolute response was 2.10%. Dropping their mass as a mechanism-only control gave median hard minimum -0.018326 and changed the weakest probe in 434/480 frames. This shows why a small fraction of interior features can be consequential.
The conservative infinity-norm condition certified positive original construction probes in 180/480 Top-K and 115/480 swap cases. These certificates and the directly measured probe responses answer different questions. The full shared candidate banks and separate Validation are required before a formal choice.

[Raw per-scene statistical output](results/real-execution/core-scene-statistics.json) · [analysis code](deploy/summarize_pilot_core.py) · [recovery and admission](FORMAL_ADMISSION.md).

[Complete per-frame capsule index](results/real-execution/core-index.json). Each shard repeats the stage header and has its own SHA-256.
