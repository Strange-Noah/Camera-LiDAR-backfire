# Line A-II · Joint feature selection and learning

The checkout implements N0, N1 Medium/Large, N2 with two induced attention blocks, and N3 feature response prediction with a separate exact LP or bounded mirror solver. Both continuous weight projections preserve the full frame and the mass constraint. The constrained projection uses separate thresholds only when the observed-mass inequality is active. Synthetic finite differences verify the implicit gradient. A large-score stress test exposed a precision failure in smooth projection, corrected by shifting the root solve to a mass-quantile score. Frame permutation and a complete 40-frame gradient accumulation test pass.

The synthetic model comparison uses 256 Train cases, 64 Validation cases and 24 unseen combinations. Each model receives 2,048 updates. Input is a deliberately noisy synthetic coefficient vector, with dimensions padded consistently to 78. N3 uses its separate response objective. The matched comparison measures true minimum-margin gap against exact continuous LP rather than agreement with a single nonunique optimum. [Per-case results](results/synthetic-model-cases.jsonl.gz) · [curves and true gaps](results/synthetic-model-summary.json).

This comparison does not freeze an architecture or determine its capacity ceiling. It uses a finite update budget and synthetic coefficients as observable surrogates. The real descriptor matrix, analytic-vs-true stratification, sufficient-fit experiment, teacher-matched training, Historical Test and online cohort have not run. [Descriptor and statistical primitives](phase_iii/diagnostics.py) · [networks](phase_iii/networks.py) · [contract tests](tests/test_networks.py).

| Synthetic architecture | Parameters | Validation gap mean / P95 | Unseen gap mean / P95 |
|---|---:|---:|---:|
| N0 | 9,249 | 0.958625 / 1.793132 | 1.044886 / 2.523316 |
| N1-medium | 76,097 | 0.867901 / 2.105925 | 0.853128 / 2.251068 |
| N1-large | 283,265 | 0.917980 / 1.971502 | 0.956871 / 2.389483 |
| N2 | 548,353 | 1.229819 / 2.499705 | 1.373313 / 3.490503 |
| N3 | 36,686 | 0.512725 / 1.197007 | 0.482326 / 0.920559 |
