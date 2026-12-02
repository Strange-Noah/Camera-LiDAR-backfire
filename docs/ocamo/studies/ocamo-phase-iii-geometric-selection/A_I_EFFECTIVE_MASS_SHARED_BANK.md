# A-I observable effective mass on shared Train banks

All twelve Track × five Frame banks are complete. The added variants score the original fixed set of physical rotations. Existing weights, original candidates, original loss columns and candidate coverage stay fixed. The optimization selected by this finite set is a diagnostic and cannot establish a continuous global optimum. Each added raw loss column can be traced back to its source checkpoint SHA-256.

| Domain | Margin-maximizing mean SO(3) error | Matching-response mean SO(3) error | Mean competing far candidates, margin / response |
|---|---:|---:|---:|
| Observable β=0.25 | 3.2457° | 5.9003° | 118.75 / 220.92 |
| Observable β=0.50 | 3.6297° | 7.1521° | 122.43 / 267.63 |
| Observable β=0.75 | 6.1473° | 8.4556° | 404.92 / 463.53 |
| Privileged β=0.25 | 3.6350° | 5.9001° | 169.12 / 224.43 |
| Privileged β=0.50 | 3.6358° | 7.8939° | 169.22 / 296.72 |
| Privileged β=0.75 | 8.0314° | 9.4818° | 522.47 / 643.07 |

Continuous M under W0 on the same banks has mean SO(3) error 3.1056° and 102.15 competitive far candidates. Numerical Oracle has 1.0736° and 53.27, respectively. The mass floor enforces the selected proxy and raises actual effective mass, while the stronger floor is accompanied by lower margin and worse finite-bank geometry. Response-matching outputs remained feasible with unresolved QP gaps. Their bank results describe the feasible outputs actually produced by the bounded solver.

The prespecified observable domain at β=0.5 and the conditional C+ candidate at α=0.5 are in a separate full Validation queue. The Train-only mask and β comparisons inform mechanism analysis. The release retains the Numerical Oracle W0 control while full Validation is pending.

[Raw 60-bank results](results/real-execution/wv-train-shared-banks-index.json) · [Previously accepted Train and Validation controls](A_I_SHARED_BANK_REPORT.md) · [Validation queue source](deploy/validation_tradeoff.py)
