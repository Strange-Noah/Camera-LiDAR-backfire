# Phase III · A-I final teacher freeze

Freeze the continuous Numerical Oracle under W0, with total mass N and weights in [0, 4]. This teacher's privileged information belongs in supervision and offline evaluation. Predictors receive the frozen observable descriptors. Stage A uses Xnew, T1, the hard projection and the R response objective for direct weight architectures. N3 remains a separate response-prediction and explicit-solver control.

| Validation arm | 0.5° finite-bank success | Mean SO(3) error | Mean distant competitive candidates | Held-out signed probe correctness | Mean constructed hard minimum |
|---|---:|---:|---:|---:|---:|
| Uniform | 15/120 | 11.043° | 285.19 | 59.405% | −1.23518 |
| Numerical Oracle W0 | 110/120 | 0.954° | 12.34 | 97.118% | 0.00364 |
| Continuous M W0 | 97/120 | 4.007° | 52.28 | 98.450% | 0.10431 |
| D4 | 97/120 | 3.996° | 52.89 | 99.120% | 0.08709 |
| C+ α=0.5 | 77/120 | 6.766° | 44.39 | 98.660% | 0.05397 |
| Wv-M β=0.5 | 92/120 | 4.595° | 63.59 | 98.393% | 0.10431 |
| Wv-R β=0.5 | 71/120 | 7.465° | 66.16 | 96.528% | −0.00742 |

All 960 added Validation frames match the original checkpoint SHA-256 and all 120 bank additions match the original candidate counts on the frozen five frames per trajectory. The freeze follows the protocol order of geometry, finite-bank recovery and distant separation ahead of local signed probes. Against Oracle, mean SO(3) error increases by 5.812° for C+, 3.641° for Wv-M and 6.511° for Wv-R. Four-scene paired bootstrap 95% intervals are [4.648°, 7.182°], [2.598°, 4.653°] and [5.056°, 7.752°], respectively.

Wv-M produced 960 accepted LP certificates. C+ and Wv-R retained all 960 bounded feasible results each and reached the QP iteration cap. Their median primal-dual gaps are 1.51e-5 and 7.70e-6. The worst C+ gap is 0.03827. The finite-bank results characterize the feasible outputs produced within that solver budget. Historical Test remains outside selection.

[All absolute and paired statistics](results/real-execution/validation-tradeoff-statistics.json) · [Per-frame results, weights SHA-256 and finite-bank scores](results/real-execution/tradeoff-continuation-index.json) · [Protocol](PROTOCOL.md) · [Recovery](RECOVERY.md)
