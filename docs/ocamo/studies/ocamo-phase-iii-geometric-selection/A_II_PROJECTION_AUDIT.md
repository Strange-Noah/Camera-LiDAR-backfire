# Phase III · Effective-feature gradients and projection

## Feasible R descent

For the W0 objective, write R(w) = ||P(w − wOracle)||² / d for fixed response matrix P and response dimension d. The box and total-mass constraints define a convex feasible set, and wOracle is feasible. Hence w(α) = (1 − α)w + αwOracle remains feasible on [0, 1]. Its residual is (1 − α)P(w − wOracle), so R(w(α)) = (1 − α)²R(w). The feasible derivative at α = 0 is −2R(w). Any positive-R collapsed weights therefore admit arbitrarily small strict feasible descent in W0. A zero neural score gradient can still occur when the hard projection Jacobian confines the gradient to its current face. This proof applies to Wv when wOracle also belongs to Wv.

The archived pilot verifies 120 interpolation evaluations. Maximum absolute discrepancy is 1.39e-17.

## Checkpoint audit

The audit uses objective-identical evaluation for N0, N1-medium and N2 on the same three original Stage S Train pilot trajectories. The fixed Stage S frame subset retains all pre-projection scores, weights, weight gradients and score gradients in feature order. The 40-frame backward at each checkpoint measures the correspondence between per-frame score gradients and the actual aggregate parameter gradient. V_GT is derived from the true signed response matrix for analysis. The projection mask used in Wv controls is V_obs, computed independently from the current observable pose.

| Architecture | Group | At w=0 | At w=4 | Interior | Median score/weight gradient L2 | Nonzero weight gradient → zero score gradient |
|---|---|---:|---:|---:|---:|---:|
| N0 | all | 21.39% | 0.00% | 78.61% | 0.6211 | 0/120 |
| N0 | true_effective | 23.55% | 0.00% | 76.45% | 0.6204 | 0/120 |
| N0 | observable_effective | 21.18% | 0.00% | 78.82% | 0.7039 | 0/120 |
| N1-medium | all | 26.60% | 0.00% | 73.40% | 0.4162 | 0/120 |
| N1-medium | true_effective | 53.23% | 0.00% | 46.77% | 0.4162 | 0/120 |
| N1-medium | observable_effective | 47.24% | 0.00% | 52.76% | 0.4693 | 0/120 |
| N2 | all | 32.30% | 0.00% | 67.70% | 0 | 114/120 |
| N2 | true_effective | 99.99% | 0.00% | 0.01% | 0 | 114/120 |
| N2 | observable_effective | 99.99% | 0.00% | 0.01% | 0 | 114/120 |

| Architecture | Zero score-gradient frames | Zero complete-trajectory parameter gradients |
|---|---:|---:|
| N0 | 0/120 | 0/3 |
| N1-medium | 0/120 | 0/3 |
| N2 | 114/120 | 2/3 |

The ratio is defined on frames with positive weight-gradient norm. A projection can remove bound gradients and the free-set mass-normal component. For a subgroup, the reported ratio also reflects centering with points outside that subgroup. This audit recomputes fixed-checkpoint gradients. Historical formal zero-gradient updates are separately listed by their committed update ordinal in the gate receipt.

## N2 controlled diagnostics

- Matched epoch 1 contains 936/960 flat held-out Validation frames, 923/960 zero-effective-mass frames and 33/84 zero-gradient training updates.
- Matched epoch 2 contains 927/960 flat held-out Validation frames, 917/960 zero-effective-mass frames and 58/84 zero-gradient training updates.

All cells use the original three single-frame cases and one five-frame case, the same seeded initialization, Xnew, Oracle response target, AdamW at 0.001 and exactly 100 updates. This mechanism probe uses smooth temperature 1 and observable floor β=0.5. The two arms with Wv retain the exact same teacher response target for comparability. A teacher can be infeasible as a weight vector in Wv, and the receipt counts this condition. Stage V retains its own frozen temperature trajectory and teacher rules.

| Feasible set / projection | Final R | True held-out hard min | True held-out normalized strength | Effective score-grad L2 | Final true-effective mass | Binding floor frames |
|---|---:|---:|---:|---:|---:|---:|
| W0-hard | 0.0044874 | -2.2375 | 0.55984 | 0.00010855 | 935.66 | 0/8 |
| W0-smooth | 0.0053928 | -1.9819 | 0.51771 | 3.4066e-05 | 910.32 | 0/8 |
| Wv-hard | 0.0027606 | -1.4568 | 0.44482 | 0.00012449 | 1136.9 | 2/8 |
| Wv-smooth | 0.0031459 | -1.638 | 0.4749 | 5.9714e-05 | 1140.8 | 3/8 |

With hard projection held fixed, Wv improves held-out hard minimum in all four cases by 0.781 on average. The effective score-gradient norm rises from 1.085e-4 to 1.245e-4, while average absolute held-out strength falls from 0.560 to 0.445. With W0 held fixed, smoothing improves held-out hard minimum in all four cases by 0.256 on average and lowers the measured effective score-gradient norm. With Wv held fixed, smoothing improves two of four cases and lowers the mean held-out hard minimum by 0.181. These controlled fits begin from a shared seed. Rescue from a collapsed formal checkpoint remains untested. The common Oracle weight vector falls below the Wv floor in six of eight evaluated frame instances.

Each condition averages the four cases equally. The five-frame case averages its frames before the condition mean. The control is a fixed Train mechanism study. Stage V admission follows the completed formal matching, the selected direct architecture and available budget.

## N3 interpretation

N3 predicts each feature response independently and couples the responses in a whole-frame explicit solver. Its measured limitations characterize that mechanism. Whole-frame context during response prediction is a distinct question outside the frozen architecture matrix.

[Statistics and case-level results](results/real-execution/projection-audit/projection-summary.json) · [Raw checkpoint audit](results/real-execution/projection-audit/checkpoint-audit.json) · [All feature-level scores, weights and gradients](results/real-execution/projection-audit/pilot-feature-vectors.jsonl.gz) · [Diagnostic code](deploy/projection_audit.py) · [Formal training admission](A_II_FORMAL_ADMISSION.md)

[Effective-feature gradient plot](results/real-execution/projection-audit/effective-gradient-audit.png) · [All four case curves](results/real-execution/projection-audit/projection-control-held-out.png).
