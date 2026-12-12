# SGR joint Gate–Weight–Optimizer Validation evidence

The A1 reduction independently verifies 24 Validation trajectories, 960 frames and 4,146,984 feature observations. A2 and B/C each have an accepted trajectory 000 readback. This document records evidence available at that boundary.

## Oracle teacher evidence

| Raw T2 retention | Macro mass recall | Micro mass recall | Lower decile | Minimum | Mean relative net error |
|---|---:|---:|---:|---:|---:|
| 1% | 40.64% | 38.01% | 29.16% | 22.40% | 66.02% |
| 2.5% | 77.35% | 74.30% | 60.82% | 46.14% | 27.38% |
| 5% | 98.44% | 98.07% | 93.66% | 76.28% | 2.03% |
| 10% | 100% | 100% | 100% | 100% | <10⁻¹³ |
| 100% | 100% | 100% | 100% | 100% | <10⁻¹³ |

The median minimum retained fraction for 95%, 99% and 99.9% response mass is 3.79%, 4.21% and 4.40% respectively. The corresponding observed maxima are 7.10%, 7.85% and 8.16%. Retain 5% as the candidate teacher and 10% as the high-retention reference. Treat 2.5% as an engineering candidate pending the full optimization comparison. The mass tail alone does not settle recovery under a deadline.

On trajectory 000, Full Oracle and raw T2 2.5%, 5%, and 10% each used 12 BOBYQA evaluations on all 40 frames. Their respective 1° confirmation timestamps were 5.44, 9.42, 6.37 and 4.43 s. That call-quota comparison uses simulated scheduled arrivals plus measured optimizer work, independently of deadline enforcement. In the separate strict 50 ms kernel-ready replay, the respective confirmation times were 5.90, 13.45, 4.94 and 3.94 s. These are privileged single-trajectory results measured within the same job. The prior fixed-slot 21-pair Xeon comparison remains available as a distinct evidence source.

## Sparse Loss and legal Gate pilots

In the first B/C job on Intel Xeon 2.20 GHz, the 10% P2 subset processed 27.3% fewer visible query points relative to full P2. Exact ten-neighbor query median time fell from 1.738 ms to 1.270 ms, a 27.0% reduction. Its flow efficiency was 0.303 and its operator scaling efficiency was 0.988. The result places the query in quadrant I for this observed sample, using the 10% time-share and 0.5 sensitivity cutoffs. P2 total median fell from 2.153 ms to 1.513 ms. These are instrumented same-job figures across three frames and 24 candidates per frame. Reference-hardware acceptance remains open.

Across the first trajectory's 40 initial-pose frames, Current Loss at 5% retained 39.42% of Oracle-weighted response, with mean precision and recall of 41.64% against the Oracle 5% subset. Increasing retention to 10% raised the weighted response to 78.99% and recall to 79.82%, with precision at 39.96%. At 5%, Nearest Edge, Gradient Norm, 0.5° Probe and Dual Probe captured 39.39%, 41.50%, 41.63% and 42.12% respectively. These use actual Oracle-weighted response during offline evaluation. The older E2 physical-score proxy and timing identity audit retain their separate definitions. Rankings use information at the given initial pose while the reference and metrics use privileged quantities offline.

## Decision status

Proceed with the already admitted Validation experiments at 23.165933 ms and 50 ms. The 5% Oracle working point is a candidate, 10% is a robust response reference and 2.5% is an explicit comparison. Legal Gate/Weight geometry, descriptor learnability, P3/P4 and fixed-reference end-to-end acceptance remain open. Phase III training architecture and Historical Test remain gated.

## Evidence and recovery

Authenticated R2 base `s3://ocamo-research/projects/ocamo/sparse-geometric-response/`. Read each digest before following nested receipts.

| R2 object | SHA-256 |
|---|---|
| `SGR_JOINT_A1_VALIDATION_REDUCTION_9808e9ff3cef.json` | `9808e9ff3cef71d50e0e59e169d77c119b30785e6ee02c96b511071569d68a4a` |
| `SGR_JOINT_A2_REDUCTION_5fd3a8807429.json` | `5fd3a8807429b6776366bd76ab739eac4e93044524225ec4a9f58a4df327e63b` |
| `SGR_JOINT_BC_REDUCTION_e85267b18d7b.json` | `e85267b18d7b4226b35395966c9792b5cd3ad882523ecf53f7d160701548648b` |

[Historical reuse register and software semantics](SGR_PHASE_I_II_CLOSURE_EVIDENCE.md)
