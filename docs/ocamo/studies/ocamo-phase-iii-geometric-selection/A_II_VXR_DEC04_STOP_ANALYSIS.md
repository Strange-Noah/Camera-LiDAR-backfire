# Phase III · Line A Stage V and X recovery and scientific analysis

The original volume was independently read after provider shutdown. The inventory verified all 120 trained model checkpoint hashes, 84 Train trajectory receipts and 24 full Validation trajectories per epoch. Stage V and Stage X each contain 120 shared finite banks. The raw original-volume receipts and bank matrices are identified by SHA-256 in the recovery exports.

## Stage V

| Checkpoint | Within 0.5° | Mean best-bank SO(3) | Held-out correct | Median far-minus-near loss |
|---|---:|---:|---:|---:|
| N2-W0-hard-Xnew/21 | 14/120 | 6.097° | 60.42% | -147.98 |
| N2-W0-smooth-Xnew/26 | 8/120 | 6.726° | 59.80% | -151.90 |
| N2-Wv-hard-Xnew/28 | 11/120 | 5.933° | 60.43% | -199.84 |
| N2-Wv-smooth-Xnew/27 | 10/120 | 6.141° | 59.57% | -173.18 |
| Uniform | 12/120 | 10.961° | 59.65% | -201.17 |
| Numerical Oracle | 109/120 | 0.988° | 97.26% | 179.53 |

The frozen selection retained Stage A N2 W0-hard at epoch 21. The W0-smooth epoch-26 local held-out hard minimum over 960 Validation frames was −2.496 versus −3.630 on the W0-hard reference bank frames, while its shared-bank success was 8/120 versus 14/120. The distinct probe populations are identified in the numeric results. The Wv-hard epoch-28 candidate had a lower mean best-bank error than the selected reference, with 11 rather than 14 near-ground-truth successes. The geometric gate uses the hierarchical frozen criteria. Numerical Oracle remains a privileged control.

## Stage X

| Checkpoint | Within 0.5° | Mean best-bank SO(3) | Held-out correct | Median far-minus-near loss |
|---|---:|---:|---:|---:|
| N2-W0-hard-Xnew/21 | 18/120 | 5.315° | 60.42% | -120.50 |
| N2-W0-hard-Xphysics/30 | 0/120 | 32.870° | 0.00% | 0.00 |
| Uniform | 14/120 | 10.868° | 59.65% | -204.41 |
| Numerical Oracle | 110/120 | 0.924° | 97.26% | 179.53 |

The scene-paired 0.5-degree recovery lift for Xnew over Xphysics is +15.0 percentage points (95% percentile interval 6.7 to 23.3 percentage points). The interval is a development result across four Validation scenes.
Xphysics had zero effective mass on all 960 frames in 30/30 Validation epochs and zero mean parameter-gradient norm in 29/30 Train epochs. All three shortlisted Xphysics checkpoints were fully degenerate on local probes. The 32.870° bank figure reflects tie ordering on a flat Loss landscape. Xnew remains selected for the base seed. Stage V and Stage X use different common candidate banks, so their shared-bank counts belong to separate comparisons.

## Stop and remaining frozen work

The Stage X scientific selection receipt had already been persisted when the downstream controller raised StopIteration: all Xphysics candidates were excluded from the deployment ranking and the seed comparison lookup assumed an eligible counterpart. The provider recorded EXITED. No Stage R training receipts, final pre-Test lock or Historical Test results were present. The full four-condition additional seed comparison and the 108-trajectory final Test remain pending.

[Machine-readable analysis, scene pairs and checkpoint inventory](results/real-execution/a-vxr-dec04-stop-recovery-analysis.json) · [Training curves](results/real-execution/a-vxr-dec04-training-curves.png) · [Prior RunPod exit receipt](results/real-execution/a-vxr-final-continuation-1-provider-exit.json) · [Frozen continuation protocol](A_II_VXR_CONTINUATION.md)
